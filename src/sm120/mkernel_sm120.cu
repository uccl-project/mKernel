/**
 * @file mkernel_sm120.cu
 * @brief Python module for the SM120 (RTX PRO 6000 / 6000D) PCIe
 *        path: GEMM+RS, GEMM+AR, AG+GEMM, a single-GPU GEMM, and (ep_ops.inc)
 *        MoE Dispatch+GEMM, Dispatch+FFN+Combine and ring attention.
 *
 * Plain pybind11 + raw device pointers (tensor.data_ptr()), no libtorch link,
 * so the module builds against any PyTorch. Python glue: bench/sm120/.
 *
 * One Ctx per (op, shape, rank). Life cycle per rank:
 *   ctx = Ctx(op, M, N, K, L, g, R, n, device, peer_ip, tcp_port, num_qps)
 *   all_gather(ctx.ipc_handle()) inside the node -> ctx.open_peers(handles)
 *   per iteration: ctx.prepare(); <global barrier>; ctx.commit(); ctx.launch(...)
 *
 * rail_direct (R == 2): both "nodes" sit in one box, one per CPU socket, and
 * the rail peer of GPU g is GPU g of the other group. Its arena is IPC-mapped
 * too (ctx.open_rail(handle)) and written with P2P stores: no NIC, no session.
 */

#ifdef MK120_NO_INTERNODE
#include "no_internode.h"
#else
#include "comm/internode/session_select.h"
#endif
#include "operators/sm120/tp_ops.cuh"

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

namespace py = pybind11;
using namespace mk120;

#define SM120_CHECK(x)                                                                      \
    do {                                                                                    \
        cudaError_t e_ = (x);                                                               \
        if (e_ != cudaSuccess)                                                              \
            throw std::runtime_error(std::string(#x) + ": " + cudaGetErrorString(e_));      \
    } while (0)

namespace {

size_t align_up(size_t v, size_t a) { return (v + a - 1) / a * a; }

/** Batches of the two-node lane schedule (see mk120::Lanes). */
int lane_batches() {
    const char* e = std::getenv("MKERNEL_SM120_BATCHES");
    const int v = e ? std::atoi(e) : 8;
    return v > 0 ? v : 1;
}

uint8_t* open_ipc(const py::bytes& handle) {
    std::string s = handle;
    if (s.size() != sizeof(cudaIpcMemHandle_t)) throw std::invalid_argument("bad handle");
    cudaIpcMemHandle_t h;
    memcpy(&h, s.data(), sizeof(h));
    void* ptr = nullptr;
    SM120_CHECK(cudaIpcOpenMemHandle(&ptr, h, cudaIpcMemLazyEnablePeerAccess));
    return static_cast<uint8_t*>(ptr);
}

template <typename K>
int persistent_grid(K kernel, int device) {
    SM120_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                     SMEM_BYTES));
    int sms = 0, per_sm = 0;
    SM120_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device));
    SM120_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, kernel, THREADS, SMEM_BYTES));
    if (per_sm < 1) throw std::runtime_error("sm120: kernel does not fit on one SM");
    int grid = sms * per_sm;
    if (const char* e = std::getenv("MKERNEL_SM120_GRID")) {
        const int v = std::atoi(e);
        // Never exceed co-resident capacity: the schedules rely on it.
        if (v > 0 && v < grid) grid = v;
    }
    return grid;
}

}  // namespace

enum class Op { GEMM_RS, GEMM_AR, AG_GEMM };

struct Ctx {
    Op op;
    int M, N, K, L, g, R, n, device;
    uint32_t epoch = 0;

    uint8_t* arena = nullptr;
    size_t arena_bytes = 0;
    uint8_t* peer[MAX_LOCAL] = {};
    bool peers_open = false;

    // layout
    uint64_t flag_off = 0, done_off = 0, slot_off = 0, send_off = 0, recv_off = 0,
             c_off = 0, afull_off = 0;
    int arrival_slots = 0;

    internode::Session* session = nullptr;
    std::vector<std::string> peer_ips_store;
    std::vector<const char*> peer_ips_c;
    std::vector<int> peer_ports;
    bool rail_direct = false;
    uint8_t* rail = nullptr;   // direct rail: the rail peer's arena mapped here
    uint64_t arr_off = 0;      // direct rail: arrival flags inside the arena

    Ctx(const std::string& op_name, int M_, int N_, int K_, int L_, int g_, int R_, int n_,
        int device_, const std::string& peer_ip, int tcp_port, int num_qps, bool rail_direct_)
        : M(M_), N(N_), K(K_), L(L_), g(g_), R(R_), n(n_), device(device_),
          rail_direct(rail_direct_ && R_ == 2) {
        if (op_name == "gemm_rs") op = Op::GEMM_RS;
        else if (op_name == "gemm_ar") op = Op::GEMM_AR;
        else if (op_name == "ag_gemm") op = Op::AG_GEMM;
        else throw std::invalid_argument("op must be gemm_rs, gemm_ar or ag_gemm");
        if (L < 1 || L > MAX_LOCAL || g < 0 || g >= L) throw std::invalid_argument("bad L/g");
        if (R != 1 && R != 2) throw std::invalid_argument("R must be 1 or 2 (two-node only)");
        if (n < 0 || n >= R) throw std::invalid_argument("bad node index");
        const int W = L * R;
        if (M % (BM * W) || N % BN || K % BK || K < BK)
            throw std::invalid_argument("need M % (128*W) == 0, N % 128 == 0, K % 32 == 0");

        SM120_CHECK(cudaSetDevice(device));
        const int Ms = M / W;
        const size_t NT = (size_t)N / BN;
        size_t off = CTRL_BYTES;
        if (op == Op::AG_GEMM) {
            const size_t RT = (size_t)Ms / BM;
            const size_t NS = ((size_t)BM * K * 2 + SLICE_BYTES - 1) / SLICE_BYTES;
            arrival_slots = (int)(RT * NS);
            flag_off = off;
            off = align_up(off + (size_t)W * RT * NS * 4, 256);
            arr_off = off;
            off = align_up(off + (size_t)arrival_slots * 4, 4096);
            afull_off = off;
            off += (size_t)M * K * 2;
        } else {
            const bool ar = (op == Op::GEMM_AR);
            const size_t T = (size_t)(Ms / BM) * NT;
            const size_t nblk = (R == 2) ? 2 : 1;
            flag_off = off;
            off = align_up(off + nblk * L * T * 4, 256);
            done_off = off;
            off = align_up(off + (ar ? (size_t)(M / BM) * NT * 4 : 0), 256);
            arrival_slots = (int)(ar ? 2 * T : T);
            arr_off = off;
            off = align_up(off + (size_t)arrival_slots * 4, 4096);
            slot_off = off;
            off += nblk * L * T * TILE_BYTES;
            // send: [T node-partials (R==2)][T final tiles (AR, also on one node)]
            // recv: same split, RDMA target (R==2 only)
            const size_t send_tiles = ar ? 2 * T : (R == 2 ? T : 0);
            const size_t recv_tiles = (R == 2) ? (ar ? 2 * T : T) : 0;
            send_off = off;
            off += send_tiles * TILE_BYTES;
            recv_off = off;
            off += recv_tiles * TILE_BYTES;
            c_off = align_up(off, 4096);
            off = c_off + (ar ? (size_t)M * N * 2 : 0);
        }
        arena_bytes = align_up(off, 2 << 20);
        SM120_CHECK(cudaMalloc(&arena, arena_bytes));
        // Only control words and flags need zeroing; payload is always written
        // before its flag. Zero the whole header region up to the first payload.
        const size_t hdr = (op == Op::AG_GEMM) ? afull_off : slot_off;
        SM120_CHECK(cudaMemset(arena, 0, hdr));
        SM120_CHECK(cudaDeviceSynchronize());

        if (R == 2 && !rail_direct) {
            // Monotonic epochs + ">=" waits: never memset arrival flags between
            // iterations (that races with the peer's next-iteration writes).
            setenv("MKERNEL_COMMIT_EPOCH_SKIP_ARRIVAL_RESET", "1", 0);
            internode::SessionConfig cfg{};
            cfg.rank = n;
            cfg.local_gpu_buf = arena;
            cfg.local_gpu_buf_size = arena_bytes;
            cfg.external_recv_buf = arena;
            cfg.recv_buf_size = arena_bytes;
            cfg.num_tiles = arrival_slots;
            cfg.fifo_capacity = 4096;
            cfg.device_id = device;
            cfg.max_inflight = 512;
            cfg.num_qps = num_qps > 0 ? num_qps : 4;
            cfg.num_proxy_threads = 1;
            cfg.nic_name = nullptr;
            peer_ips_store = {peer_ip};
            peer_ips_c = {peer_ips_store[0].c_str()};
            peer_ports = {tcp_port};
            cfg.num_peers = 1;
            cfg.peer_ips = peer_ips_c.data();
            cfg.peer_tcp_ports = peer_ports.data();
            session = internode::create_session(cfg);
            if (!session) throw std::runtime_error("sm120: create_session failed");
        }
    }

    ~Ctx() {
        if (session) internode::destroy_session(session);
        cudaSetDevice(device);
        for (int p = 0; p < L; ++p)
            if (p != g && peer[p]) cudaIpcCloseMemHandle(peer[p]);
        if (rail) cudaIpcCloseMemHandle(rail);
        if (arena) cudaFree(arena);
    }

    /** Direct rail: handle = ipc_handle() of GPU g in the other group. */
    void open_rail(const py::bytes& handle) {
        if (!rail_direct) throw std::runtime_error("open_rail() needs rail_direct and R == 2");
        SM120_CHECK(cudaSetDevice(device));
        rail = open_ipc(handle);
    }

    py::bytes ipc_handle() const {
        cudaIpcMemHandle_t h;
        SM120_CHECK(cudaIpcGetMemHandle(&h, arena));
        return py::bytes(reinterpret_cast<const char*>(&h), sizeof(h));
    }

    /** handles[p] = ipc_handle() of local GPU p (own entry ignored). */
    void open_peers(const std::vector<py::bytes>& handles) {
        if ((int)handles.size() != L) throw std::invalid_argument("need L handles");
        SM120_CHECK(cudaSetDevice(device));
        for (int p = 0; p < L; ++p) peer[p] = (p == g) ? arena : open_ipc(handles[p]);
        peers_open = true;
    }

    /** Drop my mappings of the peers' arenas. Every rank calls this, then all
     *  barrier, before any rank frees its arena: freeing an allocation that a
     *  peer still has IPC-mapped is undefined. */
    void close_peers() {
        SM120_CHECK(cudaSetDevice(device));
        SM120_CHECK(cudaDeviceSynchronize());
        for (int p = 0; p < L; ++p) {
            if (p != g && peer[p]) SM120_CHECK(cudaIpcCloseMemHandle(peer[p]));
            peer[p] = nullptr;
        }
        if (rail) SM120_CHECK(cudaIpcCloseMemHandle(rail));
        rail = nullptr;
        peers_open = false;
    }

    /**
     * Phase 1 of an iteration. RDMA rail: quiesce GPU + proxy, then barrier all ranks. One node or
     * direct rail: nothing to do and no barrier needed, because every kernel first waits until all
     * GPUs it writes to have entered the same epoch (mk120::intra_start_barrier). All ranks must
     * make the same sequence of launches, and all launches of a context must go to one stream.
     */
    void prepare() {
        SM120_CHECK(cudaSetDevice(device));
        if (session) internode::prepare_epoch(session);
    }
    /** Phase 2: bump epoch (proxy writes it into the peer's arrival flags). */
    void commit() {
        SM120_CHECK(cudaSetDevice(device));
        ++epoch;
        if (epoch == 0) ++epoch;
        if (session) internode::commit_epoch(session, epoch);
    }

    IntraView intra() const {
        IntraView iv{};
        iv.L = L; iv.g = g; iv.R = R; iv.n = n;
        for (int p = 0; p < L; ++p) iv.arena[p] = peer[p];
        iv.rail = rail;
        return iv;
    }
    NetView net() const {
        NetView nv{};
        if (session) {
            nv.fifo = session->fifo_bundle;
            nv.arrival = internode::get_arrival_device_ptr(session);
            nv.num_lanes = session->num_qps;
        }
        if (rail_direct) {
            nv.arrival = reinterpret_cast<uint32_t*>(arena + arr_off);
            nv.peer_arena = rail;
            nv.peer_arrival = reinterpret_cast<uint32_t*>(rail + arr_off);
        }
        nv.peer_node = 1 - n;
        return nv;
    }

    /**
     * gemm_rs: A[M,K], B[K,N], out[M/W,N]
     * gemm_ar: A[M,K], B[K,N], out ignored (result in c_ptr())
     * ag_gemm: A = A_local[M/W,K], B[K,N], out = C[M,N]
     */
    void launch(int64_t A, int64_t B, int64_t out, int64_t stream) {
        if (!peers_open) throw std::runtime_error("call open_peers() first");
        if (epoch == 0) throw std::runtime_error("call prepare()/commit() before launch()");
        if (rail_direct && !rail) throw std::runtime_error("call open_rail() first");
        SM120_CHECK(cudaSetDevice(device));
        cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
        if (op == Op::AG_GEMM) {
            AgGemmParams p{};
            p.iv = intra(); p.net = net();
            p.A_local = reinterpret_cast<const bf16*>(A);
            p.B = reinterpret_cast<const bf16*>(B);
            p.C = reinterpret_cast<bf16*>(out);
            p.M = M; p.N = N; p.K = K; p.epoch = epoch;
            p.flag_off = flag_off; p.afull_off = afull_off;
            p.batches = lane_batches();
            const int grid = persistent_grid(ag_gemm_sm120_kernel, device);
            ag_gemm_sm120_kernel<<<grid, THREADS, SMEM_BYTES, st>>>(p);
        } else {
            GemmRSParams p{};
            p.iv = intra(); p.net = net();
            p.A = reinterpret_cast<const bf16*>(A);
            p.B = reinterpret_cast<const bf16*>(B);
            p.out = reinterpret_cast<bf16*>(out);
            p.M = M; p.N = N; p.K = K;
            p.all_reduce = (op == Op::GEMM_AR) ? 1 : 0;
            p.epoch = epoch;
            p.flag_off = flag_off; p.done_off = done_off; p.slot_off = slot_off;
            p.send_off = send_off; p.recv_off = recv_off; p.c_off = c_off;
            p.batches = lane_batches();
            const int grid = persistent_grid(gemm_rs_sm120_kernel, device);
            gemm_rs_sm120_kernel<<<grid, THREADS, SMEM_BYTES, st>>>(p);
        }
        SM120_CHECK(cudaGetLastError());
    }

    /**
     * GEMM+AR result C[M,N]. It lives in the arena and is valid from the end of a launch until the
     * next launch overwrites it, so queue its readers on the launch stream before launching again.
     */
    int64_t c_ptr() const {
        if (op != Op::GEMM_AR) throw std::runtime_error("c_ptr() is for gemm_ar only");
        return reinterpret_cast<int64_t>(arena + c_off);
    }

    py::dict info() const {
        py::dict d;
        d["arena_bytes"] = arena_bytes;
        d["arrival_slots"] = arrival_slots;
        d["epoch"] = epoch;
        d["num_qps"] = session ? session->num_qps : 0;
        d["rail"] = rail_direct ? "direct" : (session ? "rdma" : "none");
        d["batches"] = (R == 2) ? lane_batches() : 1;
        d["grid"] = (op == Op::AG_GEMM) ? persistent_grid(ag_gemm_sm120_kernel, device)
                                        : persistent_grid(gemm_rs_sm120_kernel, device);
        d["smem_bytes"] = SMEM_BYTES;
        return d;
    }
};

void gemm(int64_t A, int64_t B, int64_t C, int M, int N, int K, int64_t stream) {
    if (M % BM || N % BN || K % BK) throw std::invalid_argument("M,N % 128, K % 32");
    int dev = 0;
    SM120_CHECK(cudaGetDevice(&dev));
    const int grid = persistent_grid(gemm_sm120_kernel, dev);
    gemm_sm120_kernel<<<grid, THREADS, SMEM_BYTES, reinterpret_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const bf16*>(A), reinterpret_cast<const bf16*>(B),
        reinterpret_cast<bf16*>(C), M, N, K);
    SM120_CHECK(cudaGetLastError());
}

/** Topology probe used by bench/sm120/env_check.py. */
py::dict probe(int device) {
    py::dict d;
    cudaDeviceProp pr{};
    SM120_CHECK(cudaGetDeviceProperties(&pr, device));
    d["name"] = std::string(pr.name);
    d["cc"] = std::to_string(pr.major) + "." + std::to_string(pr.minor);
    d["sms"] = pr.multiProcessorCount;
    d["smem_optin"] = (int)pr.sharedMemPerBlockOptin;
    int count = 0;
    SM120_CHECK(cudaGetDeviceCount(&count));
    py::list p2p, atomics;
    for (int j = 0; j < count; ++j) {
        int a = 0, at = 0;
        if (j != device) {
            cudaDeviceCanAccessPeer(&a, device, j);
            cudaDeviceGetP2PAttribute(&at, cudaDevP2PAttrNativeAtomicSupported, device, j);
        }
        p2p.append(j == device ? 1 : a);
        atomics.append(at);
    }
    d["p2p"] = p2p;
    d["p2p_native_atomics"] = atomics;
    return d;
}

#include "ep_ops.inc"

PYBIND11_MODULE(mkernel_sm120, m) {
    m.doc() = "mKernel SM120 (RTX PRO 6000D) PCIe operators";
    py::class_<Ctx>(m, "Ctx")
        .def(py::init<const std::string&, int, int, int, int, int, int, int, int,
                      const std::string&, int, int, bool>(),
             py::arg("op"), py::arg("M"), py::arg("N"), py::arg("K"), py::arg("L"),
             py::arg("g"), py::arg("R"), py::arg("n"), py::arg("device"),
             py::arg("peer_ip") = "", py::arg("tcp_port") = 0, py::arg("num_qps") = 4,
             py::arg("rail_direct") = false)
        .def("ipc_handle", &Ctx::ipc_handle)
        .def("open_peers", &Ctx::open_peers)
        .def("open_rail", &Ctx::open_rail)
        .def("close_peers", &Ctx::close_peers)
        .def("prepare", &Ctx::prepare, py::call_guard<py::gil_scoped_release>())
        .def("commit", &Ctx::commit, py::call_guard<py::gil_scoped_release>())
        .def("launch", &Ctx::launch, py::arg("A"), py::arg("B"), py::arg("out"),
             py::arg("stream") = 0)
        .def("c_ptr", &Ctx::c_ptr)
        .def("info", &Ctx::info);
    m.def("gemm", &gemm, py::arg("A"), py::arg("B"), py::arg("C"), py::arg("M"), py::arg("N"),
          py::arg("K"), py::arg("stream") = 0);
    m.def("probe", &probe, py::arg("device"));
#ifdef MK120_NO_INTERNODE
    m.attr("internode") = false;
#else
    m.attr("internode") = true;
#endif
    m.attr("wait_timeout_s") = MK120_WAIT_TIMEOUT_S;
    register_ep_ops(m);
}
