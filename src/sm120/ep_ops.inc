// ep_ops.inc — included by mkernel_sm120.cu (same translation unit).
//
// Host side of the SM120 MoE (Dispatch+GEMM, Dispatch+FFN+Combine) and ring
// attention kernels. Same life cycle as Ctx:
//   ctx = MoeCtx(...) / AttnCtx(...)
//   all_gather(ctx.ipc_handle()) inside the node -> ctx.open_peers(handles)
//   rail_direct (R == 2): ctx.open_rail(handle of GPU g in the other group)
//   MoE only: ctx.set_tables(dict of device pointers, ntasks, nA, comm_ctas) once
//   (tables and schedule from bench/sm120/moe_tables.py)
//   per iteration: ctx.prepare(); <global barrier>; ctx.commit(); ctx.launch(...)

#include <map>

#include "operators/sm120/moe_ops.cuh"
#include "operators/sm120/attn_ops.cuh"

namespace {

template <typename K>
int persistent_grid_smem(K kernel, int device, int smem) {
    SM120_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    int sms = 0, per_sm = 0;
    SM120_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device));
    SM120_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, kernel, THREADS, smem));
    if (per_sm < 1) throw std::runtime_error("sm120: kernel does not fit on one SM");
    int grid = sms * per_sm;
    if (const char* e = std::getenv("MKERNEL_SM120_GRID")) {
        const int v = std::atoi(e);
        if (v > 0 && v < grid) grid = v;
    }
    return grid;
}

/** Per-GPU IPC arena + optional rail session (shared by MoeCtx and AttnCtx). */
struct Fabric {
    int L = 1, g = 0, R = 1, n = 0, device = 0;
    uint32_t epoch = 0;
    uint8_t* arena = nullptr;
    size_t arena_bytes = 0;
    uint8_t* peer[MAX_LOCAL] = {};
    bool peers_open = false;
    internode::Session* session = nullptr;
    std::vector<std::string> peer_ips_store;
    std::vector<const char*> peer_ips_c;
    std::vector<int> peer_ports;
    bool rail_direct = false;
    uint8_t* rail = nullptr;   // direct rail: the rail peer's arena mapped here
    uint64_t arr_off = 0;      // direct rail: arrival flags (set before init)

    void check_topo() const {
        if (L < 1 || L > MAX_LOCAL || g < 0 || g >= L) throw std::invalid_argument("bad L/g");
        if (R != 1 && R != 2) throw std::invalid_argument("R must be 1 or 2 (two-node only)");
        if (n < 0 || n >= R) throw std::invalid_argument("bad node index");
    }

    /** Allocate `bytes`, zero [0, zero_bytes), create the rail session (R == 2). */
    void init(size_t bytes, size_t zero_bytes, int arrival_slots, const std::string& peer_ip,
              int tcp_port, int num_qps) {
        SM120_CHECK(cudaSetDevice(device));
        arena_bytes = align_up(bytes, 2 << 20);
        SM120_CHECK(cudaMalloc(&arena, arena_bytes));
        SM120_CHECK(cudaMemset(arena, 0, zero_bytes));
        SM120_CHECK(cudaDeviceSynchronize());
        rail_direct = rail_direct && R == 2;
        if (R == 2 && !rail_direct) {
            setenv("MKERNEL_COMMIT_EPOCH_SKIP_ARRIVAL_RESET", "1", 0);
            internode::SessionConfig cfg{};
            cfg.rank = n;
            cfg.local_gpu_buf = arena;
            cfg.local_gpu_buf_size = arena_bytes;
            cfg.external_recv_buf = arena;
            cfg.recv_buf_size = arena_bytes;
            cfg.num_tiles = arrival_slots > 0 ? arrival_slots : 1;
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

    void release() {
        if (session) internode::destroy_session(session);
        session = nullptr;
        cudaSetDevice(device);
        for (int p = 0; p < L; ++p)
            if (p != g && peer[p]) cudaIpcCloseMemHandle(peer[p]);
        if (rail) cudaIpcCloseMemHandle(rail);
        rail = nullptr;
        if (arena) cudaFree(arena);
        arena = nullptr;
    }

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
    void open_peers(const std::vector<py::bytes>& handles) {
        if ((int)handles.size() != L) throw std::invalid_argument("need L handles");
        SM120_CHECK(cudaSetDevice(device));
        for (int p = 0; p < L; ++p) peer[p] = (p == g) ? arena : open_ipc(handles[p]);
        peers_open = true;
    }
    /** See Ctx::close_peers(). */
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
    /** See Ctx::prepare(). */
    void prepare() {
        SM120_CHECK(cudaSetDevice(device));
        if (session) internode::prepare_epoch(session);
    }
    void commit() {
        SM120_CHECK(cudaSetDevice(device));
        ++epoch;
        if (epoch == 0) ++epoch;
        if (session) internode::commit_epoch(session, epoch);
    }
    void ready() const {
        if (!peers_open) throw std::runtime_error("call open_peers() first");
        if (epoch == 0) throw std::runtime_error("call prepare()/commit() before launch()");
        if (rail_direct && !rail) throw std::runtime_error("call open_rail() first");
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
};

}  // namespace

static const char* rail_name(const Fabric& f) {
    return f.rail_direct ? "direct" : (f.session ? "rdma" : "none");
}

/**
 * MoE context. mode = "dispatch_gemm" or "ffn_combine".
 *   T_loc      tokens per GPU, H hidden, I intermediate (per projection)
 *   cap_rows   max padded expert rows over ALL GPUs (same value on every rank)
 *   cap_chunks max 128-slot ubuf chunks over all GPUs, npl / npr max local / remote pairs per
 *              token, Q waves (all four: MoeLayout.cap_chunks / npl / npr / Q, same on every rank)
 *   rows       my padded expert rows
 */
struct MoeCtx {
    Fabric f;
    int ffn, H, I, T_loc, topk, cap_rows, cap_chunks, npl, npr, Q, rows;
    int NC, NJ1, NJ2, cap_comb, cap_xs;
    uint64_t tok_off = 0, mir_off = 0, ubuf_off = 0, zero_off = 0, dflag_off = 0, act_off = 0,
             aflag_off = 0, dnflag_off = 0, ybuf_off = 0, comb_off = 0, xs_off = 0, cflag_off = 0,
             xflag_off = 0;
    int arrival_slots = 0;
    MoeParams tables{};
    bool have_tables = false;

    MoeCtx(const std::string& mode, int H_, int I_, int T_loc_, int topk_, int cap_rows_,
           int cap_chunks_, int npl_, int npr_, int Q_, int rows_, int L, int g, int R, int n,
           int device, const std::string& peer_ip, int tcp_port, int num_qps, bool rail_direct)
        : H(H_), I(I_), T_loc(T_loc_), topk(topk_), cap_rows(cap_rows_), cap_chunks(cap_chunks_),
          npl(npl_), npr(npr_), Q(Q_), rows(rows_) {
        if (mode == "dispatch_gemm") ffn = 0;
        else if (mode == "ffn_combine") ffn = 1;
        else throw std::invalid_argument("mode must be dispatch_gemm or ffn_combine");
        f.L = L; f.g = g; f.R = R; f.n = n; f.device = device;
        f.rail_direct = rail_direct;
        f.check_topo();
        if (H % BN || I % BN || H < BK || I < BK) throw std::invalid_argument("need H, I % 128 == 0");
        if (cap_rows % BM || rows % BM || rows > cap_rows) throw std::invalid_argument("bad rows");
        if (T_loc < 1 || topk < 1 || topk > 64) throw std::invalid_argument("bad T_loc/topk");
        if (cap_chunks < 1 || npl < 1 || npr < 1) throw std::invalid_argument("bad table capacities");
        NC = (T_loc + BM - 1) / BM;
        if (Q < 1 || Q > NC) throw std::invalid_argument("waves must be in [1, T_loc / 128]");
        const bool two = (R == 2);
        NJ1 = I / BN;
        NJ2 = H / BN;
        const int cap_rb = cap_rows / BM;
        cap_comb = T_loc * (npl + (two ? 1 : 0));   // local pairs, plus one rail sum per token when R == 2
        cap_xs = T_loc * (npr + 1);     // staged remote pairs + my outgoing sum per token
        const size_t rowb = (size_t)H * 2;
        size_t off = CTRL_BYTES;
        dflag_off = off;  off = align_up(off + (size_t)cap_chunks * 4, 256);
        aflag_off = off;  off = align_up(off + (ffn ? (size_t)cap_rb * NJ1 * 4 : 0), 256);
        dnflag_off = off; off = align_up(off + (ffn ? (size_t)cap_rb * NJ2 * 4 : 0), 256);
        cflag_off = off;  off = align_up(off + (ffn ? (size_t)L * Q * NJ2 * 4 : 0), 256);
        xflag_off = off;  off = align_up(off + (ffn && two ? (size_t)L * Q * NJ2 * 4 : 0), 256);
        arrival_slots = NC + (ffn ? Q * NJ2 : 0);
        f.arr_off = off;  off = align_up(off + (size_t)arrival_slots * 4, 4096);
        zero_off = off;   off = align_up(off + rowb, 4096);   // one all-zero row for padding rows
        // flags, arrivals and the zero row start out zero; everything below is written first
        const size_t zero_to = off;
        ubuf_off = off;   off = align_up(off + (size_t)cap_chunks * MOE_CH * rowb, 4096);
        // RDMA only: tokens are staged here for the NIC (a direct rail writes from the input)
        tok_off = off;    off = align_up(off + (two && !rail_direct ? (size_t)T_loc * rowb : 0), 4096);
        mir_off = off;    off = align_up(off + (two ? (size_t)T_loc * rowb : 0), 4096);
        act_off = off;    off = align_up(off + (ffn ? (size_t)cap_rows * I * 2 : 0), 4096);
        ybuf_off = off;   off = align_up(off + (ffn ? (size_t)cap_rows * rowb : 0), 4096);
        comb_off = off;   off = align_up(off + (ffn ? (size_t)NJ2 * cap_comb * BN * 2 : 0), 4096);
        xs_off = off;     off = align_up(off + (ffn && two ? (size_t)NJ2 * cap_xs * BN * 2 : 0), 4096);
        f.init(off, zero_to, arrival_slots, peer_ip, tcp_port, num_qps);
    }
    ~MoeCtx() { f.release(); }

    /**
     * Routing tables: device pointers (tensor.data_ptr(), kept alive by the caller) by name, plus
     * the task counts. Names (see MoeParams): sched [ntasks, 4] int32, rb_expert, rb_dep [., 2],
     * row_src, ptask [., 4], psrc, mir_ptr [NC + 1] and mir_rows (R == 2), and for ffn_combine
     * row_w (f32), u_rows [., topk], u_dest [., 2], uw_ptr, red_dep_ptr, red_dep, wave_tb,
     * tok_slots [T_loc, npl + (R == 2)], fwd_slots [T_loc, npr] (R == 2).
     * comm_ctas > 0 means sched was built with split queues (first nA tasks = data movement).
     */
    void set_tables(const std::map<std::string, int64_t>& t, int ntasks, int nA, int comm_ctas) {
        auto need = [&](const char* k) -> int64_t {
            auto it = t.find(k);
            if (it == t.end() || it->second == 0)
                throw std::invalid_argument(std::string("set_tables: missing table ") + k);
            return it->second;
        };
        auto opt = [&](const char* k) -> int64_t {
            auto it = t.find(k);
            return it == t.end() ? 0 : it->second;
        };
        tables.sched = reinterpret_cast<const int4*>(need("sched"));
        tables.ntasks = ntasks;
        tables.nA = nA;
        tables.comm_ctas = comm_ctas;
        if (ntasks < 1 || nA < 0 || nA > ntasks || comm_ctas < 0 || (comm_ctas > 0 && nA < 1))
            throw std::invalid_argument("set_tables: bad task counts");
        tables.rb_expert = reinterpret_cast<const int*>(opt("rb_expert"));
        tables.rb_dep = reinterpret_cast<const int2*>(opt("rb_dep"));
        tables.row_src = reinterpret_cast<const int*>(opt("row_src"));
        tables.ptask = reinterpret_cast<const int4*>(opt("ptask"));
        tables.psrc = reinterpret_cast<const int*>(opt("psrc"));
        if (rows > 0 && (!tables.rb_expert || !tables.rb_dep || !tables.row_src))
            throw std::invalid_argument("set_tables: need rb_expert, rb_dep, row_src");
        tables.mir_ptr = reinterpret_cast<const int*>(f.R == 2 ? need("mir_ptr") : 0);
        tables.mir_rows = reinterpret_cast<const int*>(opt("mir_rows"));   // empty: nothing to send
        if (ffn) {
            // These are empty when this GPU gets no expert rows (tiny T); the kernel reads them only for rows > 0.
            tables.row_w = reinterpret_cast<const float*>(opt("row_w"));
            tables.u_rows = reinterpret_cast<const int*>(opt("u_rows"));
            tables.u_dest = reinterpret_cast<const int2*>(opt("u_dest"));
            if (rows > 0 && (!tables.row_w || !tables.u_rows || !tables.u_dest))
                throw std::invalid_argument("set_tables: need row_w, u_rows, u_dest");
            tables.uw_ptr = reinterpret_cast<const int*>(need("uw_ptr"));
            tables.red_dep_ptr = reinterpret_cast<const int*>(need("red_dep_ptr"));
            tables.red_dep = reinterpret_cast<const int*>(opt("red_dep"));
            tables.wave_tb = reinterpret_cast<const int*>(need("wave_tb"));
            tables.tok_slots = reinterpret_cast<const int*>(need("tok_slots"));
            tables.fwd_slots = reinterpret_cast<const int*>(f.R == 2 ? need("fwd_slots") : 0);
        }
        have_tables = true;
    }

    int smem() const { return ffn ? MOE_FFN_SMEM_BYTES : SMEM_BYTES; }

    /** tokens [T_loc,H]; W1 [E,H,I] or [E,H,2I]; W2 [E,I,H] (ffn); out [rows,I] or [T_loc,H]. */
    void launch(int64_t tokens, int64_t W1, int64_t W2, int64_t out, int64_t stream) {
        f.ready();
        if (!have_tables) throw std::runtime_error("call set_tables() first");
        SM120_CHECK(cudaSetDevice(f.device));
        const int grid = persistent_grid_smem(moe_sm120_kernel, f.device, smem());
        if (tables.comm_ctas >= grid)
            throw std::runtime_error("comm_ctas must be smaller than the grid");
        MoeParams p = tables;
        p.iv = f.intra(); p.net = f.net();
        p.ffn = ffn; p.H = H; p.I = I; p.T_loc = T_loc; p.topk = topk; p.rows = rows;
        p.NC = NC; p.Q = Q; p.npl = npl; p.npr = npr; p.cap_comb = cap_comb; p.cap_xs = cap_xs;
        p.epoch = f.epoch;
        p.tokens = reinterpret_cast<const bf16*>(tokens);
        p.W1 = reinterpret_cast<const bf16*>(W1);
        p.W2 = reinterpret_cast<const bf16*>(W2);
        p.out = reinterpret_cast<bf16*>(out);
        p.dflag_off = dflag_off; p.aflag_off = aflag_off; p.dnflag_off = dnflag_off;
        p.cflag_off = cflag_off; p.xflag_off = xflag_off; p.zero_off = zero_off;
        p.ubuf_off = ubuf_off; p.tok_off = tok_off; p.mir_off = mir_off; p.act_off = act_off;
        p.ybuf_off = ybuf_off; p.comb_off = comb_off; p.xs_off = xs_off;
        moe_sm120_kernel<<<grid, THREADS, smem(), reinterpret_cast<cudaStream_t>(stream)>>>(p);
        SM120_CHECK(cudaGetLastError());
    }

    py::dict info() const {
        SM120_CHECK(cudaSetDevice(f.device));
        py::dict d;
        d["arena_bytes"] = f.arena_bytes;
        d["arrival_slots"] = arrival_slots;
        d["epoch"] = f.epoch;
        d["num_qps"] = f.session ? f.session->num_qps : 0;
        d["rail"] = rail_name(f);
        d["grid"] = persistent_grid_smem(moe_sm120_kernel, f.device, smem());
        d["smem_bytes"] = smem();
        d["comm_ctas"] = tables.comm_ctas;
        d["tasks"] = tables.ntasks;
        return d;
    }
};

/** Ring attention context: q/k/v/o [BH, S, 128] bf16 per rank. */
struct AttnCtx {
    Fabric f;
    int BH, S;
    int arrival_slots = 0;
    uint64_t kvflag_off = 0, kv_off = 0;

    AttnCtx(int BH_, int S_, int L, int g, int R, int n, int device, const std::string& peer_ip,
            int tcp_port, int num_qps, bool rail_direct)
        : BH(BH_), S(S_) {
        f.L = L; f.g = g; f.R = R; f.n = n; f.device = device;
        f.rail_direct = rail_direct;
        f.check_topo();
        if (S % ATT_BQ || S < ATT_BQ || BH < 1) throw std::invalid_argument("need S % 128 == 0");
        const size_t W = (size_t)L * R;
        const size_t chunk = (size_t)2 * S * ATT_ROW_BYTES;
        if (chunk > 0xffffffffull) throw std::invalid_argument("S too large for one RDMA write");
        const size_t NS = (chunk + SLICE_BYTES - 1) / SLICE_BYTES;
        arrival_slots = (int)(BH * NS);
        size_t off = CTRL_BYTES;
        kvflag_off = off; off = align_up(off + W * BH * NS * 4, 256);
        f.arr_off = off;  off = align_up(off + (size_t)arrival_slots * 4, 4096);
        const size_t hdr = off;
        kv_off = off;     off += W * BH * chunk;
        f.init(off, hdr, arrival_slots, peer_ip, tcp_port, num_qps);
    }
    ~AttnCtx() { f.release(); }

    void launch(int64_t q, int64_t k, int64_t v, int64_t o, int64_t stream) {
        f.ready();
        SM120_CHECK(cudaSetDevice(f.device));
        AttnParams p{};
        p.iv = f.intra(); p.net = f.net();
        p.BH = BH; p.S = S; p.epoch = f.epoch;
        p.scale_log2 = 1.4426950408889634f / sqrtf((float)ATT_D);
        p.q = reinterpret_cast<const bf16*>(q);
        p.k = reinterpret_cast<const bf16*>(k);
        p.v = reinterpret_cast<const bf16*>(v);
        p.o = reinterpret_cast<bf16*>(o);
        p.kvflag_off = kvflag_off; p.kv_off = kv_off;
        p.batches = lane_batches();
        const int grid = persistent_grid_smem(ring_attn_sm120_kernel, f.device, ATT_SMEM_BYTES);
        ring_attn_sm120_kernel<<<grid, THREADS, ATT_SMEM_BYTES,
                                 reinterpret_cast<cudaStream_t>(stream)>>>(p);
        SM120_CHECK(cudaGetLastError());
    }

    py::dict info() const {
        py::dict d;
        d["arena_bytes"] = f.arena_bytes;
        d["arrival_slots"] = arrival_slots;
        d["epoch"] = f.epoch;
        d["num_qps"] = f.session ? f.session->num_qps : 0;
        d["rail"] = rail_name(f);
        d["batches"] = (f.R == 2) ? lane_batches() : 1;
        d["grid"] = persistent_grid_smem(ring_attn_sm120_kernel, f.device, ATT_SMEM_BYTES);
        d["smem_bytes"] = ATT_SMEM_BYTES;
        return d;
    }
};

void register_ep_ops(py::module_& m) {
    py::class_<MoeCtx>(m, "MoeCtx")
        .def(py::init<const std::string&, int, int, int, int, int, int, int, int, int, int, int, int,
                      int, int, int, const std::string&, int, int, bool>(),
             py::arg("mode"), py::arg("H"), py::arg("I"), py::arg("T_loc"), py::arg("topk"),
             py::arg("cap_rows"), py::arg("cap_chunks"), py::arg("npl"), py::arg("npr"),
             py::arg("Q"), py::arg("rows"), py::arg("L"), py::arg("g"), py::arg("R"),
             py::arg("n"), py::arg("device"), py::arg("peer_ip") = "", py::arg("tcp_port") = 0,
             py::arg("num_qps") = 4, py::arg("rail_direct") = false)
        .def("ipc_handle", [](const MoeCtx& c) { return c.f.ipc_handle(); })
        .def("open_peers", [](MoeCtx& c, const std::vector<py::bytes>& h) { c.f.open_peers(h); })
        .def("open_rail", [](MoeCtx& c, const py::bytes& h) { c.f.open_rail(h); })
        .def("close_peers", [](MoeCtx& c) { c.f.close_peers(); })
        .def("prepare", [](MoeCtx& c) { c.f.prepare(); }, py::call_guard<py::gil_scoped_release>())
        .def("commit", [](MoeCtx& c) { c.f.commit(); }, py::call_guard<py::gil_scoped_release>())
        .def("set_tables", &MoeCtx::set_tables, py::arg("tables"), py::arg("ntasks"),
             py::arg("nA"), py::arg("comm_ctas") = 0)
        .def("launch", &MoeCtx::launch, py::arg("tokens"), py::arg("W1"), py::arg("W2"),
             py::arg("out"), py::arg("stream") = 0)
        .def("info", &MoeCtx::info);
    py::class_<AttnCtx>(m, "AttnCtx")
        .def(py::init<int, int, int, int, int, int, int, const std::string&, int, int, bool>(),
             py::arg("BH"), py::arg("S"), py::arg("L"), py::arg("g"), py::arg("R"), py::arg("n"),
             py::arg("device"), py::arg("peer_ip") = "", py::arg("tcp_port") = 0,
             py::arg("num_qps") = 4, py::arg("rail_direct") = false)
        .def("ipc_handle", [](const AttnCtx& c) { return c.f.ipc_handle(); })
        .def("open_peers", [](AttnCtx& c, const std::vector<py::bytes>& h) { c.f.open_peers(h); })
        .def("open_rail", [](AttnCtx& c, const py::bytes& h) { c.f.open_rail(h); })
        .def("close_peers", [](AttnCtx& c) { c.f.close_peers(); })
        .def("prepare", [](AttnCtx& c) { c.f.prepare(); }, py::call_guard<py::gil_scoped_release>())
        .def("commit", [](AttnCtx& c) { c.f.commit(); }, py::call_guard<py::gil_scoped_release>())
        .def("launch", &AttnCtx::launch, py::arg("q"), py::arg("k"), py::arg("v"), py::arg("o"),
             py::arg("stream") = 0)
        .def("info", &AttnCtx::info);
}
