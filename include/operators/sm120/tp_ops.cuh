#pragma once
/**
 * @file tp_ops.cuh
 * @brief SM120 fused TP kernels for PCIe nodes:
 *        GEMM+ReduceScatter, GEMM+AllReduce, AllGather+GEMM.
 *
 * Topology: R nodes (R = 1 or 2) x L GPUs per node (L <= 8), world W = R*L,
 * global rank = node * L + local. GPU g talks to the network only through its
 * own rail: one RC session to GPU g on the other node (same model as the
 * mKernel main-line internode path). Inside a node every GPU maps every other
 * GPU's arena through CUDA IPC and writes into it with plain PCIe P2P stores.
 * Makefile.sm120 builds without the RDMA session: R = 2 then means two halves of
 * one host (--vnode), and the rail is a direct P2P write to the peer GPU.
 *
 * Semantics (identical to bench/nccl_baseline_bench.py):
 *   GEMM+RS : A[M,K] @ B[K,N] summed over all W ranks; rank r keeps rows
 *             [r*M/W, (r+1)*M/W)  ->  out[M/W, N]
 *   GEMM+AR : same sum, every rank gets the full C[M,N]
 *   AG+GEMM : A_full = concat_r A_local_r ([M/W,K] each); C = A_full @ B[K,N]
 *
 * Per-GPU arena (one cudaMalloc, IPC-exported, and registered as the
 * session's local_data AND recv_buf, so every RDMA offset is an arena offset).
 * All byte offsets are computed on the host (src/sm120/mkernel_sm120.cu) and
 * passed in the params structs below.
 *
 * Work distribution: persistent CTAs (grid <= co-resident capacity) walk one
 * global task list in strides of gridDim.x. Phases are ordered so that a task
 * only ever waits on tasks of an earlier phase that have no waits of their
 * own, on this or another GPU, so the schedule cannot deadlock as long as all
 * CTAs are co-resident.
 */

#include "gemm_core.cuh"
#include "sync.cuh"
#include "../../comm/internode/d2h_fifo.cuh"

namespace mk120 {

// ---------------------------------------------------------------------------
// Rail (inter-node) handle
// ---------------------------------------------------------------------------
struct NetView {
    internode::D2HFifoDeviceBundle fifo;
    uint32_t* arrival;   // my arrival flags (session flags, or in my arena for a direct rail)
    int peer_node;       // node index of the rail peer
    int num_lanes;       // spread commands over this many logical lanes / QPs
    // Direct rail: both "nodes" are in one box (one per CPU socket), so the rail
    // peer's arena is IPC-mapped and written with P2P stores; no FIFO, no NIC.
    uint8_t* peer_arena;     // nullptr = use the RDMA path
    uint32_t* peer_arrival;  // the rail peer's arrival flags
};

/** Thread-0-only: enqueue one RDMA WRITE (data, then epoch flag on same QP). */
__device__ __forceinline__ void rail_write(const NetView& net, uint32_t tile_id,
                                           uint64_t local_off, uint64_t remote_off,
                                           uint32_t bytes) {
    internode::TransferCmd c{};
    c.cmd_type = internode::CmdType::WRITE;
    c.dst_rank = (uint8_t)net.peer_node;
    const uint32_t lane = tile_id % (uint32_t)(net.num_lanes > 0 ? net.num_lanes : 1);
    c.lane_id = (uint16_t)lane;
    c.tile_id = tile_id;
    c.remote_offset = remote_off;
    c.local_offset = local_off;
    c.bytes = bytes;
    c.src_view = 0;
    internode::D2HFifoDevice f = internode::gemm_ar_select_fifo_for_lane(net.fifo, lane);
    f.push(c);
}

/**
 * CTA-collective: hand arena bytes [local_off, local_off + bytes) to the rail
 * peer at remote_off, then publish its arrival flag tile_id. The bytes must be
 * complete and visible to this CTA. `bytes` is a multiple of 16.
 */
__device__ __forceinline__ void rail_send(const NetView& net, uint32_t tile_id, const uint8_t* mine,
                                          uint64_t local_off, uint64_t remote_off, uint32_t bytes,
                                          uint32_t epoch) {
    if (net.peer_arena != nullptr) {
        const uint8_t* src = mine + local_off;
        uint8_t* dst = net.peer_arena + remote_off;
        const uint32_t n16 = bytes / 16;
        for (uint32_t k = threadIdx.x; k < n16; k += THREADS)
            *reinterpret_cast<int4*>(dst + (size_t)k * 16) = ld_cg16(src + (size_t)k * 16);
        __threadfence_system();
        __syncthreads();
        if (threadIdx.x == 0) st_release_sys(net.peer_arrival + tile_id, epoch);
    } else if (threadIdx.x == 0) {
        rail_write(net, tile_id, local_off, remote_off, bytes);
    }
    __syncthreads();
}

/**
 * Task order of the two-node kernels. The work (`items`) is cut into `nb`
 * batches and up to 3 lanes; step u holds lane 0 of batch u, then lane 1 of
 * batch u-1, then lane 2 of batch u-2, so a batch's rail transfer overlaps the
 * next batch's compute. A task may only wait on tasks of a lower lane of the
 * same batch, of an earlier batch, or of an earlier phase of its own lane, on
 * this or another GPU: all of those have a smaller index, so no deadlock. With
 * nb = 1 this is all of lane 0, then lane 1, then lane 2.
 */
struct Lanes {
    int nb, items;
    long cost[3];  // tasks per item in each lane
    __device__ __forceinline__ long total() const { return (cost[0] + cost[1] + cost[2]) * items; }
    __device__ __forceinline__ void decode(long task, int& lane, int& first, int& count,
                                           long& i) const {
        const int per = (items + nb - 1) / nb;
        for (int u = 0;; ++u) {
            for (int l = 0; l < 3; ++l) {
                const int b = u - l;
                if (b < 0 || b >= nb) continue;
                const int f = b * per;
                const int c = min(per, items - f);
                if (c <= 0) continue;
                const long sz = cost[l] * c;
                if (task < sz) {
                    lane = l; first = f; count = c; i = task;
                    return;
                }
                task -= sz;
            }
        }
    }
};

__device__ __forceinline__ void cta_wait_sys(const uint32_t* p, uint32_t epoch) {
    if (threadIdx.x == 0) wait_sys(p, epoch);
    __syncthreads();
}

// ---------------------------------------------------------------------------
// GEMM + ReduceScatter / AllReduce
// ---------------------------------------------------------------------------
//
// Ms = M / W rows per owner, NT = N / 128, T = (Ms / 128) * NT tiles per owner.
// GPU g on node n is the intra-node reducer for two owner blocks:
//   blk 0: its own rows        (owner n*L + g)
//   blk 1: its rail peer's rows (owner (1-n)*L + g)          [R == 2 only]
// Phase 0 (R==2): compute partial tiles of remote-node owners, write them into
//          slot[blk=1][src=me][t] of reducer (owner's local index) + flag.
// Phase 1: same for local-node owners into slot[blk=0].
// Phase 2 (R==2): reduce blk 1 over the L slots, stage, RDMA to rail peer.
// Phase 3: reduce blk 0 over the L slots + rail peer's node-partial -> out.
// AR only:
// Phase 3 also broadcasts the final tile to the local peers' C and the rail peer.
// Phase 4 (R==2): forward rail peer's final tiles to local peers' C.
// Phase 5: wait until every tile of C has landed.
//
// Arena layout (offsets in bytes):
//   [ctrl 4 KB][slot_flags u32 2*L*T][done u32 (M/128)*NT (AR)]
//   [slots 2*L*T*32 KB][send 2*T*32 KB][recv 2*T*32 KB][C M*N*2 (AR)]
// Arrival tile ids: [0, T) node-partials (RS part), [T, 2T) final tiles (AR).

struct GemmRSParams {
    IntraView iv;
    NetView net;
    const bf16* A;   // [M, K]
    const bf16* B;   // [K, N]
    bf16* out;       // RS: [M/W, N] local tensor
    int M, N, K;
    int all_reduce;  // 0 = RS, 1 = AR
    uint32_t epoch;
    uint64_t flag_off, done_off, slot_off, send_off, recv_off, c_off;
    int batches;     // R==2: batches of the lane schedule
};

__device__ __forceinline__ void reduce_tile_into(const GemmRSParams& p, int blk, int t,
                                                 const uint8_t* extra, int4* dst_rowmajor,
                                                 int ld, int4* dst_contig) {
    const int T = (p.M / (p.iv.L * p.iv.R) / BM) * (p.N / BN);
    const uint8_t* mine = p.iv.arena[p.iv.g];
    // Wait for the L partial tiles of this (blk, t).
    if (threadIdx.x < p.iv.L) {
        const uint32_t* f = reinterpret_cast<const uint32_t*>(mine + p.flag_off) +
                            ((size_t)(blk * p.iv.L + threadIdx.x) * T + t);
        wait_sys(f, p.epoch);
    }
    __syncthreads();
#pragma unroll 1
    for (int it = 0; it < TILE_CHUNKS16 / THREADS; ++it) {
        const int idx = threadIdx.x + it * THREADS;
        float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        for (int s = 0; s < p.iv.L; ++s) {
            const uint8_t* slot = mine + p.slot_off +
                                  ((size_t)(blk * p.iv.L + s) * T + t) * TILE_BYTES;
            acc8_add(acc, ld_cg16(slot + (size_t)idx * 16));
        }
        if (extra) acc8_add(acc, ld_cg16(extra + (size_t)idx * 16));
        const int4 v = acc8_pack(acc);
        if (dst_contig) dst_contig[idx] = v;
        if (dst_rowmajor) {
            const int r = idx >> 4, ch = idx & 15;
            dst_rowmajor[(size_t)r * (ld / 8) + ch] = v;
        }
    }
}

/** Copy one contiguous 32 KB tile into row-major C of `L` GPUs (+ done flags). */
__device__ __forceinline__ void broadcast_tile(const GemmRSParams& p, const uint8_t* src,
                                               int owner, int tr, int tc) {
    const int NT = p.N / BN;
    const int Ms = p.M / (p.iv.L * p.iv.R);
    const size_t row0 = (size_t)owner * Ms + (size_t)tr * BM;
#pragma unroll 1
    for (int it = 0; it < TILE_CHUNKS16 / THREADS; ++it) {
        const int idx = threadIdx.x + it * THREADS;
        const int r = idx >> 4, ch = idx & 15;
        const int4 v = ld_cg16(src + (size_t)idx * 16);
        for (int q = 0; q < p.iv.L; ++q) {
            bf16* C = reinterpret_cast<bf16*>(p.iv.arena[q] + p.c_off);
            *reinterpret_cast<int4*>(C + (row0 + r) * p.N + (size_t)tc * BN + ch * 8) = v;
        }
    }
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x < p.iv.L) {
        const size_t gt = ((size_t)owner * (Ms / BM) + tr) * NT + tc;
        uint32_t* f = reinterpret_cast<uint32_t*>(p.iv.arena[threadIdx.x] + p.done_off) + gt;
        st_release_sys(f, p.epoch);
    }
    __syncthreads();
}

__global__ void __launch_bounds__(THREADS, 1)
gemm_rs_sm120_kernel(const __grid_constant__ GemmRSParams p) {
    extern __shared__ __align__(128) uint8_t smem[];
    const IntraView& iv = p.iv;
    const int L = iv.L, R = iv.R, g = iv.g, n = iv.n;
    const int W = L * R;
    const int Ms = p.M / W;
    const int NT = p.N / BN;
    const int T = (Ms / BM) * NT;
    const int me = n * L + g;
    const bool two = (R == 2);

    intra_start_barrier(iv, p.epoch);

    // lane 0: partials (remote owners first) and, two nodes, the node-partial
    // send; lane 1: final reduce; lane 2: AR forward of the rail peer's tiles.
    Lanes sch;
    sch.items = T;
    sch.nb = two ? max(1, min(p.batches, T)) : 1;
    sch.cost[0] = two ? 2 * L + 1 : L;
    sch.cost[1] = 1;
    sch.cost[2] = (p.all_reduce && two) ? 1 : 0;
    const long total = sch.total();

    Acc acc;
    for (long task = blockIdx.x; task < total; task += gridDim.x) {
        int lane, first, count;
        long i;
        sch.decode(task, lane, first, count, i);
        const long nrem = two ? (long)L * count : 0;
        const long ncomp = nrem + (long)L * count;
        if (lane == 0 && i < ncomp) {
            // ---- compute a partial tile for owner o --------------------------
            const int phase_remote = (i < nrem);
            if (!phase_remote) i -= nrem;
            const int t = first + (int)(i / L);
            const int go = (int)((i + g) % L);          // rotate reducers
            const int no = phase_remote ? (1 - n) : n;
            const int o = no * L + go;
            const int blk = phase_remote ? 1 : 0;
            const int tr = t / NT, tc = t % NT;
            gemm_tile(smem, p.A, p.K, p.B, p.N, o * Ms + tr * BM, tc * BN, p.K, acc);
            stage_tile_to_smem(smem, acc);
            uint8_t* slot = iv.arena[go] + p.slot_off +
                            ((size_t)(blk * L + g) * T + t) * TILE_BYTES;
            store_staged_tile_contig(smem, slot);
            __threadfence_system();
            __syncthreads();
            if (threadIdx.x == 0) {
                uint32_t* f = reinterpret_cast<uint32_t*>(iv.arena[go] + p.flag_off) +
                              ((size_t)(blk * L + g) * T + t);
                st_release_sys(f, p.epoch);
            }
            continue;
        }
        uint8_t* mine = iv.arena[g];
        if (lane == 0) {
            // ---- reduce blk 1 (rail peer's rows), ship node-partial ----------
            const int t = first + (int)(i - ncomp);
            uint8_t* stage = mine + p.send_off + (size_t)t * TILE_BYTES;
            reduce_tile_into(p, 1, t, nullptr, nullptr, 0, reinterpret_cast<int4*>(stage));
            __threadfence_system();
            __syncthreads();
            rail_send(p.net, (uint32_t)t, mine, p.send_off + (size_t)t * TILE_BYTES,
                      p.recv_off + (size_t)t * TILE_BYTES, TILE_BYTES, p.epoch);
            continue;
        }
        const int t = first + (int)i;
        const int tr = t / NT, tc = t % NT;
        if (lane == 1) {
            // ---- final reduce of my own rows ----------------------------------
            const uint8_t* extra = nullptr;
            if (two) {
                cta_wait_sys(p.net.arrival + t, p.epoch);
                extra = mine + p.recv_off + (size_t)t * TILE_BYTES;
            }
            if (!p.all_reduce) {
                int4* dst = reinterpret_cast<int4*>(p.out + (size_t)tr * BM * p.N + (size_t)tc * BN);
                reduce_tile_into(p, 0, t, extra, dst, p.N, nullptr);
            } else {
                // final tile -> send staging (AG half), then fan out
                uint8_t* stage = mine + p.send_off + (size_t)(T + t) * TILE_BYTES;
                reduce_tile_into(p, 0, t, extra, nullptr, 0, reinterpret_cast<int4*>(stage));
                __threadfence_system();
                __syncthreads();
                if (two) {
                    rail_send(p.net, (uint32_t)(T + t), mine,
                              p.send_off + (size_t)(T + t) * TILE_BYTES,
                              p.recv_off + (size_t)(T + t) * TILE_BYTES, TILE_BYTES, p.epoch);
                }
                broadcast_tile(p, stage, me, tr, tc);
            }
            continue;
        }
        {
            // ---- AR: forward rail peer's final tile to the whole node --------
            cta_wait_sys(p.net.arrival + T + t, p.epoch);
            const uint8_t* src = mine + p.recv_off + (size_t)(T + t) * TILE_BYTES;
            broadcast_tile(p, src, (1 - n) * L + g, tr, tc);
        }
    }

    if (p.all_reduce) {
        // ---- phase 5: C complete on this GPU --------------------------------
        const size_t tiles = (size_t)(p.M / BM) * NT;
        const uint32_t* done = reinterpret_cast<const uint32_t*>(iv.arena[g] + p.done_off);
        for (size_t k = (size_t)blockIdx.x * THREADS + threadIdx.x; k < tiles;
             k += (size_t)gridDim.x * THREADS) {
            wait_sys(done + k, p.epoch);
        }
        __syncthreads();
    }
}

// ---------------------------------------------------------------------------
// AllGather + GEMM
// ---------------------------------------------------------------------------
//
// Ms = M / W, RT = Ms / 128 row tiles per rank block, NT = N / 128. A row tile
// (128 x K) moves as NS slices of SLICE_BYTES.
// Arena: [ctrl 4 KB][ag_flag u32 W*RT*NS][arrival RT*NS (direct rail)]
//        [A_full M*K*2]. A_full is also the rail source and target (the rail
// peer's arena has the identical layout). Arrival tile ids: rt * NS + s.
// Lane 0 : copy my A_local slice into A_full of every local GPU (incl. mine),
//          flag them, then (R==2) send it to the rail peer.
// Lane 1 : (R==2) wait for the rail peer's slices and forward them to local
//          peers; compute C tiles whose A rows come from this node.
// Lane 2 : (R==2) compute C tiles whose A rows come from the other node.

struct AgGemmParams {
    IntraView iv;
    NetView net;
    const bf16* A_local;  // [M/W, K]
    const bf16* B;        // [K, N]
    bf16* C;              // [M, N] local tensor
    int M, N, K;
    uint32_t epoch;
    uint64_t flag_off, afull_off;
    int batches;          // R==2: batches of the lane schedule
};

__device__ __forceinline__ void ag_copy_slice(const AgGemmParams& p, const uint8_t* src_rowtile,
                                              int src_is_peer_written, int blk_rank, int rt,
                                              int s, int NS, int skip_local) {
    const size_t rt_bytes = (size_t)BM * p.K * 2;
    const size_t beg = (size_t)s * SLICE_BYTES;
    const size_t n16 = (rt_bytes - beg < SLICE_BYTES ? rt_bytes - beg : SLICE_BYTES) / 16;
    const int Ms = p.M / (p.iv.L * p.iv.R);
    const size_t off = p.afull_off + ((size_t)blk_rank * Ms + (size_t)rt * BM) * p.K * 2 + beg;
    const uint8_t* src = src_rowtile + beg;
#pragma unroll 1
    for (size_t k = threadIdx.x; k < n16; k += THREADS) {
        const int4 v = src_is_peer_written ? ld_cg16(src + k * 16)
                                           : *reinterpret_cast<const int4*>(src + k * 16);
        for (int q = 0; q < p.iv.L; ++q) {
            if (q == skip_local) continue;
            *reinterpret_cast<int4*>(p.iv.arena[q] + off + k * 16) = v;
        }
    }
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x < p.iv.L) {
        const int RT = Ms / BM;
        uint32_t* f = reinterpret_cast<uint32_t*>(p.iv.arena[threadIdx.x] + p.flag_off) +
                      (((size_t)blk_rank * RT + rt) * NS + s);
        st_release_sys(f, p.epoch);
    }
    __syncthreads();
}

__global__ void __launch_bounds__(THREADS, 1)
ag_gemm_sm120_kernel(const __grid_constant__ AgGemmParams p) {
    extern __shared__ __align__(128) uint8_t smem[];
    const IntraView& iv = p.iv;
    const int L = iv.L, R = iv.R, g = iv.g, n = iv.n;
    const int W = L * R;
    const int Ms = p.M / W;
    const int RT = Ms / BM;
    const int NT = p.N / BN;
    const int me = n * L + g;
    const bool two = (R == 2);
    const size_t rt_bytes = (size_t)BM * p.K * 2;
    const int NS = (int)((rt_bytes + SLICE_BYTES - 1) / SLICE_BYTES);

    intra_start_barrier(iv, p.epoch);

    Lanes sch;
    sch.items = RT;
    sch.nb = two ? max(1, min(p.batches, RT)) : 1;
    sch.cost[0] = NS;
    sch.cost[1] = (two ? NS : 0) + (long)L * NT;
    sch.cost[2] = two ? (long)L * NT : 0;
    const long total = sch.total();

    uint8_t* mine = iv.arena[g];
    const uint32_t* flags = reinterpret_cast<const uint32_t*>(mine + p.flag_off);
    const bf16* A_full = reinterpret_cast<const bf16*>(mine + p.afull_off);

    Acc acc;
    for (long task = blockIdx.x; task < total; task += gridDim.x) {
        int lane, first, count;
        long i;
        sch.decode(task, lane, first, count, i);
        if (lane == 0) {
            const int rt = first + (int)(i / NS), s = (int)(i % NS);
            const uint8_t* src = reinterpret_cast<const uint8_t*>(p.A_local + (size_t)rt * BM * p.K);
            ag_copy_slice(p, src, 0, me, rt, s, NS, -1);
            if (two) {
                const size_t beg = (size_t)s * SLICE_BYTES;
                const size_t len = rt_bytes - beg < SLICE_BYTES ? rt_bytes - beg : SLICE_BYTES;
                const uint64_t off = p.afull_off + ((uint64_t)me * Ms + (uint64_t)rt * BM) * p.K * 2 + beg;
                rail_send(p.net, (uint32_t)(rt * NS + s), mine, off, off, (uint32_t)len, p.epoch);
            }
            continue;
        }
        if (two && lane == 1) {
            if (i < (long)NS * count) {
                const int rt = first + (int)(i / NS), s = (int)(i % NS);
                const int src_rank = (1 - n) * L + g;
                cta_wait_sys(p.net.arrival + (size_t)rt * NS + s, p.epoch);
                const uint8_t* src = mine + p.afull_off +
                                     ((size_t)src_rank * Ms + (size_t)rt * BM) * p.K * 2;
                // The rail already placed the data in my A_full: forward to peers
                // and publish my own flag (skip rewriting my copy).
                ag_copy_slice(p, src, 1, src_rank, rt, s, NS, g);
                continue;
            }
            i -= (long)NS * count;
        }
        // ---- compute tile: order blocks starting at my own / my rail peer ---
        const bool local_phase = (lane == 1);
        const long ntile = (long)count * NT;
        const long t = i % ntile;
        const int bi = (int)(i / ntile);
        const int q = (local_phase ? n : 1 - n) * L + (g + bi) % L;
        const int rt = first + (int)(t / NT), tc = (int)(t % NT);
        const uint32_t* f = flags + ((size_t)q * RT + rt) * NS;
        for (int s = threadIdx.x; s < NS; s += THREADS) wait_sys(f + s, p.epoch);
        __syncthreads();
        const int m0 = q * Ms + rt * BM;
        gemm_tile(smem, A_full, p.K, p.B, p.N, m0, tc * BN, p.K, acc);
        stage_tile_to_smem(smem, acc);
        store_staged_tile_rowmajor(smem, p.C, p.N, m0, tc * BN);
    }
}

// ---------------------------------------------------------------------------
// Plain GEMM (single GPU) for bring-up / perf reference of the MMA core.
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(THREADS, 1)
gemm_sm120_kernel(const bf16* __restrict__ A, const bf16* __restrict__ B, bf16* __restrict__ C,
                  int M, int N, int K) {
    extern __shared__ __align__(128) uint8_t smem[];
    const int NT = N / BN;
    const int tiles = (M / BM) * NT;
    Acc acc;
    for (int t = blockIdx.x; t < tiles; t += gridDim.x) {
        const int m0 = (t / NT) * BM, n0 = (t % NT) * BN;
        gemm_tile(smem, A, K, B, N, m0, n0, K, acc);
        stage_tile_to_smem(smem, acc);
        store_staged_tile_rowmajor(smem, C, N, m0, n0);
    }
}

}  // namespace mk120
