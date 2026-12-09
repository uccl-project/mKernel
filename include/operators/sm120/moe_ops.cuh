#pragma once
/**
 * @file moe_ops.cuh
 * @brief SM120 expert-parallel MoE kernels for PCIe nodes:
 *        Dispatch+GEMM and Dispatch+FFN(SwiGLU)+Combine, deduplicated per destination GPU.
 *
 * Semantics follow bench/dispatch_gemm_bench.py and
 * bench/dispatch_gemm_glu_combine_bench.py:
 *   - W = R*L GPUs, E experts per GPU, every token picks TOP_K experts.
 *   - On the expert GPU each local expert owns a run of rows (one per routed token),
 *     padded to a multiple of 128. Padding rows are zero.
 *   - Dispatch+GEMM: out[rows, I] = A[rows, H] @ W[e][H, I].
 *   - FFN+Combine:   h = A @ W1[e][H, 2I]; act = silu(h[:, :I]) * h[:, I:];
 *                    y = act @ W2[e][I, H];
 *                    y_out[t] on the token owner = sum_k w[t,k] * y[row(t,k)].
 *
 * Per-destination-GPU dedup (this is the difference to the first version of these kernels):
 *   A token that routes several of its top-k experts to the same GPU crosses PCIe ONCE in each
 *   direction. Dispatch sends the token row to that GPU one time ("unique-token buffer" ubuf,
 *   one slot per (token, GPU) pair); the GEMM1 loader gathers its 128 A rows from ubuf through
 *   row_src[row] (cp.async from 128 row pointers; -1 = zero row for padding). Combine returns ONE
 *   weighted sum per (token, GPU) pair: GEMM2 writes weighted rows to a local buffer ybuf, a
 *   reduce task sums the rows of every pair in fp32 and sends the bf16 sum to the owner.
 *
 * Data movement (no multicast, no peer atomics, no P2P reads of payload):
 *   - R=2: every GPU mirrors tokens over its rail into the same-index GPU of the other node (one
 *     task per 128-token chunk), so every token a node needs is resident on it and a pair moves
 *     over PCIe exactly once and over the network never. With a direct rail only the tokens that
 *     have a pair on the other node cross, once each; with RDMA the whole token block is sent.
 *   - GPU s of node n serves the chunks of ubuf whose source is its own tokens or its mirror and
 *     pushes them into the expert GPU's ubuf (P2P store), then releases one flag per chunk.
 *   - Combine: pairs whose expert GPU is on the owner's node go straight into the owner's slot
 *     (comb); pairs of the other node are staged on the local GPU that shares the owner's rail
 *     (xs), summed per token there, and the sum is written over the rail into the owner's slot
 *     (direct rail: only for tokens that have such pairs; RDMA: for the wave's whole token range).
 *     The owner adds its slots in fp32. No atomics anywhere.
 *   - Waves: the owner's 128-token blocks are cut into Q waves. Expert rows, ubuf chunks and the
 *     combine traffic are ordered wave by wave so that dispatch, GEMMs, reduce and combine of
 *     different waves overlap. Q = 1 is a plain phase-by-phase schedule.
 *
 * All index tables are built on the host from the global routing (bench/sm120/moe_tables.py,
 * which also executes this very schedule on the CPU to prove it) and are identical in meaning on
 * every rank. The arena layout is identical on all GPUs (capacities are global maxima), so a
 * peer or the NIC can address my arena with my own offsets.
 *
 * Execution: persistent CTAs walk a host-built task list (type, a, b, tau). Every task waits only
 * for flags of tasks with a strictly lower tau (on this or another GPU) and every CTA queue is
 * sorted by tau, so with all CTAs co-resident the kernel cannot deadlock (tau is not needed here).
 *   comm_ctas == 0: CTA b takes sched[b], sched[b + grid], ...
 *   comm_ctas == Cc: CTAs [0, Cc) take the data-movement tasks sched[b : nA : Cc], the others the
 *                    GEMM tiles sched[nA + (b - Cc) :: grid - Cc].
 */

#include "tp_ops.cuh"

namespace mk120 {

/** FFN kernel smem: GEMM pipeline + a staged bf16 gate tile for the SwiGLU. */
constexpr int MOE_FFN_SMEM_BYTES = PIPE_BYTES + C_STAGE_BYTES;   // 100352 B
static_assert(MOE_FFN_SMEM_BYTES <= SM120_MAX_SMEM_OPTIN, "FFN smem over the SM120 limit");

constexpr int MOE_CH = 128;   // slots per ubuf chunk (= tokens per mirror chunk)

// task types of the schedule (keep in sync with T_* in bench/sm120/moe_tables.py)
enum MoeTask : int {
    MT_MIRROR = 0,   // a = token chunk: send my tokens of the chunk over the rail
    MT_PUSH = 1,     // a = push task: copy <= 128 unique tokens into an expert GPU's ubuf chunk
    MT_G1 = 2,       // a = row block, b = column tile: gather A rows, GEMM1 (+SwiGLU)
    MT_G2 = 3,       // a = row block, b = column tile: GEMM2, weighted rows -> ybuf
    MT_RED = 4,      // a = wave, b = column tile: per-pair sums of ybuf rows -> owner / forwarder
    MT_FWD = 5,      // a = wave, b = column tile: sum staged remote pairs per token, rail-send
    MT_OWN = 6,      // a = token block, b = column tile: owner sum -> y_out
};

struct MoeParams {
    IntraView iv;
    NetView net;
    int ffn;          // 0 = Dispatch+GEMM, 1 = Dispatch+FFN+Combine
    int H, I;         // hidden size, (per-projection) intermediate size
    int T_loc;        // tokens owned by this GPU
    int topk;
    int rows;         // my padded expert rows (multiple of 128)
    int NC;           // 128-token chunks of my tokens (= mirror chunks, = arrival slots 0..NC-1)
    int Q;            // waves
    int npl, npr;     // max local / remote pairs per token (combine slots per token)
    int cap_comb;     // slots per column tile in comb: T_loc * (npl + (R == 2))
    int cap_xs;       // slots per column tile in xs:   T_loc * (npr + 1)
    int ntasks, nA, comm_ctas;
    uint32_t epoch;

    const bf16* tokens;   // [T_loc, H]
    const bf16* W1;       // gemm: [E, H, I]   ffn: [E, H, 2I]
    const bf16* W2;       // ffn: [E, I, H]
    bf16* out;            // gemm: [rows, I]   ffn: y_out [T_loc, H]

    // host-built tables (device memory)
    const int4* sched;        // [ntasks] (type, a, b, tau)
    const int* rb_expert;     // [rows/128] local expert of each row block
    const int2* rb_dep;       // [rows/128] first / last ubuf chunk holding a live row of the block
    const int* row_src;       // [rows] ubuf slot of the row's token, -1 = padding row
    const float* row_w;       // ffn [rows] routing weight (0 for padding)
    const int* u_rows;        // ffn [n_items, topk] rows of every item (token, GPU pair), -1 padded
    const int2* u_dest;       // ffn [n_items] (slot, device | kind << 8) kind 0 = comb, 1 = xs
    const int* uw_ptr;        // ffn [Q + 1] first item of every wave
    const int* red_dep_ptr;   // ffn [Q + 1]
    const int* red_dep;       // ffn row blocks that hold rows of the items of a wave
    const int* wave_tb;       // ffn [Q + 1] first token block of every wave
    const int4* ptask;        // [npush] (dest local GPU, dest chunk, nvalid | mirror << 16, ptr)
    const int* psrc;          // [.] source token (local row) of every pushed slot
    const int* tok_slots;     // ffn [T_loc, npl + (R == 2)]: my comb slots of token t: local pair a at
                              // column a, and (R == 2) the rail sum at column npl; -1 = none
    const int* fwd_slots;     // ffn, R=2 [T_loc, npr]: my xs slot of pair b of my rail peer's token t
    const int* mir_ptr;       // R=2 [NC + 1]: range of mir_rows of every token chunk
    const int* mir_rows;      // R=2: my tokens that have a pair on the other node (increasing)

    // arena offsets (identical on every GPU)
    uint64_t dflag_off, aflag_off, dnflag_off, cflag_off, xflag_off, zero_off, ubuf_off, tok_off,
             mir_off, act_off, ybuf_off, comb_off, xs_off;
};

__device__ __forceinline__ uint32_t* moe_u32(uint8_t* base, uint64_t off) {
    return reinterpret_cast<uint32_t*>(base + off);
}

/** Warp-per-row copy of one row of `row_bytes` (multiple of 16). */
__device__ __forceinline__ void warp_copy_row(uint8_t* dst, const uint8_t* src, int row_bytes,
                                              bool src_peer_written) {
    const int lane = threadIdx.x & 31;
    for (int off = lane * 16; off < row_bytes; off += 32 * 16) {
        const int4 v = src_peer_written ? ld_cg16(src + off)
                                        : *reinterpret_cast<const int4*>(src + off);
        *reinterpret_cast<int4*>(dst + off) = v;
    }
}

__device__ __forceinline__ float silu_f(float x) { return x / (1.f + __expf(-x)); }

// ---------------------------------------------------------------------------
// Tasks. Every function is CTA-collective (all threads call it with the same arguments).
// ---------------------------------------------------------------------------

/**
 * MT_MIRROR: send my tokens of chunk c to the rail peer, then set its arrival[c]. Direct rail:
 * only the tokens it needs, written straight into its mirror buffer. RDMA: the whole chunk,
 * staged in my arena for the NIC.
 */
__device__ __forceinline__ void moe_task_mirror(const MoeParams& p, uint8_t* mine, int c) {
    const int row_bytes = p.H * 2;
    if (p.net.peer_arena != nullptr) {
        const uint8_t* tok = reinterpret_cast<const uint8_t*>(p.tokens);
        uint8_t* mir = p.net.peer_arena + p.mir_off;
        const int end = p.mir_ptr[c + 1];
        for (int i = p.mir_ptr[c] + (threadIdx.x >> 5); i < end; i += WARPS) {
            const size_t off = (size_t)p.mir_rows[i] * row_bytes;
            warp_copy_row(mir + off, tok + off, row_bytes, false);
        }
        __threadfence_system();
        __syncthreads();
        if (threadIdx.x == 0) st_release_sys(p.net.peer_arrival + c, p.epoch);
        __syncthreads();
        return;
    }
    const int r0 = c * BM;
    const int nr = min(BM, p.T_loc - r0);
    const uint8_t* src = reinterpret_cast<const uint8_t*>(p.tokens) + (size_t)r0 * row_bytes;
    uint8_t* dst = mine + p.tok_off + (size_t)r0 * row_bytes;
    const size_t n16 = (size_t)nr * row_bytes / 16;
    for (size_t k = threadIdx.x; k < n16; k += THREADS)
        reinterpret_cast<int4*>(dst)[k] = reinterpret_cast<const int4*>(src)[k];
    __threadfence_system();
    __syncthreads();
    rail_send(p.net, (uint32_t)c, mine, p.tok_off + (uint64_t)r0 * row_bytes,
              p.mir_off + (uint64_t)r0 * row_bytes, (uint32_t)((size_t)nr * row_bytes), p.epoch);
}

/** MT_PUSH: unique tokens -> slots [0, nv) of ubuf chunk ck of local GPU pl; flag dflag[ck]. */
__device__ __forceinline__ void moe_task_push(const MoeParams& p, uint8_t* mine, int a) {
    const IntraView& iv = p.iv;
    const int warp = threadIdx.x >> 5;
    const int row_bytes = p.H * 2;
    const int4 pt = p.ptask[a];
    const int nv = pt.z & 0xffff, which = pt.z >> 16, ptr = pt.w;
    if (which) {
        // psrc is increasing inside a chunk: wait once for every distinct mirror chunk
        for (int i = threadIdx.x; i < nv; i += THREADS) {
            const int b = p.psrc[ptr + i] / MOE_CH;
            if (i == 0 || p.psrc[ptr + i - 1] / MOE_CH != b) wait_sys(p.net.arrival + b, p.epoch);
        }
        __syncthreads();
    }
    uint8_t* dst = iv.arena[pt.x] + p.ubuf_off + (size_t)pt.y * MOE_CH * row_bytes;
    const uint8_t* src_base = which ? (mine + p.mir_off)
                                    : reinterpret_cast<const uint8_t*>(p.tokens);
    for (int i = warp; i < nv; i += WARPS)
        warp_copy_row(dst + (size_t)i * row_bytes, src_base + (size_t)p.psrc[ptr + i] * row_bytes,
                      row_bytes, which != 0);
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) st_release_sys(moe_u32(iv.arena[pt.x], p.dflag_off) + pt.y, p.epoch);
    __syncthreads();
}

/** MT_G1: tile (rb, j) of the first GEMM on gathered rows; ffn: SwiGLU fused, aflag[rb, j]. */
__device__ __forceinline__ void moe_task_g1(const MoeParams& p, uint8_t* smem, uint8_t* mine,
                                            Acc& acc, int rb, int j) {
    const int H = p.H, I = p.I, NJ1 = I / BN;
    const int2 dep = p.rb_dep[rb];
    for (int c = dep.x + threadIdx.x; c <= dep.y; c += THREADS)
        wait_sys(moe_u32(mine, p.dflag_off) + c, p.epoch);
    __syncthreads();
    const int e = p.rb_expert[rb];
    const bf16* ubuf = reinterpret_cast<const bf16*>(mine + p.ubuf_off);
    const bf16* zero = reinterpret_cast<const bf16*>(mine + p.zero_off);
    const int* rowmap = p.row_src + (size_t)rb * BM;
    if (!p.ffn) {
        const bf16* Wt = p.W1 + (size_t)e * H * I;
        gemm_tile_g(smem, ubuf, H, rowmap, zero, Wt, I, j * BN, H, acc);
        stage_tile_to_smem(smem, acc);
        store_staged_tile_rowmajor(smem, p.out, I, rb * BM, j * BN);
        return;
    }
    const bf16* Wt = p.W1 + (size_t)e * H * (2 * I);
    uint8_t* gate_s = smem + PIPE_BYTES;
    gemm_tile_g(smem, ubuf, H, rowmap, zero, Wt, 2 * I, j * BN, H, acc);          // gate
    stage_tile_to_smem(gate_s, acc);
    gemm_tile_g(smem, ubuf, H, rowmap, zero, Wt, 2 * I, I + j * BN, H, acc);      // up
    stage_tile_to_smem(smem, acc);
    const bf16* sg = reinterpret_cast<const bf16*>(gate_s);
    const bf16* su = reinterpret_cast<const bf16*>(smem);
    bf16* act = reinterpret_cast<bf16*>(mine + p.act_off);
#pragma unroll 1
    for (int it = 0; it < TILE_CHUNKS16 / THREADS; ++it) {
        const int idx = threadIdx.x + it * THREADS;
        const int r = idx >> 4, ch = idx & 15;
        const int4 gv = *reinterpret_cast<const int4*>(&sg[r * C_LD + ch * 8]);
        const int4 uv = *reinterpret_cast<const int4*>(&su[r * C_LD + ch * 8]);
        const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&gv);
        const __nv_bfloat162* u2 = reinterpret_cast<const __nv_bfloat162*>(&uv);
        int4 o;
        __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&o);
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const float2 gf = __bfloat1622float2(g2[q]);
            const float2 uf = __bfloat1622float2(u2[q]);
            o2[q] = __floats2bfloat162_rn(silu_f(gf.x) * uf.x, silu_f(gf.y) * uf.y);
        }
        *reinterpret_cast<int4*>(act + (size_t)(rb * BM + r) * I + j * BN + ch * 8) = o;
    }
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0)
        st_release_gpu(moe_u32(mine, p.aflag_off) + (size_t)rb * NJ1 + j, p.epoch);
}

/** MT_G2: tile (rb, j) of act @ W2, rows scaled by their routing weight -> ybuf; dnflag[rb, j]. */
__device__ __forceinline__ void moe_task_g2(const MoeParams& p, uint8_t* smem, uint8_t* mine,
                                            Acc& acc, int rb, int j) {
    const int H = p.H, I = p.I, NJ1 = I / BN, NJ2 = H / BN;
    for (int w = threadIdx.x; w < NJ1; w += THREADS)
        wait_gpu(moe_u32(mine, p.aflag_off) + (size_t)rb * NJ1 + w, p.epoch);
    __syncthreads();
    const int e = p.rb_expert[rb];
    const bf16* act = reinterpret_cast<const bf16*>(mine + p.act_off);
    gemm_tile(smem, act, I, p.W2 + (size_t)e * I * H, H, rb * BM, j * BN, I, acc);
    stage_tile_to_smem(smem, acc);
    const bf16* sC = reinterpret_cast<const bf16*>(smem);
    bf16* ybuf = reinterpret_cast<bf16*>(mine + p.ybuf_off);
#pragma unroll 1
    for (int it = 0; it < TILE_CHUNKS16 / THREADS; ++it) {
        const int idx = threadIdx.x + it * THREADS;
        const int r = idx >> 4, ch = idx & 15;
        const int row = rb * BM + r;
        const float w = p.row_w[row];
        const int4 v = *reinterpret_cast<const int4*>(&sC[r * C_LD + ch * 8]);
        float a8[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        acc8_add(a8, v);
#pragma unroll
        for (int q = 0; q < 8; ++q) a8[q] *= w;
        *reinterpret_cast<int4*>(ybuf + (size_t)row * H + j * BN + ch * 8) = acc8_pack(a8);
    }
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0)
        st_release_gpu(moe_u32(mine, p.dnflag_off) + (size_t)rb * NJ2 + j, p.epoch);
}

/**
 * MT_RED: wave q, column tile j. Sum the ybuf rows of every item (token, GPU pair) of the wave in
 * fp32, store the bf16 sum into its slot (owner's comb, or the forwarder's xs), then tell every
 * local GPU that my (q, j) column is complete (cflag, and xflag when R == 2).
 */
__device__ __forceinline__ void moe_task_red(const MoeParams& p, uint8_t* mine, int q, int j) {
    const IntraView& iv = p.iv;
    const int H = p.H, NJ2 = H / BN, L = iv.L;
    for (int d = p.red_dep_ptr[q] + threadIdx.x; d < p.red_dep_ptr[q + 1]; d += THREADS)
        wait_gpu(moe_u32(mine, p.dnflag_off) + (size_t)p.red_dep[d] * NJ2 + j, p.epoch);
    __syncthreads();
    const int u0 = p.uw_ptr[q], u1 = p.uw_ptr[q + 1];
    const uint8_t* ycol = mine + p.ybuf_off + (size_t)j * (BN * 2);
    for (long idx = threadIdx.x; idx < (long)(u1 - u0) * 16; idx += THREADS) {
        const int u = u0 + (int)(idx >> 4), ch = (int)(idx & 15);
        const int* rr = p.u_rows + (size_t)u * p.topk;
        float a8[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        for (int k = 0; k < p.topk; ++k) {
            const int r = rr[k];
            if (r < 0) break;
            acc8_add(a8, ld_cg16(ycol + (size_t)r * H * 2 + ch * 16));
        }
        const int2 d = p.u_dest[u];
        const int dev = d.y & 0xff, kind = d.y >> 8;
        uint8_t* base = iv.arena[dev] + (kind == 0 ? p.comb_off : p.xs_off);
        const size_t cap = (kind == 0) ? (size_t)p.cap_comb : (size_t)p.cap_xs;
        *reinterpret_cast<int4*>(base + ((size_t)j * cap + (size_t)d.x) * (BN * 2) + ch * 16) =
            acc8_pack(a8);
    }
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x < L) {
        const size_t fi = ((size_t)iv.g * p.Q + q) * NJ2 + j;
        st_release_sys(moe_u32(iv.arena[threadIdx.x], p.cflag_off) + fi, p.epoch);
        if (iv.R == 2) st_release_sys(moe_u32(iv.arena[threadIdx.x], p.xflag_off) + fi, p.epoch);
    }
    __syncthreads();
}

/**
 * MT_FWD (R == 2): wave q, column tile j. Sum the staged remote pairs of my rail peer's tokens
 * per token and hand the sums to the owner (arrival NC + q*NJ2 + j). Direct rail: each sum goes
 * straight into the owner's slot, only for tokens that have remote pairs (the owner reads no
 * other slot). RDMA: the wave's whole token range is staged and sent.
 */
__device__ __forceinline__ void moe_task_fwd(const MoeParams& p, uint8_t* mine, int q, int j) {
    const int NJ2 = p.H / BN, L = p.iv.L;
    for (int s = threadIdx.x; s < L; s += THREADS)
        wait_sys(moe_u32(mine, p.xflag_off) + ((size_t)s * p.Q + q) * NJ2 + j, p.epoch);
    __syncthreads();
    const int t0 = p.wave_tb[q] * MOE_CH, t1 = min(p.T_loc, p.wave_tb[q + 1] * MOE_CH);
    const uint8_t* staged = mine + p.xs_off + (size_t)j * p.cap_xs * (BN * 2);
    // token 0's sum: staged in my xs (RDMA) / the owner's comb slot
    const uint64_t loc = p.xs_off + ((uint64_t)j * p.cap_xs + (uint64_t)p.T_loc * p.npr) * (BN * 2);
    const uint64_t rem = p.comb_off + ((uint64_t)j * p.cap_comb + (uint64_t)p.T_loc * p.npl) * (BN * 2);
    const bool direct = p.net.peer_arena != nullptr;
    uint8_t* sums = direct ? p.net.peer_arena + rem : mine + loc;
    for (int it = threadIdx.x; it < (t1 - t0) * 16; it += THREADS) {
        const int t = t0 + (it >> 4), ch = it & 15;
        const int* fs = p.fwd_slots + (size_t)t * p.npr;
        if (direct && fs[0] < 0) continue;   // no remote pair
        float a8[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        for (int k = 0; k < p.npr; ++k)
            if (fs[k] >= 0) acc8_add(a8, ld_cg16(staged + (size_t)fs[k] * (BN * 2) + ch * 16));
        *reinterpret_cast<int4*>(sums + (size_t)t * (BN * 2) + ch * 16) = acc8_pack(a8);
    }
    __threadfence_system();
    __syncthreads();
    const uint32_t flag = (uint32_t)(p.NC + q * NJ2 + j);
    if (direct) {
        if (threadIdx.x == 0) st_release_sys(p.net.peer_arrival + flag, p.epoch);
        __syncthreads();
    } else {
        rail_send(p.net, flag, mine, loc + (uint64_t)t0 * (BN * 2), rem + (uint64_t)t0 * (BN * 2),
                  (uint32_t)((size_t)(t1 - t0) * (BN * 2)), p.epoch);
    }
}

/** MT_OWN: token block tb, column tile j: y_out = sum of my comb slots (+ the rail peer's sum). */
__device__ __forceinline__ void moe_task_own(const MoeParams& p, uint8_t* mine, int tb, int j) {
    const int H = p.H, NJ2 = H / BN, L = p.iv.L;
    int wq = 0;   // wave of the token block
    while (wq + 1 < p.Q && p.wave_tb[wq + 1] <= tb) ++wq;
    for (int s = threadIdx.x; s < L; s += THREADS)
        wait_sys(moe_u32(mine, p.cflag_off) + ((size_t)s * p.Q + wq) * NJ2 + j, p.epoch);
    if (p.iv.R == 2 && threadIdx.x == THREADS - 1)
        wait_sys(p.net.arrival + p.NC + wq * NJ2 + j, p.epoch);
    __syncthreads();
    const uint8_t* comb = mine + p.comb_off + (size_t)j * p.cap_comb * (BN * 2);
    const int ns = p.npl + (p.iv.R == 2);   // slots per token: local pairs, then the rail sum
#pragma unroll 1
    for (int it = 0; it < TILE_CHUNKS16 / THREADS; ++it) {
        const int idx = threadIdx.x + it * THREADS;
        const int r = idx >> 4, ch = idx & 15;
        const int t = tb * BM + r;
        if (t >= p.T_loc) continue;
        float a8[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        for (int k = 0; k < ns; ++k) {
            const int s = p.tok_slots[(size_t)t * ns + k];
            if (s >= 0) acc8_add(a8, ld_cg16(comb + (size_t)s * (BN * 2) + ch * 16));
        }
        *reinterpret_cast<int4*>(p.out + (size_t)t * H + j * BN + ch * 8) = acc8_pack(a8);
    }
}

__global__ void __launch_bounds__(THREADS, 1)
moe_sm120_kernel(const __grid_constant__ MoeParams p) {
    extern __shared__ __align__(128) uint8_t smem[];
    uint8_t* mine = p.iv.arena[p.iv.g];

    intra_start_barrier(p.iv, p.epoch);

    long i, end, stride;
    if (p.comm_ctas > 0) {
        if ((int)blockIdx.x < p.comm_ctas) {
            i = blockIdx.x; stride = p.comm_ctas; end = p.nA;
        } else {
            i = p.nA + (blockIdx.x - p.comm_ctas); stride = gridDim.x - p.comm_ctas; end = p.ntasks;
        }
    } else {
        i = blockIdx.x; stride = gridDim.x; end = p.ntasks;
    }

    Acc acc;
    for (; i < end; i += stride) {
        const int4 t = p.sched[i];
        switch (t.x) {
            case MT_MIRROR: moe_task_mirror(p, mine, t.y); break;
            case MT_PUSH:   moe_task_push(p, mine, t.y); break;
            case MT_G1:     moe_task_g1(p, smem, mine, acc, t.y, t.z); break;
            case MT_G2:     moe_task_g2(p, smem, mine, acc, t.y, t.z); break;
            case MT_RED:    moe_task_red(p, mine, t.y, t.z); break;
            case MT_FWD:    moe_task_fwd(p, mine, t.y, t.z); break;
            case MT_OWN:    moe_task_own(p, mine, t.y, t.z); break;
            default:        __trap();   // stale or corrupt schedule
        }
    }
}

}  // namespace mk120
