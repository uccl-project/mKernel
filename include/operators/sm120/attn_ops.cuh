#pragma once
/**
 * @file attn_ops.cuh
 * @brief SM120 context-parallel (ring) attention for PCIe nodes:
 *        non-causal, BF16, head dim 128.
 *
 * Semantics follow bench/ring_attention_bench.py: every rank holds
 * Q, K, V [B, Hh, S, 128] for its own S-slice of the sequence, and
 *   O = softmax(Q K_all^T / sqrt(128)) V_all
 * where K_all / V_all are the concatenation over all W = R*L ranks
 * (torch.nn.functional.scaled_dot_product_attention, non-causal).
 *
 * The Hopper kernel rotates K/V around a ring with NVSwitch / TMA traffic and
 * a 2-consumer-warpgroup wgmma pipeline. On PCIe nodes the cheapest pattern
 * is "push once, read locally": every GPU stores its K/V slice into every
 * local peer's arena (P2P writes) and sends it once over its rail; the rail
 * peer forwards it to its node. Each (source, b*h) chunk has its own epoch
 * flag, and the attention tasks consume sources in ring order (own slice,
 * local peers, then the other node, rail peer first), so compute on local
 * data overlaps with the network transfer of remote slices. A chunk moves as
 * NS slices of SLICE_BYTES (one flag each), spread over many CTAs.
 *
 * Compute: FlashAttention-2 style online softmax with mma.sync m16n8k16.
 * CTA = 8 warps = 128 query rows (16 per warp), K/V streamed in 64-key blocks,
 * double-buffered with cp.async: smem = 32 KB Q + 2 x (16 KB K + 16 KB V)
 * = 96 KB (< 99 KB opt-in limit).
 *
 * Arena: [ctrl][kv flags u32 W*BH*NS][arrival BH*NS (direct rail)]
 *        [KV  W x BH x {K,V} x S x 128 bf16]
 * Arrival tile ids: bh * NS + s (slice s of my rail peer's chunk bh).
 *
 * Lane 0: push slices of own chunk bh to all local arenas, then (R=2) send
 *         each over the rail                                     [BH*NS]
 * Lane 1: (R=2) forward the rail peer's slices to local peers    [BH*NS]
 *         attention task (bh, 128-row query block)               [BH*S/128]
 * R=2 runs the lanes over batches of bh (see Lanes).
 */

#include "tp_ops.cuh"

namespace mk120 {

constexpr int ATT_D = 128;
constexpr int ATT_BQ = 128;          // query rows per CTA
constexpr int ATT_BK = 64;           // keys per block
constexpr int ATT_ROW_BYTES = ATT_D * 2;                 // 256 B
constexpr int ATT_Q_BYTES = ATT_BQ * ATT_ROW_BYTES;      // 32 KB
constexpr int ATT_KV_BYTES = ATT_BK * ATT_ROW_BYTES;     // 16 KB
constexpr int ATT_SMEM_BYTES = ATT_Q_BYTES + 2 * 2 * ATT_KV_BYTES;   // 96 KB
static_assert(ATT_SMEM_BYTES <= SM120_MAX_SMEM_OPTIN, "attention smem over the SM120 limit");

struct AttnParams {
    IntraView iv;
    NetView net;
    int BH;            // batch * heads
    int S;             // sequence length per rank
    uint32_t epoch;
    float scale_log2;  // log2(e) / sqrt(D)
    const bf16* q;     // [BH, S, 128]
    const bf16* k;
    const bf16* v;
    bf16* o;           // [BH, S, 128]
    uint64_t kvflag_off, kv_off;
    int batches;       // R==2: batches of the lane schedule
};

__device__ __forceinline__ size_t att_chunk_bytes(const AttnParams& p) {
    return (size_t)2 * p.S * ATT_ROW_BYTES;
}
__device__ __forceinline__ uint64_t att_chunk_off(const AttnParams& p, int src, int bh) {
    return p.kv_off + ((uint64_t)src * p.BH + bh) * att_chunk_bytes(p);
}
__device__ __forceinline__ int att_slices(const AttnParams& p) {
    return (int)((att_chunk_bytes(p) + SLICE_BYTES - 1) / SLICE_BYTES);
}
/** Flag of slice 0 of chunk (src, bh); slice s is at +s. */
__device__ __forceinline__ uint32_t* att_flag(const AttnParams& p, uint8_t* arena, int src, int bh,
                                              int NS) {
    return reinterpret_cast<uint32_t*>(arena + p.kvflag_off) + ((size_t)src * p.BH + bh) * NS;
}
/** CTA-collective: wait for every slice of chunk (src, bh) in `arena`. */
__device__ __forceinline__ void att_wait_chunk(const AttnParams& p, uint8_t* arena, int src, int bh,
                                               int NS) {
    const uint32_t* f = att_flag(p, arena, src, bh, NS);
    for (int s = threadIdx.x; s < NS; s += THREADS) wait_sys(f + s, p.epoch);
    __syncthreads();
}

/** Ring order of K/V sources seen from GPU (n, g): own, local peers, rail peer, rest. */
__device__ __forceinline__ int att_src(const IntraView& iv, int i) {
    if (i < iv.L) return iv.n * iv.L + (iv.g + i) % iv.L;
    const int j = i - iv.L;
    return (1 - iv.n) * iv.L + (iv.g + j) % iv.L;
}

__device__ __forceinline__ uint32_t pack_bf16(float a, float b) {
    __nv_bfloat162 h = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<uint32_t*>(&h);
}

/** cp.async one 64-key K block and V block into stage `st`. */
__device__ __forceinline__ void att_load_kv(const AttnParams& p, uint8_t* smem, int st,
                                            int src, int bh, int blk) {
    const uint8_t* chunk = p.iv.arena[p.iv.g] + att_chunk_off(p, src, bh);
    const uint8_t* kg = chunk + (size_t)blk * ATT_BK * ATT_ROW_BYTES;
    const uint8_t* vg = chunk + (size_t)p.S * ATT_ROW_BYTES + (size_t)blk * ATT_BK * ATT_ROW_BYTES;
    const uint32_t sK = smem_u32(smem + ATT_Q_BYTES + st * 2 * ATT_KV_BYTES);
    const uint32_t sV = sK + ATT_KV_BYTES;
#pragma unroll
    for (int it = 0; it < (ATT_BK * 16) / THREADS; ++it) {   // 4
        const int idx = threadIdx.x + it * THREADS;
        const int r = idx >> 4, ch = idx & 15;
        cp_async16(sK + b_off(r, ch), kg + (size_t)r * ATT_ROW_BYTES + ch * 16);
        cp_async16(sV + b_off(r, ch), vg + (size_t)r * ATT_ROW_BYTES + ch * 16);
    }
}

/**
 * Copy slice sl of chunk (src, bh) from `from` (a peer-written chunk base) or,
 * with from == nullptr, from my own K/V tensors, into every local arena except
 * `skip`, then release its flag on all L.
 */
__device__ __forceinline__ void att_push_slice(const AttnParams& p, const uint8_t* from, int src,
                                               int bh, int sl, int NS, int skip) {
    const size_t chunk = att_chunk_bytes(p);
    const size_t beg = (size_t)sl * SLICE_BYTES;
    const size_t len = chunk - beg < SLICE_BYTES ? chunk - beg : SLICE_BYTES;
    const size_t half16 = chunk / 32;           // 16 B chunks of K (then V)
    const size_t end16 = (beg + len) / 16;
    const uint64_t off = att_chunk_off(p, src, bh);
#pragma unroll 1
    for (size_t k = beg / 16 + threadIdx.x; k < end16; k += THREADS) {
        int4 v;
        if (from != nullptr) {
            v = ld_cg16(from + k * 16);
        } else {
            // own tensors: first half of the chunk is K, second half V
            const bf16* t = (k < half16) ? p.k : p.v;
            const size_t kk = (k < half16) ? k : k - half16;
            v = reinterpret_cast<const int4*>(t + (size_t)bh * p.S * ATT_D)[kk];
        }
        for (int q = 0; q < p.iv.L; ++q) {
            if (q == skip) continue;
            *reinterpret_cast<int4*>(p.iv.arena[q] + off + k * 16) = v;
        }
    }
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x < p.iv.L)
        st_release_sys(att_flag(p, p.iv.arena[threadIdx.x], src, bh, NS) + sl, p.epoch);
    __syncthreads();
}

__global__ void __launch_bounds__(THREADS, 1)
ring_attn_sm120_kernel(const __grid_constant__ AttnParams p) {
    extern __shared__ __align__(128) uint8_t smem[];
    const IntraView& iv = p.iv;
    const int L = iv.L, R = iv.R, g = iv.g, n = iv.n;
    const int W = L * R;
    const bool two = (R == 2);
    const int me = n * L + g;
    const int QB = p.S / ATT_BQ;
    const int NB = p.S / ATT_BK;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    uint8_t* mine = iv.arena[g];

    intra_start_barrier(iv, p.epoch);

    const size_t chunk = att_chunk_bytes(p);
    const int NS = att_slices(p);

    Lanes sch;
    sch.items = p.BH;
    sch.nb = two ? max(1, min(p.batches, p.BH)) : 1;
    sch.cost[0] = NS;
    sch.cost[1] = (two ? NS : 0) + (long)QB;
    sch.cost[2] = 0;
    const long total = sch.total();

    for (long task = blockIdx.x; task < total; task += gridDim.x) {
        int phase, first, count;
        long i;
        sch.decode(task, phase, first, count, i);
        if (phase == 0) {
            const int bh = first + (int)(i / NS), sl = (int)(i % NS);
            att_push_slice(p, nullptr, me, bh, sl, NS, -1);
            if (two) {
                const size_t beg = (size_t)sl * SLICE_BYTES;
                const size_t len = chunk - beg < SLICE_BYTES ? chunk - beg : SLICE_BYTES;
                const uint64_t off = att_chunk_off(p, me, bh) + beg;
                rail_send(p.net, (uint32_t)(bh * NS + sl), mine, off, off, (uint32_t)len, p.epoch);
            }
            continue;
        }
        if (two) {
            if (i < (long)NS * count) {
                const int bh = first + (int)(i / NS), sl = (int)(i % NS);
                const int src = (1 - n) * L + g;
                cta_wait_sys(p.net.arrival + (size_t)bh * NS + sl, p.epoch);
                att_push_slice(p, mine + att_chunk_off(p, src, bh), src, bh, sl, NS, g);
                continue;
            }
            i -= (long)NS * count;
        }

        // ---- attention task ------------------------------------------------
        const int bh = first + (int)(i / QB), qb = (int)(i % QB);
        const uint32_t sQ = smem_u32(smem);
        {
            const bf16* qg = p.q + ((size_t)bh * p.S + (size_t)qb * ATT_BQ) * ATT_D;
            __syncthreads();   // previous task may still read smem
#pragma unroll
            for (int it = 0; it < (ATT_BQ * 16) / THREADS; ++it) {   // 8
                const int idx = threadIdx.x + it * THREADS;
                const int r = idx >> 4, ch = idx & 15;
                cp_async16(sQ + b_off(r, ch), qg + (size_t)r * ATT_D + ch * 8);
            }
        }
        const int total_blk = W * NB;
        att_wait_chunk(p, mine, att_src(iv, 0), bh, NS);
        att_load_kv(p, smem, 0, att_src(iv, 0), bh, 0);
        cp_async_commit();
        cp_async_wait<0>();
        __syncthreads();

        uint32_t qf[ATT_D / 16][4];
#pragma unroll
        for (int kk = 0; kk < ATT_D / 16; ++kk) {
            const int row = warp * 16 + (lane & 15);
            const int ch = kk * 2 + (lane >> 4);
            ldmatrix_x4(qf[kk], sQ + b_off(row, ch));
        }

        float o[ATT_D / 8][4];
#pragma unroll
        for (int a = 0; a < ATT_D / 8; ++a)
#pragma unroll
            for (int b = 0; b < 4; ++b) o[a][b] = 0.f;
        float m_r[2] = {-INFINITY, -INFINITY};
        float l_r[2] = {0.f, 0.f};

#pragma unroll 1
        for (int ib = 0; ib < total_blk; ++ib) {
            const int nx = ib + 1;
            if (nx < total_blk) {
                const int si = nx / NB;
                if (nx % NB == 0) att_wait_chunk(p, mine, att_src(iv, si), bh, NS);
                att_load_kv(p, smem, nx & 1, att_src(iv, si), bh, nx % NB);
            }
            cp_async_commit();
            cp_async_wait<1>();
            __syncthreads();

            const uint32_t sK = smem_u32(smem + ATT_Q_BYTES + (ib & 1) * 2 * ATT_KV_BYTES);
            const uint32_t sV = sK + ATT_KV_BYTES;

            // S = Q K^T  (16 x 64 per warp)
            float s[ATT_BK / 8][4];
#pragma unroll
            for (int a = 0; a < ATT_BK / 8; ++a)
#pragma unroll
                for (int b = 0; b < 4; ++b) s[a][b] = 0.f;
#pragma unroll
            for (int kk = 0; kk < ATT_D / 16; ++kk) {
#pragma unroll
                for (int np = 0; np < ATT_BK / 16; ++np) {
                    const int key = np * 16 + (lane & 7) + ((lane >> 4) << 3);
                    const int ch = kk * 2 + ((lane >> 3) & 1);
                    uint32_t r[4];
                    ldmatrix_x4(r, sK + b_off(key, ch));
                    mma_bf16_16816(s[2 * np], qf[kk], r[0], r[1]);
                    mma_bf16_16816(s[2 * np + 1], qf[kk], r[2], r[3]);
                }
            }

            // online softmax (rows lane/4 and lane/4 + 8 of this warp's 16)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                float mx = -INFINITY;
#pragma unroll
                for (int a = 0; a < ATT_BK / 8; ++a)
                    mx = fmaxf(mx, fmaxf(s[a][2 * h], s[a][2 * h + 1]));
                mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
                mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
                const float m_new = fmaxf(m_r[h], mx * p.scale_log2);
                const float alpha = exp2f(m_r[h] - m_new);
                m_r[h] = m_new;
                float rs = 0.f;
#pragma unroll
                for (int a = 0; a < ATT_BK / 8; ++a) {
                    s[a][2 * h] = exp2f(s[a][2 * h] * p.scale_log2 - m_new);
                    s[a][2 * h + 1] = exp2f(s[a][2 * h + 1] * p.scale_log2 - m_new);
                    rs += s[a][2 * h] + s[a][2 * h + 1];
                }
                l_r[h] = l_r[h] * alpha + rs;
#pragma unroll
                for (int a = 0; a < ATT_D / 8; ++a) {
                    o[a][2 * h] *= alpha;
                    o[a][2 * h + 1] *= alpha;
                }
            }

            // O += P V
#pragma unroll
            for (int kk = 0; kk < ATT_BK / 16; ++kk) {
                uint32_t a[4];
                a[0] = pack_bf16(s[2 * kk][0], s[2 * kk][1]);
                a[1] = pack_bf16(s[2 * kk][2], s[2 * kk][3]);
                a[2] = pack_bf16(s[2 * kk + 1][0], s[2 * kk + 1][1]);
                a[3] = pack_bf16(s[2 * kk + 1][2], s[2 * kk + 1][3]);
#pragma unroll
                for (int dp = 0; dp < ATT_D / 16; ++dp) {
                    const int key = kk * 16 + (lane & 7) + (((lane >> 3) & 1) << 3);
                    const int ch = dp * 2 + (lane >> 4);
                    uint32_t r[4];
                    ldmatrix_x4_trans(r, sV + b_off(key, ch));
                    mma_bf16_16816(o[2 * dp], a, r[0], r[1]);
                    mma_bf16_16816(o[2 * dp + 1], a, r[2], r[3]);
                }
            }
            __syncthreads();   // stage ib&1 is refilled at iteration ib+1
        }
        cp_async_wait<0>();

        // normalise and store
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            float l = l_r[h];
            l += __shfl_xor_sync(0xffffffffu, l, 1);
            l += __shfl_xor_sync(0xffffffffu, l, 2);
            const float inv = 1.f / l;
            const int row = qb * ATT_BQ + warp * 16 + (lane >> 2) + h * 8;
            bf16* orow = p.o + ((size_t)bh * p.S + row) * ATT_D;
#pragma unroll
            for (int a = 0; a < ATT_D / 8; ++a) {
                const int col = a * 8 + (lane & 3) * 2;
                *reinterpret_cast<__nv_bfloat162*>(orow + col) =
                    __floats2bfloat162_rn(o[a][2 * h] * inv, o[a][2 * h + 1] * inv);
            }
        }
    }
}

}  // namespace mk120
