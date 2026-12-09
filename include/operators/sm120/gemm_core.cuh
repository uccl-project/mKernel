#pragma once
/**
 * @file gemm_core.cuh
 * @brief SM120 (RTX PRO 6000 / 6000D, GeForce Blackwell) BF16 GEMM tile core.
 *
 * SM120 has no wgmma and no tcgen05, so the Hopper/B300 ThunderKittens MMA
 * paths in include/memory/ cannot be used. This core is a classic
 * Ampere-style pipeline that only uses instructions verified to assemble for
 * sm_120a with CUDA 13.2:
 *
 *   - cp.async.cg 16B global->shared, STAGES-deep ring
 *   - ldmatrix.x4 (A) / ldmatrix.x4.trans (B) from XOR-swizzled smem
 *   - mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32
 *
 * CTA tile 128x128x32, 8 warps (4 along M x 2 along N), warp tile 32x64.
 * Shared memory: STAGES * 16 KB = 64 KB for STAGES=4. That is below the
 * ~99 KB (101376 B) opt-in limit per block on SM120, which is the hard
 * constraint that the Hopper kernels (sized for 227 KB) violate.
 *
 * Layout contract (matches the mKernel release kernels):
 *   A: row-major [M, K] bf16, lda in elements
 *   B: row-major [K, N] bf16, ldb in elements
 *   M % 128 == 0, N % 128 == 0, K % 32 == 0, pointers 16-byte aligned.
 */

#include <cuda_bf16.h>
#include <cstdint>

namespace mk120 {

using bf16 = __nv_bfloat16;

constexpr int BM = 128;
constexpr int BN = 128;
constexpr int BK = 32;
constexpr int STAGES = 4;
constexpr int THREADS = 256;
constexpr int WARPS = THREADS / 32;
constexpr int WARP_M = 32;   // rows per warp
constexpr int WARP_N = 64;   // cols per warp
constexpr int MI = WARP_M / 16;  // m16 fragments per warp
constexpr int NI = WARP_N / 8;   // n8 fragments per warp

constexpr int A_STAGE_BYTES = BM * BK * 2;   // 8 KB
constexpr int B_STAGE_BYTES = BK * BN * 2;   // 8 KB
constexpr int STAGE_BYTES = A_STAGE_BYTES + B_STAGE_BYTES;
constexpr int PIPE_BYTES = STAGES * STAGE_BYTES;  // 64 KB

// Epilogue staging: bf16 [BM][C_LD], padded by 16 B per row so the
// fragment-ordered bf16x2 stores are bank-conflict free.
constexpr int C_LD = BN + 8;
constexpr int C_STAGE_BYTES = BM * C_LD * 2;      // 34 KB

constexpr int SMEM_BYTES = PIPE_BYTES > C_STAGE_BYTES ? PIPE_BYTES : C_STAGE_BYTES;
// SM120 opt-in limit per block (cudaDevAttrMaxSharedMemoryPerBlockOptin).
constexpr int SM120_MAX_SMEM_OPTIN = 101376;
static_assert(SMEM_BYTES <= SM120_MAX_SMEM_OPTIN, "SM120 smem budget exceeded");

constexpr int TILE_ELEMS = BM * BN;
constexpr int TILE_BYTES = TILE_ELEMS * 2;        // 32 KB, one contiguous tile
constexpr int TILE_CHUNKS16 = TILE_BYTES / 16;    // 2048 x 16 B

// ---------------------------------------------------------------------------
// PTX wrappers
// ---------------------------------------------------------------------------

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dst), "l"(src) : "memory");
}
__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}
template <int N>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t (&r)[4], uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}
__device__ __forceinline__ void ldmatrix_x4_trans(uint32_t (&r)[4], uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}

__device__ __forceinline__ void mma_bf16_16816(float (&d)[4], const uint32_t (&a)[4],
                                               uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// ---------------------------------------------------------------------------
// Swizzled smem addressing
//   A stage: 128 rows x 64 B (4 x 16 B chunks); chunk ^= (row >> 1) & 3
//   B stage:  32 rows x 256 B (16 x 16 B chunks); chunk ^= row & 7
// Both make every 8-row ldmatrix phase hit 8 distinct 16 B bank groups.
// ---------------------------------------------------------------------------

__device__ __forceinline__ uint32_t a_off(int row, int chunk) {
    return (uint32_t)(row * 64 + ((chunk ^ ((row >> 1) & 3)) << 4));
}
__device__ __forceinline__ uint32_t b_off(int row, int chunk) {
    return (uint32_t)(row * 256 + ((chunk ^ (row & 7)) << 4));
}

struct Acc {
    float v[MI][NI][4];
    __device__ __forceinline__ void zero() {
#pragma unroll
        for (int i = 0; i < MI; ++i)
#pragma unroll
            for (int j = 0; j < NI; ++j)
#pragma unroll
                for (int k = 0; k < 4; ++k) v[i][j][k] = 0.f;
    }
};

__device__ __forceinline__ void load_stage(uint8_t* smem, int stage,
                                           const bf16* __restrict__ A, int lda,
                                           const bf16* __restrict__ B, int ldb,
                                           int m0, int n0, int k0) {
    const int tid = threadIdx.x;
    const uint32_t sA = smem_u32(smem + stage * STAGE_BYTES);
    const uint32_t sB = sA + A_STAGE_BYTES;
#pragma unroll
    for (int it = 0; it < (BM * BK / 8) / THREADS; ++it) {   // 2
        const int idx = tid + it * THREADS;
        const int row = idx >> 2, ch = idx & 3;
        cp_async16(sA + a_off(row, ch), A + (size_t)(m0 + row) * lda + k0 + ch * 8);
    }
#pragma unroll
    for (int it = 0; it < (BK * BN / 8) / THREADS; ++it) {   // 2
        const int idx = tid + it * THREADS;
        const int row = idx >> 4, ch = idx & 15;
        cp_async16(sB + b_off(row, ch), B + (size_t)(k0 + row) * ldb + n0 + ch * 8);
    }
}

__device__ __forceinline__ void compute_stage(const uint8_t* smem, int stage, Acc& acc) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int wm = warp & 3;   // 0..3
    const int wn = warp >> 2;  // 0..1
    const uint32_t sA = smem_u32(smem + stage * STAGE_BYTES);
    const uint32_t sB = sA + A_STAGE_BYTES;

#pragma unroll
    for (int kk = 0; kk < BK / 16; ++kk) {
        uint32_t a[MI][4];
#pragma unroll
        for (int mi = 0; mi < MI; ++mi) {
            const int row = wm * WARP_M + mi * 16 + (lane & 15);
            const int ch = kk * 2 + (lane >> 4);
            ldmatrix_x4(a[mi], sA + a_off(row, ch));
        }
        uint32_t b[NI][2];
#pragma unroll
        for (int np = 0; np < NI / 2; ++np) {
            const int krow = kk * 16 + (lane & 7) + (((lane >> 3) & 1) << 3);
            const int ch = (wn * WARP_N + np * 16) / 8 + (lane >> 4);
            uint32_t r[4];
            ldmatrix_x4_trans(r, sB + b_off(krow, ch));
            b[np * 2 + 0][0] = r[0]; b[np * 2 + 0][1] = r[1];
            b[np * 2 + 1][0] = r[2]; b[np * 2 + 1][1] = r[3];
        }
#pragma unroll
        for (int mi = 0; mi < MI; ++mi)
#pragma unroll
            for (int ni = 0; ni < NI; ++ni)
                mma_bf16_16816(acc.v[mi][ni], a[mi], b[ni][0], b[ni][1]);
    }
}

/**
 * Full K loop for one 128x128 output tile. Returns with acc filled and all
 * cp.async groups drained; smem is free for the epilogue afterwards (the
 * caller must __syncthreads() before reusing it, see stage_tile_to_smem).
 */
__device__ __forceinline__ void gemm_tile(uint8_t* smem,
                                          const bf16* __restrict__ A, int lda,
                                          const bf16* __restrict__ B, int ldb,
                                          int m0, int n0, int K, Acc& acc) {
    acc.zero();
    __syncthreads();  // smem may still hold the previous tile's epilogue
    const int KT = K / BK;
#pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        if (s < KT) load_stage(smem, s, A, lda, B, ldb, m0, n0, s * BK);
        cp_async_commit();
    }
    for (int kt = 0; kt < KT; ++kt) {
        cp_async_wait<STAGES - 2>();
        __syncthreads();
        const int nk = kt + STAGES - 1;
        if (nk < KT) load_stage(smem, nk % STAGES, A, lda, B, ldb, m0, n0, nk * BK);
        cp_async_commit();
        compute_stage(smem, kt % STAGES, acc);
    }
    cp_async_wait<0>();
    __syncthreads();
}

/**
 * Row-gather variant of load_stage/gemm_tile: the 128 A rows are not consecutive.
 * Row r of the tile is `A + rowmap[r] * lda`, or `zero_row` (>= K zero elements) when
 * rowmap[r] < 0. Every thread always loads the same two tile rows (tid >> 2 and +64) and
 * chunk (tid & 3), so it resolves its two row base pointers once per tile.
 */
__device__ __forceinline__ void load_stage_g(uint8_t* smem, int stage, const bf16* a0,
                                             const bf16* a1, const bf16* __restrict__ B, int ldb,
                                             int n0, int k0) {
    const int tid = threadIdx.x;
    const uint32_t sA = smem_u32(smem + stage * STAGE_BYTES);
    const uint32_t sB = sA + A_STAGE_BYTES;
    const int row = tid >> 2, ch = tid & 3;
    cp_async16(sA + a_off(row, ch), a0 + k0);
    cp_async16(sA + a_off(row + 64, ch), a1 + k0);
#pragma unroll
    for (int it = 0; it < (BK * BN / 8) / THREADS; ++it) {   // 2
        const int idx = tid + it * THREADS;
        const int r = idx >> 4, c = idx & 15;
        cp_async16(sB + b_off(r, c), B + (size_t)(k0 + r) * ldb + n0 + c * 8);
    }
}

__device__ __forceinline__ void gemm_tile_g(uint8_t* smem, const bf16* __restrict__ A, int lda,
                                            const int* __restrict__ rowmap,
                                            const bf16* __restrict__ zero_row,
                                            const bf16* __restrict__ B, int ldb, int n0, int K,
                                            Acc& acc) {
    static_assert(BM * BK / 8 == 2 * THREADS && THREADS / 4 == BM / 2,
                  "gather loader assumes two A rows per thread (rows tid>>2 and +BM/2)");
    const int r0 = threadIdx.x >> 2, ch = threadIdx.x & 3;
    const int s0 = rowmap[r0], s1 = rowmap[r0 + 64];
    const bf16* a0 = (s0 >= 0 ? A + (size_t)s0 * lda : zero_row) + ch * 8;
    const bf16* a1 = (s1 >= 0 ? A + (size_t)s1 * lda : zero_row) + ch * 8;
    acc.zero();
    __syncthreads();  // smem may still hold the previous tile's epilogue
    const int KT = K / BK;
#pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        if (s < KT) load_stage_g(smem, s, a0, a1, B, ldb, n0, s * BK);
        cp_async_commit();
    }
    for (int kt = 0; kt < KT; ++kt) {
        cp_async_wait<STAGES - 2>();
        __syncthreads();
        const int nk = kt + STAGES - 1;
        if (nk < KT) load_stage_g(smem, nk % STAGES, a0, a1, B, ldb, n0, nk * BK);
        cp_async_commit();
        compute_stage(smem, kt % STAGES, acc);
    }
    cp_async_wait<0>();
    __syncthreads();
}

/** Write fp32 accumulators as bf16 into the padded smem staging tile. */
__device__ __forceinline__ void stage_tile_to_smem(uint8_t* smem, const Acc& acc) {
    bf16* sC = reinterpret_cast<bf16*>(smem);
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int wm = warp & 3, wn = warp >> 2;
#pragma unroll
    for (int mi = 0; mi < MI; ++mi) {
#pragma unroll
        for (int ni = 0; ni < NI; ++ni) {
            const int r = wm * WARP_M + mi * 16 + (lane >> 2);
            const int c = wn * WARP_N + ni * 8 + (lane & 3) * 2;
            *reinterpret_cast<__nv_bfloat162*>(&sC[r * C_LD + c]) =
                __floats2bfloat162_rn(acc.v[mi][ni][0], acc.v[mi][ni][1]);
            *reinterpret_cast<__nv_bfloat162*>(&sC[(r + 8) * C_LD + c]) =
                __floats2bfloat162_rn(acc.v[mi][ni][2], acc.v[mi][ni][3]);
        }
    }
    __syncthreads();
}

/**
 * Store the staged tile as one contiguous 32 KB tile-major block.
 * `dst` may be a local, P2P-mapped peer, or host-mapped pointer: every
 * store is a full 16 B vector and each warp covers 2 x 256 B contiguous rows,
 * which is the friendliest pattern for PCIe posted writes.
 */
__device__ __forceinline__ void store_staged_tile_contig(const uint8_t* smem, void* dst) {
    const bf16* sC = reinterpret_cast<const bf16*>(smem);
    int4* d = reinterpret_cast<int4*>(dst);
#pragma unroll
    for (int it = 0; it < TILE_CHUNKS16 / THREADS; ++it) {   // 8
        const int idx = threadIdx.x + it * THREADS;
        const int r = idx >> 4, ch = idx & 15;
        d[idx] = *reinterpret_cast<const int4*>(&sC[r * C_LD + ch * 8]);
    }
}

/** Store the staged tile into a row-major matrix (ld in elements). */
__device__ __forceinline__ void store_staged_tile_rowmajor(const uint8_t* smem, bf16* dst,
                                                           int ld, int m0, int n0) {
    const bf16* sC = reinterpret_cast<const bf16*>(smem);
#pragma unroll
    for (int it = 0; it < TILE_CHUNKS16 / THREADS; ++it) {
        const int idx = threadIdx.x + it * THREADS;
        const int r = idx >> 4, ch = idx & 15;
        *reinterpret_cast<int4*>(dst + (size_t)(m0 + r) * ld + n0 + ch * 8) =
            *reinterpret_cast<const int4*>(&sC[r * C_LD + ch * 8]);
    }
}

}  // namespace mk120
