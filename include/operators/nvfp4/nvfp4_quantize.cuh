/**
 * @file
 * @brief BF16 -> NVFP4 quantizers.
 *
 *  - quantize_swizzled: per-tensor fp32 scale, e4m3 scales written in the
 *    swizzled tcgen05 layout (see common/nvfp4.cuh). Rows may be split into
 *    `row_groups` independent groups (one per TP rank for GEMM+RS, whose A is
 *    viewed as [TP, M/TP, K]); each group is padded to a multiple of 128 rows
 *    in the scale tensor so a 128-row tile never straddles two groups.
 *  - quantize_per_token: one fp32 scale per row and linear e4m3 scales
 *    ([T, H/16]); this is the wire format of the NVFP4 MoE dispatch, where
 *    tokens from different ranks meet in one expert GEMM and therefore cannot
 *    share a per-tensor scale.
 *
 * All launches are asynchronous on `stream` and never synchronize the host.
 */
#pragma once

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <algorithm>
#include <cstdint>

#include "common/cuda_checks.cuh"
#include "common/nvfp4.cuh"

namespace nvfp4 {
namespace kernels {

__device__ __forceinline__ void load_bf16x64(const __nv_bfloat16* src, float (&v)[64]) {
    const uint4* p = reinterpret_cast<const uint4*>(src);
#pragma unroll
    for (int i = 0; i < 8; i++) {
        uint4 q = p[i];
        const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&q);
#pragma unroll
        for (int j = 0; j < 4; j++) {
            float2 f = __bfloat1622float2(h[j]);
            v[i * 8 + 2 * j] = f.x;
            v[i * 8 + 2 * j + 1] = f.y;
        }
    }
}

/// Quantize 64 values: writes 32 packed bytes and returns 4 scale bytes (k16 order).
__device__ __forceinline__ uint32_t quantize64(const float (&v)[64], float enc_global, uint4 (&packed)[2]) {
    uint32_t sf4 = 0;
#pragma unroll
    for (int b = 0; b < 4; b++) {
        float blk[16];
#pragma unroll
        for (int i = 0; i < 16; i++) blk[i] = v[b * 16 + i];
        uint2 p;
        const uint8_t sf = quantize_block16(blk, enc_global, p);
        sf4 |= uint32_t(sf) << (8 * b);
        if (b == 0) { packed[0].x = p.x; packed[0].y = p.y; }
        if (b == 1) { packed[0].z = p.x; packed[0].w = p.y; }
        if (b == 2) { packed[1].x = p.x; packed[1].y = p.y; }
        if (b == 3) { packed[1].z = p.x; packed[1].w = p.y; }
    }
    return sf4;
}

__global__ void amax_kernel(const __nv_bfloat16* __restrict__ x, size_t numel, float* __restrict__ amax) {
    float m = 0.f;
    const size_t n8 = numel / 8;
    const uint4* p = reinterpret_cast<const uint4*>(x);
    for (size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < n8; i += size_t(gridDim.x) * blockDim.x) {
        uint4 q = p[i];
        const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&q);
#pragma unroll
        for (int j = 0; j < 4; j++) {
            float2 f = __bfloat1622float2(h[j]);
            m = fmaxf(m, fmaxf(fabsf(f.x), fabsf(f.y)));
        }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, o));
    __shared__ float warp_max[32];
    if ((threadIdx.x & 31) == 0) warp_max[threadIdx.x >> 5] = m;
    __syncthreads();
    if (threadIdx.x < 32) {
        m = threadIdx.x < (blockDim.x >> 5) ? warp_max[threadIdx.x] : 0.f;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, o));
        // Non-negative floats order like their bit patterns.
        if (threadIdx.x == 0) atomicMax(reinterpret_cast<unsigned int*>(amax), __float_as_uint(m));
    }
}

/// One thread per (row, 64-value group).
__global__ void quantize_swizzled_kernel(const __nv_bfloat16* __restrict__ x,
                                         uint8_t* __restrict__ x_fp4,
                                         uint8_t* __restrict__ sf,
                                         float* __restrict__ amax_to_dec,
                                         int rows, int K, int rows_per_group) {
    const int num_k64 = K / SF_ATOM_K;
    const size_t idx = blockIdx.x * size_t(blockDim.x) + threadIdx.x;
    if (idx >= size_t(rows) * num_k64) return;
    const int row = int(idx / num_k64);
    const int k64 = int(idx % num_k64);
    const float enc_global = enc_global_from_amax(*amax_to_dec);

    float v[64];
    load_bf16x64(x + size_t(row) * K + size_t(k64) * 64, v);
    uint4 packed[2];
    const uint32_t sf4 = quantize64(v, enc_global, packed);

    uint4* dst = reinterpret_cast<uint4*>(x_fp4 + size_t(row) * (K / 2) + size_t(k64) * 32);
    dst[0] = packed[0];
    dst[1] = packed[1];

    const int group = row / rows_per_group;
    const int group_row = row % rows_per_group;
    const size_t group_base = size_t(group) * ceil_div(rows_per_group, SF_ATOM_ROWS) * num_k64 * SF_ATOM_BYTES;
    *reinterpret_cast<uint32_t*>(sf + group_base + sf_swizzled_offset4(group_row, k64, num_k64)) = sf4;
}

/// Replaces amax by dec_global = amax / (6*448) once every block has read it
/// (stream order guarantees that).
__global__ void amax_to_dec_kernel(float* amax_to_dec) {
    const float a = *amax_to_dec;
    *amax_to_dec = a > 0.f ? a / (FP4_MAX * E4M3_MAX) : 1.0f;
}

/// One CTA per token: token amax, then 64-value groups strided over threads.
__global__ void quantize_per_token_kernel(const __nv_bfloat16* __restrict__ x,
                                          uint8_t* __restrict__ x_fp4,
                                          uint8_t* __restrict__ sf_linear,
                                          float* __restrict__ dec,
                                          int H) {
    const int t = blockIdx.x;
    const __nv_bfloat16* row = x + size_t(t) * H;
    float m = 0.f;
    for (int i = threadIdx.x * 8; i < H; i += blockDim.x * 8) {
        uint4 q = *reinterpret_cast<const uint4*>(row + i);
        const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&q);
#pragma unroll
        for (int j = 0; j < 4; j++) {
            float2 f = __bfloat1622float2(h[j]);
            m = fmaxf(m, fmaxf(fabsf(f.x), fabsf(f.y)));
        }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, o));
    __shared__ float warp_max[32];
    __shared__ float token_amax;
    if ((threadIdx.x & 31) == 0) warp_max[threadIdx.x >> 5] = m;
    __syncthreads();
    if (threadIdx.x < 32) {
        m = threadIdx.x < (blockDim.x >> 5) ? warp_max[threadIdx.x] : 0.f;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, o));
        if (threadIdx.x == 0) token_amax = m;
    }
    __syncthreads();
    const float enc_global = enc_global_from_amax(token_amax);
    if (threadIdx.x == 0) dec[t] = 1.0f / enc_global;

    for (int k64 = threadIdx.x; k64 < H / 64; k64 += blockDim.x) {
        float v[64];
        load_bf16x64(row + size_t(k64) * 64, v);
        uint4 packed[2];
        const uint32_t sf4 = quantize64(v, enc_global, packed);
        uint4* dst = reinterpret_cast<uint4*>(x_fp4 + size_t(t) * (H / 2) + size_t(k64) * 32);
        dst[0] = packed[0];
        dst[1] = packed[1];
        *reinterpret_cast<uint32_t*>(sf_linear + size_t(t) * (H / 16) + size_t(k64) * 4) = sf4;
    }
}

}  // namespace kernels

/**
 * x [rows, K] bf16 row-major -> x_fp4 [rows, K/2], sf (swizzled, see
 * sf_swizzled_bytes(rows/rows_per_group, rows_per_group, K)), dec_global [1].
 * Requires K % 64 == 0 and rows % rows_per_group == 0.
 */
inline void quantize_swizzled(const __nv_bfloat16* x, uint8_t* x_fp4, uint8_t* sf, float* dec_global,
                              int rows, int K, int rows_per_group, cudaStream_t stream) {
    const int groups = rows / rows_per_group;
    if (rows_per_group % SF_ATOM_ROWS != 0) {
        // Padded scale rows must read as 0 (an e4m3 0x7f would be NaN).
        MKERNEL_CUDACHECK(cudaMemsetAsync(sf, 0, sf_swizzled_bytes(groups, rows_per_group, K), stream));
    }
    MKERNEL_CUDACHECK(cudaMemsetAsync(dec_global, 0, sizeof(float), stream));
    const size_t numel = size_t(rows) * K;
    const int amax_blocks = int(std::min<size_t>(1184, (numel / 8 + 255) / 256));
    kernels::amax_kernel<<<amax_blocks > 0 ? amax_blocks : 1, 256, 0, stream>>>(x, numel, dec_global);
    const size_t threads = size_t(rows) * (K / SF_ATOM_K);
    kernels::quantize_swizzled_kernel<<<unsigned((threads + 127) / 128), 128, 0, stream>>>(
        x, x_fp4, sf, dec_global, rows, K, rows_per_group);
    kernels::amax_to_dec_kernel<<<1, 1, 0, stream>>>(dec_global);
    MKERNEL_CUDACHECK(cudaGetLastError());
}

/// x [T, H] -> x_fp4 [T, H/2], sf_linear [T, H/16], dec [T]. H % 64 == 0.
inline void quantize_per_token(const __nv_bfloat16* x, uint8_t* x_fp4, uint8_t* sf_linear, float* dec,
                               int T, int H, cudaStream_t stream) {
    if (T == 0) return;
    kernels::quantize_per_token_kernel<<<T, 128, 0, stream>>>(x, x_fp4, sf_linear, dec, H);
    MKERNEL_CUDACHECK(cudaGetLastError());
}

}  // namespace nvfp4
