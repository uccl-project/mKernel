/**
 * @file
 * @brief NVFP4 (e2m1 values, e4m3 scale per 16 values, fp32 per-tensor scale)
 *        helpers shared by the quantizer, the NVFP4 GEMM collectives and the
 *        NVFP4 MoE dispatch.
 *
 * Numerics follow NVIDIA's NVFP4 recipe (same as ThunderKittens'
 * kernels/gemm/nvfp4_b200/test_quantize.py):
 *
 *   enc_global  = 6 * 448 / amax                    (amax over the tensor, or a token)
 *   sf_e4m3     = e4m3_satfinite(amax16 / 6 * enc_global)
 *   x_fp4       = e2m1_rn_satfinite(x * enc_global / float(sf_e4m3))
 *   x          ~= x_fp4 * float(sf_e4m3) * dec_global,  dec_global = 1 / enc_global
 *
 * A GEMM over NVFP4 operands therefore accumulates sum(a_fp4*sa * b_fp4*sb) in
 * the tensor core and the epilogue multiplies by dec_global(A) * dec_global(B).
 *
 * Scale-factor layout consumed by tcgen05.mma ...block_scale.scale_vec::4X
 * (one 512 B "atom" per 128 rows x 64 K-values, loaded with tcgen05.cp
 * 32x128b.warpx4):
 *
 *   sf[(rb * (K/64) + k64) * 512 + (r % 32) * 16 + ((r % 128) / 32) * 4 + (k16 % 4)]
 *
 * with rb = r / 128, k64 = k / 64, k16 = k / 16. The four scales of one row and
 * one 64-wide K group are 4 contiguous bytes, which is what lets the MoE
 * dispatch scatter a single token's scales into a swizzled destination.
 */
#pragma once

#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp8.h>

namespace nvfp4 {

static constexpr int BLOCK = 16;             // values per e4m3 scale
static constexpr int SF_ATOM_ROWS = 128;     // rows per swizzled scale atom
static constexpr int SF_ATOM_K = 64;         // K values per swizzled scale atom
static constexpr int SF_ATOM_BYTES = 512;
static constexpr float FP4_MAX = 6.0f;
static constexpr float E4M3_MAX = 448.0f;

__host__ __device__ constexpr int ceil_div(int a, int b) { return (a + b - 1) / b; }

/// Bytes of a swizzled scale tensor for `groups` independent row groups of
/// `rows_per_group` rows each (each group padded to 128 rows) and K columns.
__host__ __device__ constexpr size_t sf_swizzled_bytes(int groups, int rows_per_group, int K) {
    return size_t(groups) * ceil_div(rows_per_group, SF_ATOM_ROWS) * (K / SF_ATOM_K) * SF_ATOM_BYTES;
}

/// Byte offset of the 4 scales (k16 = 4*k64 .. 4*k64+3) of row `r` in a
/// swizzled scale tensor whose rows are padded to `row_blocks` * 128.
__host__ __device__ inline size_t sf_swizzled_offset4(int r, int k64, int num_k64) {
    const int rb = r / SF_ATOM_ROWS;
    const int rr = r % SF_ATOM_ROWS;
    return (size_t(rb) * num_k64 + k64) * SF_ATOM_BYTES + (rr % 32) * 16 + (rr / 32) * 4;
}

#if defined(__CUDACC__)

/// float -> e4m3 (saturating), returned as its raw byte.
__device__ __forceinline__ uint8_t f32_to_e4m3(float v) {
    return static_cast<uint8_t>(__nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3));
}

__device__ __forceinline__ float e4m3_to_f32(uint8_t v) {
    __half_raw h = __nv_cvt_fp8_to_halfraw(static_cast<__nv_fp8_storage_t>(v), __NV_E4M3);
    return __half2float(__half(h));
}

/// Eight floats -> eight e2m1 values packed in 4 bytes (first value in the
/// low nibble of byte 0), round-to-nearest-even with saturation to +-6.
__device__ __forceinline__ uint32_t f32x8_to_e2m1x8(const float (&x)[8]) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    uint32_t out;
    asm volatile(
        "{\n"
        ".reg .b8 b0, b1, b2, b3;\n"
        "cvt.rn.satfinite.e2m1x2.f32 b0, %2, %1;\n"
        "cvt.rn.satfinite.e2m1x2.f32 b1, %4, %3;\n"
        "cvt.rn.satfinite.e2m1x2.f32 b2, %6, %5;\n"
        "cvt.rn.satfinite.e2m1x2.f32 b3, %8, %7;\n"
        "mov.b32 %0, {b0, b1, b2, b3};\n"
        "}\n"
        : "=r"(out)
        : "f"(x[0]), "f"(x[1]), "f"(x[2]), "f"(x[3]), "f"(x[4]), "f"(x[5]), "f"(x[6]), "f"(x[7]));
    return out;
#else
    // Reference path (also documents the encoding): magnitudes
    // {0, .5, 1, 1.5, 2, 3, 4, 6}, sign in bit 3, ties to even code.
    uint32_t out = 0;
    for (int i = 0; i < 8; i++) {
        const float a = fabsf(x[i]);
        uint32_t code;
        if      (a <= 0.25f) code = 0;
        else if (a <  0.75f) code = 1;
        else if (a <= 1.25f) code = 2;
        else if (a <  1.75f) code = 3;
        else if (a <= 2.5f)  code = 4;
        else if (a <  3.5f)  code = 5;
        else if (a <= 5.0f)  code = 6;
        else                 code = 7;
        if (x[i] < 0.f && code != 0) code |= 0x8;
        out |= code << (4 * i);
    }
    return out;
#endif
}

/// Quantize one 16-value block.
///   enc_global : 6*448/amax of the tensor (or token)
///   returns the e4m3 scale byte, writes 8 packed bytes to `packed`.
__device__ __forceinline__ uint8_t quantize_block16(const float (&x)[16], float enc_global,
                                                    uint2& packed) {
    float amax = 0.f;
#pragma unroll
    for (int i = 0; i < 16; i++) amax = fmaxf(amax, fabsf(x[i]));
    const uint8_t sf = f32_to_e4m3(amax * (1.0f / FP4_MAX) * enc_global);
    const float sf_f = e4m3_to_f32(sf);
    // IEEE division (--use_fast_math makes `/` approximate): for some tensor amaxes
    // many block amaxes sit exactly halfway between two codes, where 1 ulp decides.
    const float enc = sf_f > 0.f ? __fdiv_rn(enc_global, sf_f) : 0.f;
    float lo[8], hi[8];
#pragma unroll
    for (int i = 0; i < 8; i++) {
        lo[i] = x[i] * enc;
        hi[i] = x[8 + i] * enc;
    }
    packed.x = f32x8_to_e2m1x8(lo);
    packed.y = f32x8_to_e2m1x8(hi);
    return sf;
}

/// enc_global from an amax, guarded against all-zero tensors.
__device__ __forceinline__ float enc_global_from_amax(float amax) {
    return amax > 0.f ? __fdiv_rn(FP4_MAX * E4M3_MAX, amax) : 1.0f;
}

#endif  // __CUDACC__

}  // namespace nvfp4
