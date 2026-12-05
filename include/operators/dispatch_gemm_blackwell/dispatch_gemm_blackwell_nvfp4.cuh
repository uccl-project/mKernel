#pragma once

/**
 * @file dispatch_gemm_blackwell_nvfp4.cuh
 * @brief NVFP4 variant of the intranode MoE Dispatch+GEMM (Blackwell, sm_100a/sm_103a).
 *
 * Wire format (per source rank, from nvfp4_quantize_per_token):
 *   pre_fp4 : ParallelBuffer uint8 [T, H/2]   packed e2m1, 2 values per byte
 *   pre_sf  : ParallelBuffer uint8 [T, H/16]  linear e4m3 scales, one per 16 values
 *   pre_dec : ParallelBuffer fp32  [T]        per-token decode scale (amax / (6*448))
 *
 * Tokens of different ranks meet in one expert GEMM, so the global scale is per
 * token rather than per tensor. A token moves 3584 + 448 + 4 bytes instead of
 * 14336 bytes of BF16 (H = 7168), i.e. about 3.6x less NVLink traffic.
 *
 * The dispatch SMs pull FP4 rows and linear scales with bulk TMA, store the FP4
 * rows into post_fp4 [N, H/2], scatter each token's 4-byte scale groups into the
 * swizzled MMA layout post_sf [ceil(N/128), H/64, 512] and copy the decode scale
 * into post_dec [N]. The GEMM SMs run a 1-CTA tcgen05 block-scaled MMA
 * (kind::mxf4nvf4, scale_vec::4X) against expert weights quantized per expert:
 *
 *   weights   : uint8 [E, I, H/2]               (W^T, row = output column)
 *   w_sf      : uint8 [E, I/128, H/64, 512]     swizzled
 *   w_dec     : fp32  [E]
 *   outputs[r, :] = post_dec[r] * w_dec[e] * sum_k (a*sa)(b*sb)   (bf16 [N, I])
 */

#include "common/types.cuh"
#include "common/nvfp4.cuh"
#include "dist/distributed_buffer.cuh"
#include "dist/dbuf_buffer_bridge.cuh"
#include "memory/tk_ops_thread_util_sync.cuh"
#include "memory/tk_ops_thread_util_tma.cuh"
#include "memory/tk_ops_thread_memory_vec_tma.cuh"
#include "memory/tk_ops_thread_memory_tile_tma.cuh"
#include "memory/tk_ops_thread_mma_tcgen05.cuh"
#include "memory/tk_ops_thread_memory_tile_shared_to_tensor.cuh"
#include "memory/tk_ops_group_group.cuh"
#include "dist/tma.cuh"
#include "comm/comm.cuh"

#include <ATen/ATen.h>
#include <c10/cuda/CUDAGuard.h>
#include <algorithm>

using namespace kittens;

#ifndef INTRA_NUM_DEVICES
#define INTRA_NUM_DEVICES 4
#endif

namespace moe_dispatch_gemm_blackwell_nvfp4 {

static constexpr int DYNAMIC_SHARED_MEMORY = 227 * 1024 - 1024;

struct fused_globals {
    static constexpr int NUM_DEVICES = INTRA_NUM_DEVICES;
    static constexpr int H = TK_MOE_H;
    static constexpr int I = TK_MOE_I;
    static constexpr int H_BYTES = H / 2;            // packed FP4 row
    static constexpr int SF_BYTES = H / nvfp4::BLOCK; // linear scale row
    static constexpr int K64 = H / 64;               // 4-byte scale groups per token
    static constexpr int ROW_BLOCK = 128;
    static constexpr int COL_BLOCK = 256;
    static constexpr int RED_BLOCK = 256;            // K values per pipeline stage
    static constexpr int RED_BLOCK_BYTES = RED_BLOCK / 2;
    static constexpr int MMA_PER_STAGE = RED_BLOCK / 64;
    static constexpr int B_SC_ATOMS = COL_BLOCK / 128;
    static constexpr int TOKENS_PER_BLOCK = 16;
    static constexpr int PIPELINE_STAGES = 4;
    static constexpr int SUPER_M = 4;
    static_assert(H % RED_BLOCK == 0, "H must be a multiple of 256");
    static_assert(I % COL_BLOCK == 0, "I must be a multiple of 256");
    static_assert(H_BYTES % 16 == 0 && SF_BYTES % 16 == 0, "bulk copies need 16 B rows");

    // TMEM: one fp32 accumulator (256 cols), then the scale rings.
    static constexpr int A_SC_TMEM_COL = COL_BLOCK;
    static constexpr int B_SC_TMEM_COL = A_SC_TMEM_COL + PIPELINE_STAGES * 4 * MMA_PER_STAGE;
    static constexpr int TMEM_COLS_USED = B_SC_TMEM_COL + PIPELINE_STAGES * 8 * MMA_PER_STAGE;
    static_assert(TMEM_COLS_USED <= 512, "TMEM overflow");

    struct alignas(16) dispatch_token {
        uint8_t fp4[H_BYTES];
        uint8_t sf[SF_BYTES];
    };

    using A_tile = st_fp4e2m1_2<ROW_BLOCK, RED_BLOCK_BYTES>;   // [128 tokens, 256 K]
    using B_tile = st_fp4e2m1_2<COL_BLOCK, RED_BLOCK_BYTES>;   // [256 I rows, 256 K]
    using SC_tile = st_hf<MMA_PER_STAGE, 256, false>;          // 4 atoms (one stage)
    using SC_atom = st_fp8e4m3<32, 16, false>;
    using C_tile = st_bf<ROW_BLOCK, 32>;

    struct pipeline_input {
        A_tile A;
        B_tile B;
        SC_tile A_sc;
        SC_tile B_sc[B_SC_ATOMS];
    };
    static_assert(sizeof(pipeline_input) * PIPELINE_STAGES + sizeof(C_tile) + 1024 <=
                      DYNAMIC_SHARED_MEMORY + 1024,
                  "GEMM pipeline does not fit in shared memory");
    static_assert(sizeof(dispatch_token) * TOKENS_PER_BLOCK + 1024 <= DYNAMIC_SHARED_MEMORY,
                  "dispatch staging does not fit in shared memory");

    using post_fp4_tensor = dist::local_tensor<fp4e2m1_2, 1, 1, -1, H_BYTES, A_tile>;
    using post_sf_tensor = dist::local_tensor<half, 1, -1, K64, 256, SC_tile>;
    using weights_tensor = dist::local_tensor<fp4e2m1_2, 1, -1, I, H_BYTES, B_tile>;
    using w_sf_tensor = dist::local_tensor<half, -1, I / 128, K64, 256, SC_tile>;
    using routes_tensor = dist::local_tensor<int, 1, 1, -1, 2>;
    using row_ready_tensor = dist::local_tensor<int, 1, 1, 1, -1>;
    using outputs_tensor = dist::local_tensor<bf16, 1, 1, -1, I, C_tile>;
    using padded_tensor = dist::local_tensor<int, 1, 1, 1, -1>;

    // Peer pointers (unicast VMM mappings of the ParallelBuffers).
    const uint8_t* pre_fp4[NUM_DEVICES];
    const uint8_t* pre_sf[NUM_DEVICES];
    const float* pre_dec[NUM_DEVICES];

    post_fp4_tensor post_fp4;
    post_sf_tensor post_sf;
    uint8_t* post_sf_raw;
    float* post_dec;
    routes_tensor pull_dispatch_indices;
    row_ready_tensor row_ready;
    weights_tensor weights;
    w_sf_tensor w_sf;
    const float* w_dec;
    outputs_tensor outputs;
    padded_tensor padded_tokens_per_expert;

    int num_output_tokens;
    int num_local_experts;
    int num_dispatch_sms;
    int num_gemm_sms;
};

void launch_fused(const fused_globals& G, cudaStream_t stream);

inline void dispatch_gemm_nvfp4(
    dist::ParallelBuffer &pre_fp4,
    dist::ParallelBuffer &pre_sf,
    dist::ParallelBuffer &pre_dec,
    at::Tensor &post_fp4,
    at::Tensor &post_sf,
    at::Tensor &post_dec,
    at::Tensor &pull_dispatch_indices,
    at::Tensor &row_ready,
    at::Tensor &weights,
    at::Tensor &w_sf,
    at::Tensor &w_dec,
    at::Tensor &outputs,
    at::Tensor &padded_tokens_per_expert,
    int num_dispatch_sms,
    int num_gemm_sms
) {
    using fg = fused_globals;
    const int dev_idx = pre_fp4.local_rank_;
    c10::cuda::CUDAGuard device_guard(dev_idx);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(dev_idx).stream();

    TORCH_CHECK(pre_fp4.local_world_size_ == fg::NUM_DEVICES &&
                    pre_sf.local_world_size_ == fg::NUM_DEVICES &&
                    pre_dec.local_world_size_ == fg::NUM_DEVICES,
                "pre_* world size must match INTRA_NUM_DEVICES");
    const int64_t T = pre_fp4.data_.size(0);
    TORCH_CHECK(pre_fp4.data_.scalar_type() == at::kByte && pre_fp4.data_.dim() == 2 &&
                    pre_fp4.data_.size(1) == fg::H_BYTES,
                "pre_fp4 must be uint8 [T, H/2]");
    TORCH_CHECK(pre_sf.data_.scalar_type() == at::kByte &&
                    pre_sf.data_.sizes() == at::IntArrayRef({T, fg::SF_BYTES}),
                "pre_sf must be uint8 [T, H/16] (linear scales)");
    TORCH_CHECK(pre_dec.data_.scalar_type() == at::kFloat && pre_dec.data_.numel() == T,
                "pre_dec must be fp32 [T]");

    const int64_t N = post_fp4.size(0);
    const int num_row_blocks = int((N + fg::ROW_BLOCK - 1) / fg::ROW_BLOCK);
    TORCH_CHECK(post_fp4.scalar_type() == at::kByte && post_fp4.dim() == 2 &&
                    post_fp4.size(1) == fg::H_BYTES && post_fp4.is_contiguous(),
                "post_fp4 must be contiguous uint8 [N, H/2]");
    TORCH_CHECK(post_sf.scalar_type() == at::kByte && post_sf.is_contiguous() &&
                    size_t(post_sf.numel()) ==
                        nvfp4::sf_swizzled_bytes(1, int(N), fg::H),
                "post_sf must be contiguous uint8 [ceil(N/128), H/64, 512]");
    TORCH_CHECK(post_dec.scalar_type() == at::kFloat && post_dec.numel() == N &&
                    post_dec.is_contiguous(),
                "post_dec must be contiguous fp32 [N]");
    TORCH_CHECK(pull_dispatch_indices.sizes() == at::IntArrayRef({N, 2}) &&
                    pull_dispatch_indices.scalar_type() == at::kInt &&
                    pull_dispatch_indices.is_contiguous(),
                "pull_dispatch_indices must be contiguous int32 [N, 2]");
    TORCH_CHECK(row_ready.sizes() == at::IntArrayRef({num_row_blocks}) &&
                    row_ready.scalar_type() == at::kInt && row_ready.is_contiguous(),
                "row_ready must be contiguous int32 [ceil(N / 128)]");
    const int E = int(weights.size(0));
    TORCH_CHECK(weights.dim() == 3 && weights.size(1) == fg::I &&
                    weights.size(2) == fg::H_BYTES &&
                    weights.scalar_type() == at::kByte && weights.is_contiguous(),
                "weights must be contiguous uint8 [E, I, H/2] (NVFP4 of W^T per expert)");
    TORCH_CHECK(w_sf.scalar_type() == at::kByte && w_sf.is_contiguous() &&
                    size_t(w_sf.numel()) == nvfp4::sf_swizzled_bytes(E, fg::I, fg::H),
                "w_sf must be contiguous uint8 [E, I/128, H/64, 512]");
    TORCH_CHECK(w_dec.scalar_type() == at::kFloat && w_dec.numel() == E && w_dec.is_contiguous(),
                "w_dec must be fp32 [E]");
    TORCH_CHECK(outputs.sizes() == at::IntArrayRef({N, fg::I}) &&
                    outputs.scalar_type() == at::kBFloat16 && outputs.is_contiguous(),
                "outputs must be contiguous bf16 [N, I]");
    TORCH_CHECK(padded_tokens_per_expert.dim() == 1 &&
                    padded_tokens_per_expert.size(0) == E &&
                    padded_tokens_per_expert.scalar_type() == at::kInt &&
                    padded_tokens_per_expert.is_contiguous(),
                "padded_tokens_per_expert must be contiguous int32 [E]");
    TORCH_CHECK(num_dispatch_sms > 0 && num_gemm_sms > 0,
                "dispatch and GEMM SM counts must be positive");
    TORCH_CHECK(num_dispatch_sms + num_gemm_sms <= kittens::num_sms(dev_idx),
                "dispatch + GEMM SM counts exceed the device SM count");

    fg G{
        .post_fp4 = ::dist::local_tensor_from_tensor<fg::post_fp4_tensor>(
            post_fp4, 1, 1, int(N), fg::H_BYTES),
        .post_sf = ::dist::local_tensor_from_tensor<fg::post_sf_tensor>(
            post_sf, 1, num_row_blocks, fg::K64, 256),
        .post_sf_raw = post_sf.data_ptr<uint8_t>(),
        .post_dec = post_dec.data_ptr<float>(),
        .pull_dispatch_indices =
            ::dist::local_tensor_from_tensor<fg::routes_tensor>(pull_dispatch_indices),
        .row_ready = ::dist::local_tensor_from_tensor<fg::row_ready_tensor>(row_ready),
        .weights = ::dist::local_tensor_from_tensor<fg::weights_tensor>(
            weights, 1, E, fg::I, fg::H_BYTES),
        .w_sf = ::dist::local_tensor_from_tensor<fg::w_sf_tensor>(
            w_sf, E, fg::I / 128, fg::K64, 256),
        .w_dec = w_dec.data_ptr<float>(),
        .outputs = ::dist::local_tensor_from_tensor<fg::outputs_tensor>(outputs),
        .padded_tokens_per_expert =
            ::dist::local_tensor_from_tensor<fg::padded_tensor>(padded_tokens_per_expert),
        .num_output_tokens = int(N),
        .num_local_experts = E,
        .num_dispatch_sms = num_dispatch_sms,
        .num_gemm_sms = num_gemm_sms,
    };
    for (int d = 0; d < fg::NUM_DEVICES; ++d) {
        G.pre_fp4[d] = static_cast<const uint8_t*>(pre_fp4.raw_ptrs_[d]);
        G.pre_sf[d] = static_cast<const uint8_t*>(pre_sf.raw_ptrs_[d]);
        G.pre_dec[d] = static_cast<const float*>(pre_dec.raw_ptrs_[d]);
    }
    launch_fused(G, stream);
}

}  // namespace moe_dispatch_gemm_blackwell_nvfp4
