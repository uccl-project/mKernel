#pragma once

// NVFP4 variant of the warp-specialized Blackwell AG+GEMM (ag_gemm_warp_specialized).
//
// C[TP, local_m, N] = AllGather(A) @ B^T with A and B in NVFP4: e2m1 values packed two
// per byte, one e4m3 scale per 16 K-values (stored in the tcgen05 swizzled scale-factor
// layout, see common/nvfp4.cuh), and one fp32 per-tensor decode scale.
//
// What is gathered: each rank's FP4 shard (A) and its scale shard (A_sc). The scale
// shard carries one extra 128-row block at its end whose first 4 bytes hold that rank's
// fp32 decode scale, so a single copy per peer moves the scales and the decode scale
// together, ahead of that peer's ready flag. The epilogue multiplies by
// dec(A of the source rank) * dec(B).
//
// Shapes / dtypes (all uint8 unless noted):
//   A      DistBuffer [TP, local_m, K/2]                          multicast=True
//   A_sc   DistBuffer [TP, ceil(local_m/128) + 1, K/64, 512]      multicast=True
//   B      [N, K/2]   (B stored N-major, the MMA reads it as B^T)
//   B_sc   [1, N/128, K/64, 512]   from nvfp4_quantize(B_bf16)
//   B_dec  fp32 [1]
//   C      bf16 [TP, local_m, N]
// Constraints: K % 256 == 0, N % 256 == 0.
//
// Only the 2-CTA, one-consumer-warp, 128x256 tile configuration is implemented: the
// block scales live in TMEM next to a single 256-column accumulator.

#include "operators/ag_gemm/ag_gemm_warp_specialized.cuh"
#include "common/nvfp4.cuh"
#include "common/tk_types_tensor.cuh"

namespace ag_gemm_nvfp4 {

using ag_gemm_warp_specialized::A_ready_distributed_tensor;
using ag_gemm_warp_specialized::AgStrategy;
using ag_gemm_warp_specialized::EPOCH_SLOT;
using ag_gemm_warp_specialized::READY_WORDS;
using ag_gemm_warp_specialized::epoch_reached;
using ag_gemm_warp_specialized::make_ready_tensor;

void prepare_ready(const A_ready_distributed_tensor& ready, int dev_idx, cudaStream_t stream);

// Row blocks in one rank's scale shard: the scale atoms plus one block for the decode scale.
__host__ __device__ inline int sc_row_blocks(int local_m) {
    return nvfp4::ceil_div(local_m, nvfp4::SF_ATOM_ROWS) + 1;
}
__host__ __device__ inline size_t sc_shard_bytes(int local_m, int K) {
    return static_cast<size_t>(sc_row_blocks(local_m)) * (K / nvfp4::SF_ATOM_K) *
           nvfp4::SF_ATOM_BYTES;
}
// Byte offset of the fp32 decode scale inside one rank's scale shard.
__host__ __device__ inline size_t sc_dec_offset(int local_m, int K) {
    return static_cast<size_t>(sc_row_blocks(local_m) - 1) * (K / nvfp4::SF_ATOM_K) *
           nvfp4::SF_ATOM_BYTES;
}

template <typename>
inline constexpr bool always_false_v = false;

struct fused_globals {
    static constexpr int NUM_DEVICES = INTRA_NUM_DEVICES;
    static constexpr int NUM_BLOCKS = 148;
    static constexpr int CONSUMER_WARPS = 1;
    static constexpr int PRODUCER_WARPS = 1;
    static constexpr int EPILOGUE_WARPGROUPS = 1;
    static constexpr int EPILOGUE_WARPS = EPILOGUE_WARPGROUPS * kittens::WARPGROUP_WARPS;
    static constexpr int NUM_CTA = 2;
    static constexpr int NUM_CLUSTERS = NUM_CTA;
    static constexpr int NUM_THREADS = (CONSUMER_WARPS + PRODUCER_WARPS + EPILOGUE_WARPS) * 32;

    static constexpr int ROW_BLOCK = 128;  // per CTA
    static constexpr int COL_BLOCK = 256;  // per cluster
    // One pipeline stage covers 256 K values = 128 packed bytes = one 128B swizzle row,
    // i.e. RED_BLOCK/64 K=64 block-scaled MMAs and RED_BLOCK/64 scale atoms per 128 rows.
    static constexpr int RED_BLOCK = 256;
    static constexpr int RED_BLOCK_BYTES = RED_BLOCK / 2;
    static constexpr int MMA_PER_STAGE = RED_BLOCK / 64;
    static constexpr int B_SC_ATOMS = COL_BLOCK / 128;

    static constexpr int PRODUCER_CONSUMER_PIPELINE_STAGES = 5;
    static constexpr int TMEM_PIPELINE_STAGES = 1;
    static constexpr int NUM_TMEM_SLOTS = TMEM_PIPELINE_STAGES * CONSUMER_WARPS;
    // TMEM column layout: [0, 256) accumulator, then per smem stage MMA_PER_STAGE*4 columns
    // of A scales and MMA_PER_STAGE*8 columns of B scales (fp8 scale tiles pack 4 per column).
    static constexpr int A_SC_TMEM_COL = COL_BLOCK;
    static constexpr int B_SC_TMEM_COL =
        A_SC_TMEM_COL + 4 * MMA_PER_STAGE * PRODUCER_CONSUMER_PIPELINE_STAGES;
    static_assert(B_SC_TMEM_COL + 8 * MMA_PER_STAGE * PRODUCER_CONSUMER_PIPELINE_STAGES <=
                      kittens::MAX_TENSOR_COLS,
                  "accumulator + scale ring must fit in 512 TMEM columns");
    static constexpr int EPILOGUE_PIPELINE_STAGES = 2;
    static constexpr int C_TILE_DIVISOR = 4;

    using A_tile = kittens::st_fp4e2m1_2<ROW_BLOCK, RED_BLOCK_BYTES>;                // [M, K/2]
    using B_tile = kittens::st_fp4e2m1_2<COL_BLOCK / NUM_CLUSTERS, RED_BLOCK_BYTES>;  // [N, K/2]
    // MMA_PER_STAGE 512-byte scale atoms (128 rows x 64 K each), loaded as 16-bit words.
    using SC_tile = kittens::st_hf<MMA_PER_STAGE, 256, false>;
    using SC_atom = kittens::st_fp8e4m3<32, 16, false>;  // tcgen05.cp 32x128b.warpx4 source

    using C_tt_tile = kittens::tt<float, ROW_BLOCK, COL_BLOCK>;
    using C_tile = kittens::st_bf<ROW_BLOCK, COL_BLOCK / C_TILE_DIVISOR>;

    static constexpr int MAX_DYNAMIC_SHARED_MEMORY = 227 * 1024;
    static constexpr int DYNAMIC_SHARED_MEMORY =
        (sizeof(A_tile) * CONSUMER_WARPS + sizeof(B_tile) + sizeof(SC_tile) * (1 + B_SC_ATOMS)) *
            PRODUCER_CONSUMER_PIPELINE_STAGES +
        sizeof(C_tile) * EPILOGUE_PIPELINE_STAGES + 1024;
    static_assert(DYNAMIC_SHARED_MEMORY <= MAX_DYNAMIC_SHARED_MEMORY, "SMEM too large");

    using A_local_tensor = dist::local_tensor<kittens::fp4e2m1_2, 1, NUM_DEVICES, -1, -1, A_tile>;
    using A_distributed_tensor = dist::distributed_tensor<A_local_tensor, NUM_DEVICES, true>;
    using A_sc_local_tensor = dist::local_tensor<kittens::half, NUM_DEVICES, -1, -1, 256, SC_tile>;
    using A_sc_distributed_tensor = dist::distributed_tensor<A_sc_local_tensor, NUM_DEVICES, true>;
    using B_local_tensor = dist::local_tensor<kittens::fp4e2m1_2, 1, 1, -1, -1, B_tile>;
    using B_sc_local_tensor = dist::local_tensor<kittens::half, 1, -1, -1, 256, SC_tile>;
    using C_local_tensor =
        typename ag_gemm_warp_specialized::fused_globals<128, 256, 2, 1>::C_local_tensor;

    A_distributed_tensor A;
    A_sc_distributed_tensor A_sc;
    B_local_tensor B;
    B_sc_local_tensor B_sc;
    const float* B_dec;
    C_local_tensor C;

    A_ready_distributed_tensor A_copy_ready;

    int dev_idx;
    int M;  // TP * local_m
    int N;
    int K;  // logical K (FP4 values)
    int local_m;
    uint32_t sc_dec_offset;  // bytes, see sc_dec_offset()

    cudaStream_t stream = nullptr;

    struct pipeline_inputs {
        A_tile A[CONSUMER_WARPS];
        B_tile B;
        SC_tile A_sc;
        SC_tile B_sc[B_SC_ATOMS];
    };

    // bit 0: TMA producer, bit 1: TMA consumer, bit 2: TMEM producer, bit 3: TMEM consumer
    static constexpr int PHASE_BITS_INIT = 0b1 | (0b1 << 2);
};

template <AgStrategy STRATEGY, int SUPERGROUP_WIDTH>
void launch_ag_gemm_nvfp4(const fused_globals& G);

#ifndef MKERNEL_COMPILE_WITHOUT_TORCH
// C's TMA map (3D, real N stride), as in the BF16 kernel.
inline typename fused_globals::C_local_tensor make_C_tensor(at::Tensor& C, int local_m, int N) {
    using fg = fused_globals;
    typename fg::C_local_tensor C_tensor;
    C_tensor.data = reinterpret_cast<comm::bf16*>(C.data_ptr());
    uint64_t global_dim[3] = {static_cast<uint64_t>(N), static_cast<uint64_t>(local_m),
                              static_cast<uint64_t>(fg::NUM_DEVICES)};
    uint64_t global_stride[2] = {static_cast<uint64_t>(N) * sizeof(comm::bf16),
                                 static_cast<uint64_t>(local_m) * N * sizeof(comm::bf16)};
    uint32_t box_dim[3] = {fg::C_tile::cols, fg::C_tile::rows, 1};
    uint32_t element_stride[3] = {1, 1, 1};
    constexpr CUtensorMapSwizzle c_swizzle = fg::C_tile::swizzle_bytes == 128
        ? CU_TENSOR_MAP_SWIZZLE_128B
        : fg::C_tile::swizzle_bytes == 64 ? CU_TENSOR_MAP_SWIZZLE_64B
                                          : CU_TENSOR_MAP_SWIZZLE_32B;
    MKERNEL_CUCHECK(cuTensorMapEncodeTiled(&C_tensor.map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3,
                                           C_tensor.data, global_dim, global_stride, box_dim,
                                           element_stride, CU_TENSOR_MAP_INTERLEAVE_NONE,
                                           c_swizzle, CU_TENSOR_MAP_L2_PROMOTION_NONE,
                                           CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
    return C_tensor;
}

inline fused_globals make_globals(dist::ParallelBuffer& A,
                                  dist::ParallelBuffer& A_sc,
                                  dist::ParallelBuffer& A_copy_ready,
                                  const at::Tensor& B,
                                  const at::Tensor& B_sc,
                                  const at::Tensor& B_dec,
                                  at::Tensor& C,
                                  int dev_idx,
                                  cudaStream_t stream) {
    using fg = fused_globals;
    TORCH_CHECK(A.data_.scalar_type() == at::kByte && A.data_.dim() == 3 &&
                    A.data_.size(0) == fg::NUM_DEVICES && A.data_.is_contiguous(),
                "A must be a uint8 DistBuffer [world_size, local_m, K/2]");
    const int local_m = static_cast<int>(A.data_.size(1));
    const int K = static_cast<int>(A.data_.size(2)) * 2;
    const int N = static_cast<int>(B.size(0));
    TORCH_CHECK(A.multicast_ && A_sc.multicast_, "A and A_sc must be multicast DistBuffers");
    TORCH_CHECK(K % fg::RED_BLOCK == 0, "K must be a multiple of ", fg::RED_BLOCK);
    TORCH_CHECK(N % fg::COL_BLOCK == 0, "N must be a multiple of ", fg::COL_BLOCK);
    TORCH_CHECK(B.scalar_type() == at::kByte && B.dim() == 2 && B.size(1) * 2 == K &&
                    B.is_contiguous(),
                "B must be uint8 [N, K/2]");
    TORCH_CHECK(A_sc.data_.scalar_type() == at::kByte && A_sc.data_.is_contiguous() &&
                    size_t(A_sc.data_.numel()) == fg::NUM_DEVICES * sc_shard_bytes(local_m, K),
                "A_sc must be a uint8 DistBuffer [world_size, ceil(local_m/128)+1, K/64, 512]");
    TORCH_CHECK(B_sc.scalar_type() == at::kByte && B_sc.is_contiguous() &&
                    size_t(B_sc.numel()) == nvfp4::sf_swizzled_bytes(1, N, K),
                "B_sc must be nvfp4_quantize(B_bf16) scales");
    TORCH_CHECK(B_dec.scalar_type() == at::kFloat && B_dec.numel() == 1, "B_dec must be fp32 [1]");
    TORCH_CHECK(C.scalar_type() == at::kBFloat16 && C.is_contiguous() &&
                    C.numel() == int64_t(fg::NUM_DEVICES) * local_m * N,
                "C must be bf16 [world_size, local_m, N]");

    return {
        .A = dist::distributed_tensor_from_buffer<typename fg::A_distributed_tensor>(
            A, 1, fg::NUM_DEVICES, local_m, K / 2),
        .A_sc = dist::distributed_tensor_from_buffer<typename fg::A_sc_distributed_tensor>(
            A_sc, fg::NUM_DEVICES, sc_row_blocks(local_m), K / 64, 256),
        .B = dist::local_tensor_from_tensor<typename fg::B_local_tensor>(B, 1, 1, N, K / 2),
        .B_sc = dist::local_tensor_from_tensor<typename fg::B_sc_local_tensor>(
            B_sc, 1, N / 128, K / 64, 256),
        .B_dec = B_dec.template data_ptr<float>(),
        .C = make_C_tensor(C, local_m, N),
        .A_copy_ready = make_ready_tensor(A_copy_ready),
        .dev_idx = dev_idx,
        .M = local_m * fg::NUM_DEVICES,
        .N = N,
        .K = K,
        .local_m = local_m,
        .sc_dec_offset = static_cast<uint32_t>(sc_dec_offset(local_m, K)),
        .stream = stream,
    };
}

inline void prepare(dist::ParallelBuffer& A_copy_ready, int dev_idx, cudaStream_t stream) {
    prepare_ready(make_ready_tensor(A_copy_ready), dev_idx, stream);
}

// Same tile-size heuristic as the BF16 kernel: pull for the large-N projections and
// large M, multicast push otherwise. TODO(B300): retune once it runs.
inline void launch(dist::ParallelBuffer& A,
                   dist::ParallelBuffer& A_sc,
                   dist::ParallelBuffer& A_copy_ready,
                   const at::Tensor& B,
                   const at::Tensor& B_sc,
                   const at::Tensor& B_dec,
                   at::Tensor& C,
                   int dev_idx,
                   cudaStream_t stream) {
    const auto G = make_globals(A, A_sc, A_copy_ready, B, B_sc, B_dec, C, dev_idx, stream);
    if (G.N >= ag_gemm_warp_specialized::MIN_LARGE_GEMM_N || G.M > 4096) {
        launch_ag_gemm_nvfp4<AgStrategy::PULL, 10>(G);
    } else {
        launch_ag_gemm_nvfp4<AgStrategy::MULTICAST_PUSH, 10>(G);
    }
}
#endif

}  // namespace ag_gemm_nvfp4
