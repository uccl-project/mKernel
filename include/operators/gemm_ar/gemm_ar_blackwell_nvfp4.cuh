#pragma once

// NVFP4 variant of the SM-specialized Blackwell GEMM+AR (gemm_ar_blackwell).
//
// C_final = AllReduce_r( dec(A_r) * dec(B_r) * (A_r_fp4 * A_r_sc) @ (B_r_fp4 * B_r_sc)^T )
//
// Only the GEMM mainloop is NVFP4. Each rank applies its own decode scales in the
// epilogue before writing its BF16 partial to C, so the multimem all-reduce on the comm
// SMs is unchanged (BF16 in, BF16 out).
//
// Differences from the BF16 kernel:
//   * B is stored [N, K/2] (block-scaled tcgen05 MMA is ABt-only), not [K, N].
//   * One consumer warp per CTA (128 rows), not two: the block scales live in TMEM next
//     to a single 256-column accumulator. A cluster tile is therefore 256 x 256 and two
//     devices (not four) share one cluster tile's all-reduce; the remaining factor of 4
//     comes from the column index (SUPERGROUP_WIDTH must be a multiple of 4).
//
// Inputs (uint8 unless noted):
//   A [M, K/2], A_sc [1, M/128, K/64, 512], A_dec fp32 [1]  = nvfp4_quantize(A_bf16 [M, K])
//   B [N, K/2], B_sc [1, N/128, K/64, 512], B_dec fp32 [1]  = nvfp4_quantize(B_bf16 [N, K])
//   C, C_final: bf16 [M, N] multicast DistBuffers, barrier: as gemm_ar_blackwell.
// Constraints: M in {2048, 4096, 8192, 16384, 32768}, N % 2048 == 0, K % 256 == 0.

#include <ATen/ATen.h>
#include <c10/cuda/CUDAGuard.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>

#include "comm/comm.cuh"
#include "common/cuda_checks.cuh"
#include "common/nvfp4.cuh"
#include "common/tk_common_util.cuh"
#include "common/tk_types_shared_st.cuh"
#include "common/tk_types_tensor.cuh"
#include "common/types.cuh"
#include "dist/dbuf_buffer_bridge.cuh"
#include "dist/distributed_buffer.cuh"
#include "dist/local_tensor.cuh"
#include "dist/tma.cuh"
#include "memory/tk_ops_group_group.cuh"
#include "memory/tk_ops_thread_mma_tcgen05.cuh"

namespace gemm_ar_blackwell_nvfp4 {
struct fused_globals;

template <int SUPERGROUP_WIDTH, int AR_UNROLL, int GEMM_TO_AR_SIGNAL_STRATEGY, int _NUM_COMP_SM>
void launch_fused_gemm_ar_blackwell_nvfp4(const fused_globals& G);

template <int _NUM_COMP_SM>
struct config_t {
    static constexpr int NUM_BLOCKS = 148;
    static constexpr int NUM_COMP_SM = _NUM_COMP_SM;
    static constexpr int NUM_COMM_SM = NUM_BLOCKS - NUM_COMP_SM;
    static constexpr int CONSUMER_WARPS = 1;
    static constexpr int PRODUCER_WARPS = 1;
    static constexpr int EPILOGUE_WARPS = 4 * CONSUMER_WARPS;
    // setmaxnreg is .sync.aligned over a whole warpgroup, so pad the producer/consumer
    // tail to a complete warpgroup.
    static constexpr int TAIL_WARPS = CONSUMER_WARPS + PRODUCER_WARPS;
    static constexpr int PAD_WARPS =
        (kittens::WARPGROUP_WARPS - TAIL_WARPS % kittens::WARPGROUP_WARPS) %
        kittens::WARPGROUP_WARPS;
    static constexpr int NUM_WARPS = EPILOGUE_WARPS + TAIL_WARPS + PAD_WARPS;
    static constexpr int NUM_THREADS = NUM_WARPS * kittens::WARP_THREADS;
    static constexpr int NUM_CLUSTERS = 2;
    static_assert(NUM_BLOCKS % NUM_CLUSTERS == 0, "The grid must be a whole number of clusters");
    static_assert(NUM_COMP_SM % NUM_CLUSTERS == 0,
                  "The comp/comm split must fall on a cluster boundary");

    static constexpr int PRODUCER_WARP_ID = EPILOGUE_WARPS;
    static constexpr int FIRST_CONSUMER_WARP_ID = PRODUCER_WARP_ID + PRODUCER_WARPS;
    static constexpr int EPILOGUE_WARPGROUPS = EPILOGUE_WARPS / kittens::WARPGROUP_WARPS;
    static constexpr int NUM_WARPGROUPS = NUM_WARPS / kittens::WARPGROUP_WARPS;
    static constexpr int REGISTER_CEILING = (65536 / (NUM_WARPS * kittens::WARP_THREADS) / 8) * 8;
    static constexpr int EPILOGUE_REGISTERS = 232;
    static constexpr int MAINLOOP_REGISTERS = 64;
    static_assert(EPILOGUE_REGISTERS * EPILOGUE_WARPGROUPS +
                          MAINLOOP_REGISTERS * (NUM_WARPGROUPS - EPILOGUE_WARPGROUPS) <=
                      REGISTER_CEILING * NUM_WARPGROUPS,
                  "Register split over-subscribes the launch register pool");

    static constexpr int NUM_DEVICES = INTRA_NUM_DEVICES;
    // Row sub-tiles (128 rows each) per cluster tile; the devices sharing one cluster
    // tile's all-reduce. The rest of the devices are spread over column residues.
    static constexpr int NUM_DEVICES_PER_TILE = NUM_CLUSTERS * CONSUMER_WARPS;
    static constexpr int COL_CLASSES = NUM_DEVICES / NUM_DEVICES_PER_TILE;
    static_assert(NUM_DEVICES % NUM_DEVICES_PER_TILE == 0, "devices must tile the cluster rows");

    // phase bits: 0 mma_finish, 1 tma_load, 2 epilogue_finished, 3 epilogue_ready
    static constexpr int PHASE_BIT_MMA_FINISH = 0;
    static constexpr int PHASE_BIT_TMA_LOAD = 1;
    static constexpr int PHASE_BIT_EPILOGUE_FINISHED = 2;
    static constexpr int PHASE_BIT_EPILOGUE_READY = 3;
    static constexpr uint32_t PHASE_BITS_INIT =
        (1u << PHASE_BIT_MMA_FINISH) | (1u << PHASE_BIT_EPILOGUE_FINISHED);
};

constexpr int _DEFAULT_NUM_COMP_SM = 128;
using config = config_t<_DEFAULT_NUM_COMP_SM>;

enum GemmToArSignalStrategy {
    PUSH = 0,
    PULL = 1,
};

struct fused_globals {
    static constexpr int PIPELINE_STAGES = 5;
    static constexpr int EPILOGUE_STAGES = 8;
    static constexpr int NUM_C_TILES = 2;
    static constexpr int ROW_BLOCK = 128;  // per CTA (one consumer)
    static constexpr int COL_BLOCK = 256;  // per cluster
    static constexpr int RED_BLOCK = 256;  // K values per stage
    static constexpr int RED_BLOCK_BYTES = RED_BLOCK / 2;
    static constexpr int MMA_PER_STAGE = RED_BLOCK / 64;
    static constexpr int B_SC_ATOMS = COL_BLOCK / 128;

    static constexpr int A_SC_TMEM_COL = COL_BLOCK;
    static constexpr int B_SC_TMEM_COL = A_SC_TMEM_COL + 4 * MMA_PER_STAGE * PIPELINE_STAGES;
    static_assert(B_SC_TMEM_COL + 8 * MMA_PER_STAGE * PIPELINE_STAGES <= kittens::MAX_TENSOR_COLS,
                  "accumulator + scale ring must fit in 512 TMEM columns");

    using A_tile = kittens::st_fp4e2m1_2<ROW_BLOCK, RED_BLOCK_BYTES>;
    using B_tile = kittens::st_fp4e2m1_2<COL_BLOCK / config::NUM_CLUSTERS, RED_BLOCK_BYTES>;
    using SC_tile = kittens::st_hf<MMA_PER_STAGE, 256, false>;
    using SC_atom = kittens::st_fp8e4m3<32, 16, false>;

    using C_tt_tile = kittens::tt<float, ROW_BLOCK, COL_BLOCK>;
    using C_tile = kittens::st_bf<ROW_BLOCK, COL_BLOCK / EPILOGUE_STAGES>;

    static constexpr int DYNAMIC_SHARED_MEMORY =
        (sizeof(A_tile) + sizeof(B_tile) + sizeof(SC_tile) * (1 + B_SC_ATOMS)) * PIPELINE_STAGES +
        sizeof(C_tile) * NUM_C_TILES + 1024;
    static_assert(DYNAMIC_SHARED_MEMORY <= 227 * 1024, "SMEM allocation too large");

    using A_local_tensor = dist::local_tensor<kittens::fp4e2m1_2, 1, 1, -1, -1, A_tile>;
    using B_local_tensor = dist::local_tensor<kittens::fp4e2m1_2, 1, 1, -1, -1, B_tile>;
    using SC_local_tensor = dist::local_tensor<kittens::half, 1, -1, -1, 256, SC_tile>;
    using C_local_tensor = dist::local_tensor<comm::bf16, 1, 1, -1, -1, C_tile>;
    using C_distributed_tensor =
        dist::distributed_tensor<C_local_tensor, config::NUM_DEVICES, true>;
    using C_final_tensor = dist::distributed_tensor<C_local_tensor, config::NUM_DEVICES, true>;
    using barrier_distributed_tensor = dist::barrier_distributed_tensor<config::NUM_DEVICES>;

    A_local_tensor A;
    B_local_tensor B;
    SC_local_tensor A_sc;
    SC_local_tensor B_sc;
    const float* A_dec;
    const float* B_dec;

    C_final_tensor C_final;
    C_distributed_tensor C_dist;
    barrier_distributed_tensor comp_comm_barrier;

    int dev_idx;
    int M;
    int N;
    int K;  // logical K (FP4 values)
    int epoch;

    struct pipeline_inputs {
        A_tile A;
        B_tile B;
        SC_tile A_sc;
        SC_tile B_sc[B_SC_ATOMS];
    };
};

__host__ inline fused_globals make_globals(const at::Tensor& A,
                                           const at::Tensor& A_sc,
                                           const at::Tensor& A_dec,
                                           const at::Tensor& B,
                                           const at::Tensor& B_sc,
                                           const at::Tensor& B_dec,
                                           dist::ParallelBuffer& C,
                                           dist::ParallelBuffer& barrier,
                                           dist::ParallelBuffer& C_final,
                                           int dev_idx,
                                           int epoch) {
    const int M = int(A.size(0));
    const int K = int(A.size(1)) * 2;
    const int N = int(B.size(0));
    TORCH_CHECK(A.scalar_type() == at::kByte && A.dim() == 2 && A.is_contiguous(),
                "A must be uint8 [M, K/2]");
    TORCH_CHECK(B.scalar_type() == at::kByte && B.dim() == 2 && B.size(1) * 2 == K &&
                    B.is_contiguous(),
                "B must be uint8 [N, K/2]");
    TORCH_CHECK(K % fused_globals::RED_BLOCK == 0, "K must be a multiple of ",
                fused_globals::RED_BLOCK);
    TORCH_CHECK(N % fused_globals::COL_BLOCK == 0, "N must be a multiple of ",
                fused_globals::COL_BLOCK);
    TORCH_CHECK(A_sc.scalar_type() == at::kByte && A_sc.is_contiguous() &&
                    size_t(A_sc.numel()) == nvfp4::sf_swizzled_bytes(1, M, K),
                "A_sc must be nvfp4_quantize(A_bf16) scales");
    TORCH_CHECK(B_sc.scalar_type() == at::kByte && B_sc.is_contiguous() &&
                    size_t(B_sc.numel()) == nvfp4::sf_swizzled_bytes(1, N, K),
                "B_sc must be nvfp4_quantize(B_bf16) scales");
    TORCH_CHECK(A_dec.scalar_type() == at::kFloat && A_dec.numel() == 1 &&
                    B_dec.scalar_type() == at::kFloat && B_dec.numel() == 1,
                "A_dec / B_dec must be fp32 [1]");
    TORCH_CHECK(C.data_.numel() == int64_t(M) * N && C_final.data_.numel() == int64_t(M) * N,
                "C / C_final must be bf16 [M, N]");
    return {
        .A = ::dist::local_tensor_from_tensor<fused_globals::A_local_tensor>(A, 1, 1, M, K / 2),
        .B = ::dist::local_tensor_from_tensor<fused_globals::B_local_tensor>(B, 1, 1, N, K / 2),
        .A_sc = ::dist::local_tensor_from_tensor<fused_globals::SC_local_tensor>(
            A_sc, 1, M / 128, K / 64, 256),
        .B_sc = ::dist::local_tensor_from_tensor<fused_globals::SC_local_tensor>(
            B_sc, 1, N / 128, K / 64, 256),
        .A_dec = A_dec.template data_ptr<float>(),
        .B_dec = B_dec.template data_ptr<float>(),
        .C_final =
            ::dist::distributed_tensor_from_buffer<fused_globals::C_distributed_tensor>(C_final),
        .C_dist = ::dist::distributed_tensor_from_buffer<fused_globals::C_distributed_tensor>(C),
        .comp_comm_barrier =
            ::dist::distributed_tensor_from_buffer<fused_globals::barrier_distributed_tensor>(
                barrier),
        .dev_idx = dev_idx,
        .M = M,
        .N = N,
        .K = K,
        .epoch = epoch};
}

inline void entrypoint(const at::Tensor& A,
                       const at::Tensor& A_sc,
                       const at::Tensor& A_dec,
                       const at::Tensor& B,
                       const at::Tensor& B_sc,
                       const at::Tensor& B_dec,
                       dist::ParallelBuffer& C,
                       dist::ParallelBuffer& barrier,
                       dist::ParallelBuffer& C_final,
                       const int epoch) {
    const int dev_idx = C.local_rank_;
    c10::cuda::CUDAGuard device_guard(dev_idx);
    fused_globals G = make_globals(A, A_sc, A_dec, B, B_sc, B_dec, C, barrier, C_final, dev_idx,
                                   epoch);
    // Same shape table as the BF16 kernel. TODO(B300): retune comp/comm split and unroll;
    // the comm SMs now run 256 threads instead of 384.
    switch (G.M) {
        case 2048:
        case 4096:
            launch_fused_gemm_ar_blackwell_nvfp4<4, 16, GemmToArSignalStrategy::PULL, 108>(G);
            break;
        case 8192:
        case 16384:
            launch_fused_gemm_ar_blackwell_nvfp4<8, 16, GemmToArSignalStrategy::PULL, 100>(G);
            break;
        case 32768:
            launch_fused_gemm_ar_blackwell_nvfp4<8, 32, GemmToArSignalStrategy::PUSH, 140>(G);
            break;
        default:
            TORCH_CHECK(false, "gemm_ar_blackwell_nvfp4: unsupported M=", G.M);
    }
}
}  // namespace gemm_ar_blackwell_nvfp4
