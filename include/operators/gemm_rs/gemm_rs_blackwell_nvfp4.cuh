#pragma once
// NVFP4 variant of gemm_rs_blackwell: C = sum_ranks (A_r @ B_r^T) reduce-scattered over
// rows, with A and B given as NVFP4 (packed e2m1 + swizzled e4m3 block scales + one fp32
// decode scale each). The tensor-core mainloop runs kind::mxf4nvf4 block-scaled MMAs
// (K=64 per instruction, scale_vec::4X); everything from the epilogue on (BF16 partial
// tiles, ready counters, multimem ld_reduce reduce-scatter in fp32) is unchanged from
// the BF16 kernel. The per-rank decode scales dec(A)*dec(B) are applied in the epilogue,
// before the cross-rank sum, so every rank may use its own scales.

#include <cassert>
#ifndef MKERNEL_COMPILE_WITHOUT_TORCH
#include <ATen/ATen.h>
#include <c10/cuda/CUDAGuard.h>

#include "dist/dbuf_buffer_bridge.cuh"
#include "dist/parallel_buffer.cuh"
#endif

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <tuple>
#include <type_traits>
#include <vector>

#include "comm/comm.cuh"
#include "comm/multimem.cuh"
#include "common/cuda_checks.cuh"
#include "common/tk_common_util.cuh"
#include "common/tk_types_shared_st.cuh"
#include "common/tk_types_tensor.cuh"
#include "common/types.cuh"
#include "dist/distributed_buffer.cuh"
#include "dist/local_tensor.cuh"
#include "dist/tma.cuh"
#include "memory/tk_ops_group_group.cuh"
#include "memory/tk_ops_thread_memory_tile_tma.cuh"
#include "memory/tk_ops_thread_mma_tcgen05.cuh"
#include "memory/tk_ops_thread_memory_tile_shared_to_tensor.cuh"
#include "common/nvfp4.cuh"
#include "memory/tk_ops_thread_util_tma.cuh"

namespace gemm_rs_blackwell_nvfp4 {
static constexpr int DEFAULT_NUM_CTA = 2;
static constexpr int DEFAULT_NUM_CONSUMER_WARPS = 1;
static constexpr int DEFAULT_SCHEDULER_SWIZZLE_SIZE = 4;
static constexpr int DEFAULT_SIGNALS_PER_TILE = 1;
static constexpr int DEFAULT_RS_STRIP_ROWS = 32;

// The P2P tensor holds:
// 1. epoch counter (first 32B, algined to a sector)
// 2. GEMM-RS ready signal (rest of the buffer)
static constexpr int SYNC_HEADER_BYTES = 32;
static constexpr int SYNC_HEADER_WORDS = SYNC_HEADER_BYTES / sizeof(uint32_t);
static constexpr int SYNC_BUFFER_BYTES = 2 << 20;
static constexpr int SYNC_BUFFER_WORDS = SYNC_BUFFER_BYTES / sizeof(uint32_t);

// Only the owning rank writes its completed epoch. Peers acquire-load it.
using completion_epoch_local_tensor = dist::local_tensor<uint32_t, 1, 1, 1, 1>;
using completion_epoch_dist_tensor =
    dist::distributed_tensor<completion_epoch_local_tensor, INTRA_NUM_DEVICES, false>;

template <int _SCHEDULER_SWIZZLE_SIZE,
          int _SIGNALS_PER_TILE,
          int _RS_STRIP_ROWS,
          int _CONSUMER_WARPS>
struct fused_globals;

template <int _SCHEDULER_SWIZZLE_SIZE,
          int _SIGNALS_PER_TILE,
          int _RS_STRIP_ROWS,
          int _CONSUMER_WARPS>
void launch_gemm_rs_blackwell(const fused_globals<_SCHEDULER_SWIZZLE_SIZE,
                                                  _SIGNALS_PER_TILE,
                                                  _RS_STRIP_ROWS,
                                                  _CONSUMER_WARPS>& G);

template <int _SCHEDULER_SWIZZLE_SIZE,
          int _SIGNALS_PER_TILE,
          int _RS_STRIP_ROWS,
          int _CONSUMER_WARPS>
struct fused_globals {
    static constexpr int NUM_DEVICES = INTRA_NUM_DEVICES;
    static constexpr int NUM_BLOCKS = 148;
    // MMA warps per CTA, each owning a 128-row slice of the CTA's tile. One warp
    // halves the tile height (256x256 per cluster instead of 512x256).
    static constexpr int CONSUMER_WARPS = _CONSUMER_WARPS;
    // The NVFP4 mainloop keeps its block scales in TMEM next to the accumulator
    // (256 accumulator columns + 48 scale columns per pipeline stage), so there is room
    // for exactly one 128x256-per-CTA accumulator: one MMA warp.
    static_assert(CONSUMER_WARPS == 1, "NVFP4 GEMM+RS supports CONSUMER_WARPS == 1 only");
    static constexpr int PRODUCER_WARPS = 1;
    static constexpr int EPILOGUE_WARPGROUPS = 1;
    static constexpr int REDUCE_SCATTER_WARPS = 4;
    static constexpr int EPILOGUE_WARPS = EPILOGUE_WARPGROUPS * kittens::WARPGROUP_WARPS;

    // Warp layout: [epilogue WG(s)] [producer, MMA warp(s), signal] [RS WG]. setmaxnreg
    // is .sync.aligned over a whole warpgroup, so the producer/MMA tail is filled
    // out by the signal warp (and an idle warp with one MMA warp) and the RS warps
    // get a warpgroup of their own.
    static constexpr int PRODUCER_WARP_ID = EPILOGUE_WARPS;
    static constexpr int FIRST_CONSUMER_WARP_ID = PRODUCER_WARP_ID + PRODUCER_WARPS;
    static constexpr int MAINLOOP_WARPGROUP = EPILOGUE_WARPGROUPS;
    static constexpr int RS_WARPGROUP = MAINLOOP_WARPGROUP + 1;
    static constexpr int FIRST_RS_WARP_ID = RS_WARPGROUP * kittens::WARPGROUP_WARPS;
    // The warp that pads the producer/MMA warpgroup publishes tile arrivals, so
    // the epilogue never stalls on the release fence of the signal. It stays the
    // warpgroup's last warp for any MMA warp count.
    static constexpr int SIGNAL_WARP_ID = FIRST_RS_WARP_ID - 1;
    static_assert(FIRST_CONSUMER_WARP_ID + CONSUMER_WARPS <= SIGNAL_WARP_ID,
                  "Producer/MMA/signal warps must fit in one warpgroup");
    static_assert(REDUCE_SCATTER_WARPS == kittens::WARPGROUP_WARPS,
                  "The RS warps must form exactly one warpgroup");

    static constexpr int NUM_WARPS = FIRST_RS_WARP_ID + REDUCE_SCATTER_WARPS;
    static constexpr int NUM_THREADS = NUM_WARPS * kittens::WARP_THREADS;

    static constexpr int MAINLOOP_REGISTERS = 40;
    static constexpr int RS_REGISTERS = 160;
    static constexpr int EPILOGUE_REGISTERS = 224;

    static constexpr int NUM_CLUSTERS = DEFAULT_NUM_CTA;

    // A 2-CTA MMA covers 128 rows per CTA.
    static constexpr int ROW_BLOCK = 128 * CONSUMER_WARPS;
    static constexpr int COL_BLOCK = 256;
    // K values per pipeline stage (128 bytes of packed FP4 per row = one 128B swizzle
    // atom); each stage issues MMA_PER_STAGE K=64 block-scaled MMAs.
    static constexpr int RED_BLOCK = 256;
    static constexpr int RED_BLOCK_BYTES = RED_BLOCK / 2;
    static constexpr int MMA_PER_STAGE = RED_BLOCK / 64;
    // B scale atoms per stage: COL_BLOCK / 128 (one per CTA, multicast to both).
    static constexpr int B_SC_ATOMS = COL_BLOCK / 128;
    static constexpr int C_TILE_DIVISOR = 4;

    // Publications per tile, in epilogue store order: 1 is the whole tile, 2 is each
    // consumer's half (column halves with one consumer). Each covers SIGNAL_ROWS x
    // SIGNAL_COLS.
    static constexpr int SIGNALS_PER_TILE = _SIGNALS_PER_TILE;
    static_assert(SIGNALS_PER_TILE == 1 || SIGNALS_PER_TILE == 2, "SIGNALS_PER_TILE must be 1, 2");

    static constexpr int SIGNAL_ROW_SPLITS =
        SIGNALS_PER_TILE < CONSUMER_WARPS ? SIGNALS_PER_TILE : CONSUMER_WARPS;

    static constexpr int SIGNAL_COL_SPLITS = SIGNALS_PER_TILE / SIGNAL_ROW_SPLITS;
    static constexpr int SIGNAL_ROWS = ROW_BLOCK / SIGNAL_ROW_SPLITS;
    static constexpr int SIGNAL_COLS = COL_BLOCK / SIGNAL_COL_SPLITS;
    static constexpr int CONSUMERS_PER_SIGNAL = CONSUMER_WARPS / SIGNAL_ROW_SPLITS;
    static constexpr int C_CHUNKS_PER_SIGNAL = C_TILE_DIVISOR / SIGNAL_COL_SPLITS;
    static_assert(C_TILE_DIVISOR % SIGNAL_COL_SPLITS == 0,
                  "A signal region must end on a C chunk boundary");

    __host__ __device__ static constexpr int ready_numel(int M, int N) {
        constexpr int divisor = NUM_DEVICES * ROW_BLOCK;
        return ((M + divisor - 1) / divisor) * (N / COL_BLOCK) * SIGNALS_PER_TILE;
    }

    //  [tile_row, tile_col, region] indexing for the ready buffer
    __host__ __device__ static constexpr int ready_idx(int local_tile_row,
                                                       int tile_col,
                                                       int num_tile_cols,
                                                       int region) {
        return (local_tile_row * num_tile_cols + tile_col) * SIGNALS_PER_TILE + region;
    }

    // RS units are RS_M_STRIP_SIZE x RS_COLS strips inside one signal region, so each
    // waits on its region's ready counter.
    static constexpr int RS_M_STRIP_SIZE = _RS_STRIP_ROWS;
    static constexpr int RS_COLS = SIGNAL_COLS;
    static_assert(SIGNAL_ROWS % RS_M_STRIP_SIZE == 0,
                  "An RS strip must not straddle two signal regions");
    // Loads in flight per lane: a whole strip, capped at 32, so a batch never does a larger than
    // 512B load, which would exceed the width of the tensor
    static constexpr int RS_ROWS_PER_STORE = kittens::WARP_THREADS / (RS_COLS / 8);
    static constexpr int RS_STORES_PER_BATCH =
        RS_M_STRIP_SIZE / RS_ROWS_PER_STORE < 32 ? RS_M_STRIP_SIZE / RS_ROWS_PER_STORE : 32;
    static constexpr int RS_STRIPS_PER_SIGNAL = SIGNAL_ROWS / RS_M_STRIP_SIZE;
    // Partition a single tile into strips as well, so we can have more CTAs active per
    // completed RS tile
    static constexpr int RS_STRIPS_PER_TILE = RS_STRIPS_PER_SIGNAL * SIGNALS_PER_TILE;

    static constexpr int TMEM_PIPELINE_STAGES = 1;
    static constexpr int NUM_TMEM_SLOTS = TMEM_PIPELINE_STAGES * CONSUMER_WARPS;

    // used for SMEM allocation
    static constexpr int PRODUCER_CONSUMER_PIPELINE_STAGES = 5;
    // TMEM column layout: [0, 256) accumulator, then per stage MMA_PER_STAGE*4 columns of
    // A scales and MMA_PER_STAGE*8 columns of B scales (fp8 scale tiles pack 4 per column).
    static constexpr int A_SC_TMEM_COL = COL_BLOCK;
    static constexpr int B_SC_TMEM_COL =
        A_SC_TMEM_COL + 4 * MMA_PER_STAGE * PRODUCER_CONSUMER_PIPELINE_STAGES;
    static_assert(B_SC_TMEM_COL + 8 * MMA_PER_STAGE * PRODUCER_CONSUMER_PIPELINE_STAGES <=
                      kittens::MAX_TENSOR_COLS,
                  "accumulator + scale ring exceed tensor memory");
    static constexpr int EPILOGUE_PIPELINE_STAGES = 2;
    // Drained tiles the epilogue may hand off before the signal warp catches up.
    static constexpr int SIGNAL_PIPELINE_STAGES = 4;

    // Tile columns per supergroup in the tile rasterization.
    static constexpr int SCHEDULER_SWIZZLE_SIZE = _SCHEDULER_SWIZZLE_SIZE;
    static_assert(SCHEDULER_SWIZZLE_SIZE > 0, "SCHEDULER_SWIZZLE_SIZE must be greater than 0");

    using A_tile = kittens::st_fp4e2m1_2<ROW_BLOCK / CONSUMER_WARPS, RED_BLOCK_BYTES>;  // [M, K/2]
    using B_tile = kittens::st_fp4e2m1_2<COL_BLOCK / NUM_CLUSTERS, RED_BLOCK_BYTES>;    // [N, K/2]
    // 4 swizzled 512B scale atoms (128 rows x 64 K each) = one stage of one 128-row block.
    // Moved as half so a TMA box row (256 elements) covers one atom.
    using SC_tile = kittens::st_hf<MMA_PER_STAGE, 256, false>;
    using SC_atom = kittens::st_fp8e4m3<32, 16, false>;  // tcgen05.cp 32x128b.warpx4 source

    using C_tt_tile = kittens::tt<float, ROW_BLOCK / CONSUMER_WARPS, COL_BLOCK>;  // [M, N]
    using C_tile = kittens::st_bf<ROW_BLOCK / CONSUMER_WARPS, COL_BLOCK / C_TILE_DIVISOR>;

    static constexpr int MAX_DYNAMIC_SHARED_MEMORY = 227 * 1024;
    static constexpr int DYNAMIC_SHARED_MEMORY =
        (sizeof(A_tile) * CONSUMER_WARPS + sizeof(B_tile) + sizeof(SC_tile) * (1 + B_SC_ATOMS)) *
            PRODUCER_CONSUMER_PIPELINE_STAGES +
        sizeof(C_tile) * EPILOGUE_PIPELINE_STAGES + 1024;
    static constexpr bool SMEM_FITS = DYNAMIC_SHARED_MEMORY <= MAX_DYNAMIC_SHARED_MEMORY;
    static_assert(SMEM_FITS, "Pipeline stages exceed dynamic shared memory");

    // we use the [TP, local_M, N] style for the tensor descriptor so we can minimize the amount of
    // padding required for non-nice sequence lengths to just be just the nearest multiple of 8

    // the TMA itself will handle the padding of local_M to the nearest tile multiple
    using A_local_tensor = dist::local_tensor<kittens::fp4e2m1_2, 1, -1, -1, -1, A_tile>;
    using B_local_tensor = dist::local_tensor<kittens::fp4e2m1_2, 1, 1, -1, -1, B_tile>;
    // Scales: [TP, ceil(M_local/128), K/64, 512 B] and [1, N/128, K/64, 512 B] (as half).
    using A_sc_local_tensor = dist::local_tensor<kittens::half, -1, -1, -1, 256, SC_tile>;
    using B_sc_local_tensor = dist::local_tensor<kittens::half, 1, -1, -1, 256, SC_tile>;
    using C_local_tensor = dist::local_tensor<comm::bf16, 1, -1, -1, -1, C_tile>;
    using C_dist_tensor = dist::distributed_tensor<C_local_tensor, NUM_DEVICES, true>;

    // Peers bump counters through unicast pointers, so no multicast VA is needed.
    using C_ready_barrier =
        dist::distributed_tensor<dist::local_tensor<int, -1, -1, -1, -1>, NUM_DEVICES, false>;

    int dev_idx;
    int M;
    int N;
    int K;

    A_local_tensor A;
    B_local_tensor B;
    A_sc_local_tensor A_sc;
    B_sc_local_tensor B_sc;
    const float* A_dec;  // [1] fp32 decode scale of A (device)
    const float* B_dec;  // [1] fp32 decode scale of B (device)
    C_dist_tensor C;

    C_ready_barrier C_barrier;
    completion_epoch_dist_tensor completion_epochs;

    cudaStream_t stream = nullptr;

    struct pipeline_inputs {
        A_tile A[CONSUMER_WARPS];
        B_tile B;
        SC_tile A_sc;
        SC_tile B_sc[B_SC_ATOMS];
    };

    struct pipeline_outputs {
        C_tile C;
    };

    // bit 0: TMA producer
    // bit 1: TMA consumer
    // bit 2-3: TMEM producer
    // bit 4-5: TMEM consumer
    // bit 6: TMEM allocate
    // bit 7: TMEM deallocate
    static constexpr int PHASE_BITS_INIT = 0b00001101;
};

template <typename>
inline constexpr bool always_false_v = false;

template <int _SCHEDULER_SWIZZLE_SIZE,
          int _SIGNALS_PER_TILE,
          int _RS_STRIP_ROWS,
          int _CONSUMER_WARPS,
          typename DistributedTensor,
          typename LocalTensor,
          typename ReadyTensor>
__host__ inline fused_globals<_SCHEDULER_SWIZZLE_SIZE,
                              _SIGNALS_PER_TILE,
                              _RS_STRIP_ROWS,
                              _CONSUMER_WARPS>
gemm_rs_blackwell_nvfp4_make_globals(LocalTensor& A,
                               LocalTensor& A_sc,
                               LocalTensor& A_dec,
                               LocalTensor& B,
                               LocalTensor& B_sc,
                               LocalTensor& B_dec,
                               DistributedTensor& C,
                               ReadyTensor& sync,
                               int dev_idx,
                               int M,
                               int N,
                               int K,
                               cudaStream_t stream) {
    using fg =
        fused_globals<_SCHEDULER_SWIZZLE_SIZE, _SIGNALS_PER_TILE, _RS_STRIP_ROWS, _CONSUMER_WARPS>;
    // Slice each rank's sync buffer into the epoch word and the ready grid.
    uint64_t epoch_ptrs[fg::NUM_DEVICES];
    uint64_t ready_ptrs[fg::NUM_DEVICES];
    const int ready_numel = fg::ready_numel(M, N);

#ifndef MKERNEL_COMPILE_WITHOUT_TORCH
    if constexpr (std::is_same_v<LocalTensor, at::Tensor> &&
                  std::is_same_v<DistributedTensor, dist::ParallelBuffer> &&
                  std::is_same_v<ReadyTensor, dist::ParallelBuffer>) {
        // A CTA tile must not straddle two ranks' rows: the signal warp sends a whole
        // region to one rank, and the RS warps enumerate whole tiles per rank.
        TORCH_CHECK(M % fg::NUM_DEVICES == 0 && N % fg::COL_BLOCK == 0,
                    "M / world_size must be a multiple of ",
                    fg::ROW_BLOCK,
                    " and N a multiple of ",
                    fg::COL_BLOCK);
        TORCH_CHECK(sync.data_.element_size() == sizeof(uint32_t) &&
                        sync.data_.numel() == SYNC_BUFFER_WORDS,
                    "sync must be an int32 buffer of shape gemm_rs_blackwell_sync_shape");
        const int m_local = M / fg::NUM_DEVICES;
        TORCH_CHECK(K % fg::RED_BLOCK == 0, "K must be a multiple of ", fg::RED_BLOCK);
        TORCH_CHECK(A.scalar_type() == at::kByte && A.dim() == 2 && A.size(0) == M &&
                        A.size(1) == K / 2 && A.is_contiguous(),
                    "A must be packed NVFP4: uint8 [M, K/2]");
        TORCH_CHECK(B.scalar_type() == at::kByte && B.dim() == 2 && B.size(0) == N &&
                        B.size(1) == K / 2 && B.is_contiguous(),
                    "B must be packed NVFP4: uint8 [N, K/2]");
        TORCH_CHECK(A_sc.scalar_type() == at::kByte && A_sc.is_contiguous() &&
                        size_t(A_sc.numel()) ==
                            nvfp4::sf_swizzled_bytes(fg::NUM_DEVICES, m_local, K),
                    "A_sc must be nvfp4_quantize(A_bf16, row_groups=world_size) scales");
        TORCH_CHECK(B_sc.scalar_type() == at::kByte && B_sc.is_contiguous() &&
                        size_t(B_sc.numel()) == nvfp4::sf_swizzled_bytes(1, N, K),
                    "B_sc must be nvfp4_quantize(B_bf16) scales");
        TORCH_CHECK(A_dec.scalar_type() == at::kFloat && A_dec.numel() == 1 &&
                        B_dec.scalar_type() == at::kFloat && B_dec.numel() == 1,
                    "A_dec / B_dec must be fp32 [1]");
        TORCH_CHECK(SYNC_HEADER_WORDS + ready_numel <= SYNC_BUFFER_WORDS,
                    "M=",
                    M,
                    ", N=",
                    N,
                    " needs more ready counters than the sync buffer holds");
        TORCH_CHECK(int(sync.raw_ptrs_.size()) == fg::NUM_DEVICES,
                    "sync must span ",
                    fg::NUM_DEVICES,
                    " ranks");
        for (int i = 0; i < fg::NUM_DEVICES; i++) {
            epoch_ptrs[i] = reinterpret_cast<uint64_t>(sync.raw_ptrs_[i]);
            ready_ptrs[i] = epoch_ptrs[i] + SYNC_HEADER_BYTES;
        }
        return {.dev_idx = dev_idx,
                .M = M,
                .N = N,
                .K = K,
                .A = dist::local_tensor_from_tensor<typename fg::A_local_tensor>(
                    A, 1, fg::NUM_DEVICES, M / fg::NUM_DEVICES, K / 2),
                .B = dist::local_tensor_from_tensor<typename fg::B_local_tensor>(B, 1, 1, N, K / 2),
                .A_sc = dist::local_tensor_from_tensor<typename fg::A_sc_local_tensor>(
                    A_sc, fg::NUM_DEVICES, nvfp4::ceil_div(m_local, 128), K / 64, 256),
                .B_sc = dist::local_tensor_from_tensor<typename fg::B_sc_local_tensor>(
                    B_sc, 1, N / 128, K / 64, 256),
                .A_dec = A_dec.template data_ptr<float>(),
                .B_dec = B_dec.template data_ptr<float>(),
                .C = dist::distributed_tensor_from_buffer<typename fg::C_dist_tensor>(
                    C, 1, fg::NUM_DEVICES, M / fg::NUM_DEVICES, N),
                .C_barrier = dist::make_distributed_tensor<typename fg::C_ready_barrier>(
                    ready_ptrs, 1, 1, 1, ready_numel),
                .completion_epochs = dist::make_distributed_tensor<completion_epoch_dist_tensor>(
                    epoch_ptrs, 1, 1, 1, 1),
                .stream = stream};
    } else {
        static_assert(always_false_v<LocalTensor>, "Unsupported LocalTensorType");
    }
#else
    static_assert(always_false_v<LocalTensor>,
                  "The NVFP4 GEMM+RS needs the Torch build (construct fused_globals directly otherwise)");
#endif
}

namespace {
__device__ __forceinline__ void reduce_load_16B_no_clobber(uint32_t* out, const comm::bf16* src) {
    asm volatile(
        "multimem.ld_reduce.relaxed.sys.global.add.acc::f32.v4.bf16x2 "
        "{%0, %1, %2, %3}, [%4];"
        : "=r"(out[0]), "=r"(out[1]), "=r"(out[2]), "=r"(out[3])
        : "l"(src));
}

__device__ __forceinline__ void store_16B(comm::bf16* dst, const uint32_t* in) {
    asm volatile("st.global.v4.b32 [%0], {%1, %2, %3, %4};"
                 :
                 : "l"(dst), "r"(in[0]), "r"(in[1]), "r"(in[2]), "r"(in[3]));
}
}  // namespace
};  // namespace gemm_rs_blackwell_nvfp4
