#include "memory/tk_ops_thread_mma_tcgen05.cuh"
#include <ATen/ATen.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda.h>
#include <cuda_bf16.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <tuple>
#include <vector>

#include "comm/atomic_u32.cuh"
#include "comm/comm.cuh"
#include "comm/multimem.cuh"
#include "common/cuda_checks.cuh"
#include "common/tk_common_base_types.cuh"
#include "common/tk_common_util.cuh"
#include "common/tk_types_register_rt.cuh"
#include "common/tk_types_shared_st.cuh"
#include "common/tk_types_tensor.cuh"
#include "common/types.cuh"
#include "dist/dbuf_buffer_bridge.cuh"
#include "dist/distributed_buffer.cuh"
#include "dist/local_tensor.cuh"
#include "memory/tk_ops_group_group.cuh"
#include "memory/tk_ops_thread_memory_tile_tma.cuh"
#include "memory/tk_ops_thread_util_sync.cuh"
#include "memory/tk_ops_thread_util_tma.cuh"
#include "memory/tk_ops_thread_util_util.cuh"
#include "memory/tk_ops_thread_memory_tile_shared_to_tensor.cuh"
#include "operators/gemm_ar/gemm_ar_blackwell_nvfp4.cuh"
// clang-format off
// this has to go under tk_ops_group_group
#include "dist/tma.cuh"
#include "memory/tk_ops_group_util_util.cuh"
// clang-format on

using namespace kittens;

namespace gemm_ar_blackwell_nvfp4 {

// use snake-like pattern, but without the safety path for odd numbered shapes referenced from:
// https://github.com/HazyResearch/ThunderKittens/blob/0230013a72b51338a137b50f69538ec69d4d4675/include/common/util.cuh#L367
template <int SUPERGROUP_WIDTH = 8>
__device__ __forceinline__ std::tuple<int, int> calculate_tile_idx(int num_rows,
                                                                   int num_cols,
                                                                   int tile_idx) {
    const int supergroup_numel = num_rows * SUPERGROUP_WIDTH;
    const int supergroup_idx = tile_idx / supergroup_numel;

    const int row_idx = (tile_idx % supergroup_numel) / SUPERGROUP_WIDTH;
    const int col_idx = supergroup_idx * SUPERGROUP_WIDTH + tile_idx % SUPERGROUP_WIDTH;

    return {(supergroup_idx & 1) ? num_rows - row_idx - 1 : row_idx, col_idx};
};

template <int NUM_CTA, int ACC, typename D, typename A, typename B, typename SA, typename SB>
__device__ __forceinline__ void mma_ABt_scaled_ncta(
    D& d, const A& a, const B& b, const SA& sa, const SB& sb, semaphore& sem) {
    kittens::mma<transpose::N, transpose::T, D, A, B, SA, SB, ACC, NUM_CTA>(d, a, b, sa, sb, sem);
}

template <int SUPERGROUP_WIDTH, int GEMM_TO_AR_SIGNAL_STRATEGY, int _NUM_COMP_SM>
__device__ __forceinline__ void fused_comp_sm(const fused_globals& G) {
    using config = config_t<_NUM_COMP_SM>;
    using fg = fused_globals;
    const int cta_rank = cluster_ctarank();
    const int warp_id = warpid();
    const int warpgroup_id = warpgroupid();

    if (warp_id == 0 && elect_warp_leader()) {
        G.A.prefetch_tma<fg::A_tile>();
        G.B.prefetch_tma<fg::B_tile>();
        G.A_sc.prefetch_tma<fg::SC_tile>();
        G.B_sc.prefetch_tma<fg::SC_tile>();
        G.C_dist[G.dev_idx].prefetch_tma<fg::C_tile>();
    }

    const int num_row_tiles = G.M / (fg::ROW_BLOCK * config::NUM_CLUSTERS);
    const int num_col_tiles = G.N / fg::COL_BLOCK;
    const int num_tiles_total = num_row_tiles * num_col_tiles;
    const int cluster_idx = blockIdx.x / config::NUM_CLUSTERS;
    const int num_comp_clusters = config::NUM_COMP_SM / config::NUM_CLUSTERS;

    extern __shared__ int __shm[];
    tma_swizzle_allocator smem_allocator((int*)&__shm[0]);

    fg::pipeline_inputs(&inputs_smem)[fg::PIPELINE_STAGES] =
        smem_allocator.allocate<fg::pipeline_inputs, fg::PIPELINE_STAGES>();
    fg::C_tile(&C_smem)[fg::NUM_C_TILES] = smem_allocator.allocate<fg::C_tile, fg::NUM_C_TILES>();

    __shared__ semaphore tma_load[fg::PIPELINE_STAGES];
    __shared__ semaphore mma_finish[fg::PIPELINE_STAGES];
    __shared__ semaphore epilogue_ready;
    __shared__ semaphore epilogue_tmem_finished;
    __shared__ semaphore tmem_finished;
    __shared__ uint32_t tmem_addr;
    tensor_allocator<1, config::NUM_CLUSTERS> tm_alloc{};

    uint32_t phasebits = config::PHASE_BITS_INIT;

    if (warp_id == 0 && elect_warp_leader()) {
#pragma unroll
        for (int i = 0; i < fg::PIPELINE_STAGES; i++) {
            init_semaphore(tma_load[i], 0, config::NUM_CLUSTERS);
            init_semaphore(mma_finish[i], 0, config::CONSUMER_WARPS);
        }
        init_semaphore(epilogue_ready, 0, 1);
        init_semaphore(epilogue_tmem_finished, WARPGROUP_WARPS * config::NUM_CLUSTERS, 0);
        init_semaphore(tmem_finished, 1);
    }

    if (warp_id == 1) {
        tm_alloc.provision(tmem_addr);
    }
    tensor_before_thread_sync();
    __syncthreads();
    tensor_after_thread_sync();
    tm_alloc.set_addr(tmem_addr);

    everyone::tma::cluster::sync();

    auto load = [&](int tile_row_idx, int tile_col_idx, int& input_stage_id) {
        for (int i = 0; i < G.K / fg::RED_BLOCK; i++) {
            wait(mma_finish[input_stage_id], (phasebits >> config::PHASE_BIT_MMA_FINISH) & 0b1);
            // Own A / B / A-scale slices, plus this CTA's B-scale atom multicast to both
            // CTAs (each delivery is credited to CTA 0's barrier).
            tma::cluster::expect_bytes(tma_load[input_stage_id],
                                       sizeof(fg::A_tile) + sizeof(fg::B_tile) +
                                           sizeof(fg::SC_tile) * (1 + config::NUM_CLUSTERS),
                                       0);
            tma::cluster::load_async(inputs_smem[input_stage_id].A,
                                     G.A,
                                     {tile_row_idx, i},
                                     tma_load[input_stage_id],
                                     (uint16_t)(1 << cta_rank),
                                     0);
            tma::cluster::load_async(inputs_smem[input_stage_id].A_sc,
                                     G.A_sc,
                                     {tile_row_idx, i, 0},
                                     tma_load[input_stage_id],
                                     (uint16_t)(1 << cta_rank),
                                     0);
            tma::cluster::load_async(inputs_smem[input_stage_id].B,
                                     G.B,
                                     {tile_col_idx * config::NUM_CLUSTERS + cta_rank, i},
                                     tma_load[input_stage_id],
                                     (uint16_t)(1 << cta_rank),
                                     0);
            tma::cluster::load_async(inputs_smem[input_stage_id].B_sc[cta_rank],
                                     G.B_sc,
                                     {tile_col_idx * config::NUM_CLUSTERS + cta_rank, i, 0},
                                     tma_load[input_stage_id],
                                     (uint16_t)(0b11),
                                     0);

            input_stage_id = (input_stage_id + 1) % fg::PIPELINE_STAGES;
            if (input_stage_id == 0) {
                phasebits ^= (1 << config::PHASE_BIT_MMA_FINISH);
            }
        }
    };

    auto accumulator_tmem = [&]() { return tm_alloc.template allocate<fg::C_tt_tile>(0); };
    auto a_sc_tmem = [&](int stage) {
        return tm_alloc.template allocate<full_tt_fp8e4m3<16 * fg::MMA_PER_STAGE>>(
            fg::A_SC_TMEM_COL + stage * 4 * fg::MMA_PER_STAGE);
    };
    auto b_sc_tmem = [&](int stage) {
        return tm_alloc.template allocate<full_tt_fp8e4m3<32 * fg::MMA_PER_STAGE>>(
            fg::B_SC_TMEM_COL + stage * 8 * fg::MMA_PER_STAGE);
    };
    auto stage_scales = [&](int stage) {
        auto a_sc = a_sc_tmem(stage);
        auto b_sc = b_sc_tmem(stage);
#pragma unroll
        for (int ii = 0; ii < fg::MMA_PER_STAGE; ii++) {
            auto& a_atom = *reinterpret_cast<fg::SC_atom*>(
                reinterpret_cast<uint64_t>(&inputs_smem[stage].A_sc.data[0]) +
                nvfp4::SF_ATOM_BYTES * ii);
            auto a_dst = a_sc.template subtile<full_tt_fp8e4m3<16>>(ii * 16);
            load_mxnv_scale_async2(a_dst, a_atom);
#pragma unroll
            for (int j = 0; j < fg::B_SC_ATOMS; j++) {
                auto& b_atom = *reinterpret_cast<fg::SC_atom*>(
                    reinterpret_cast<uint64_t>(&inputs_smem[stage].B_sc[j].data[0]) +
                    nvfp4::SF_ATOM_BYTES * ii);
                auto b_dst =
                    b_sc.template subtile<full_tt_fp8e4m3<16>>(ii * fg::B_SC_ATOMS * 16 + j * 16);
                load_mxnv_scale_async2(b_dst, b_atom);
            }
        }
    };

    auto consume = [&](int& input_stage_id) {
        wait(epilogue_tmem_finished, (phasebits >> config::PHASE_BIT_EPILOGUE_FINISHED) & 0b1);
        auto accumulator = accumulator_tmem();
        for (int i = 0; i < G.K / fg::RED_BLOCK; i++) {
            wait(tma_load[input_stage_id], (phasebits >> config::PHASE_BIT_TMA_LOAD) & 0b1);
            stage_scales(input_stage_id);
            if (i == 0) {
                mma_ABt_scaled_ncta<config::NUM_CLUSTERS, 0>(accumulator,
                                                             inputs_smem[input_stage_id].A,
                                                             inputs_smem[input_stage_id].B,
                                                             a_sc_tmem(input_stage_id),
                                                             b_sc_tmem(input_stage_id),
                                                             mma_finish[input_stage_id]);
            } else {
                mma_ABt_scaled_ncta<config::NUM_CLUSTERS, 1>(accumulator,
                                                             inputs_smem[input_stage_id].A,
                                                             inputs_smem[input_stage_id].B,
                                                             a_sc_tmem(input_stage_id),
                                                             b_sc_tmem(input_stage_id),
                                                             mma_finish[input_stage_id]);
            }
            input_stage_id = (input_stage_id + 1) % fg::PIPELINE_STAGES;
            if (input_stage_id == 0) {
                phasebits ^= (1 << config::PHASE_BIT_TMA_LOAD);
            }
        }
        kittens::detail::tcgen05::commit<config::NUM_CLUSTERS>(epilogue_ready);
        phasebits ^= (1 << config::PHASE_BIT_EPILOGUE_FINISHED);
    };

    auto epilogue = [&](int tile_row_idx, int tile_col_idx) {
        wait(epilogue_ready, (phasebits >> config::PHASE_BIT_EPILOGUE_READY) & 0b1);

        const auto& C_out = G.C_dist[G.dev_idx];
        constexpr int C_CHUNK_COLS = fg::COL_BLOCK / fg::EPILOGUE_STAGES;
        // Drained, scaled and stored one chunk at a time: holding all eight bf16 chunks
        // plus the fp32 staging tile spills. The accumulator is released after the last
        // chunk has been read.
        rt_bf<fg::ROW_BLOCK / WARPGROUP_WARPS, C_CHUNK_COLS> c_reg;
        rt_fl<fg::ROW_BLOCK / WARPGROUP_WARPS, C_CHUNK_COLS> c_acc;
        constexpr int epilogue_barrier = 1;

        // NVFP4 decode with this rank's own per-tensor scales, before the BF16 partial
        // goes into the cross-rank sum.
        const float alpha = __ldg(G.A_dec) * __ldg(G.B_dec);
        auto accumulator = accumulator_tmem();
#pragma unroll
        for (int i = 0; i < fg::EPILOGUE_STAGES; i++) {
            warpgroup::load_async(
                c_acc,
                accumulator.template subtile<tt<float, fg::ROW_BLOCK, C_CHUNK_COLS>>(
                    i * C_CHUNK_COLS));
            tensor_load_wait();
#pragma unroll
            for (int h = 0; h < c_acc.height; h++) {
#pragma unroll
                for (int w = 0; w < c_acc.width; w++) {
#pragma unroll
                    for (int k = 0; k < c_acc.tiles[h][w].packed_per_thread; k++) {
                        const float2 v = c_acc.tiles[h][w].data[k];
                        c_reg.tiles[h][w].data[k] =
                            __floats2bfloat162_rn(v.x * alpha, v.y * alpha);
                    }
                }
            }

            if (i == fg::EPILOGUE_STAGES - 1) {
                warpgroup::sync(epilogue_barrier);
                if (elect_warp_leader()) {
                    tma::cluster::arrive(epilogue_tmem_finished, 0);
                }
            }

            dist::tma::store_async_read_wait<fg::NUM_C_TILES - 1>();
            warpgroup::sync(epilogue_barrier);
            warpgroup::store(C_smem[i % fg::NUM_C_TILES], c_reg);
            warpgroup::sync(epilogue_barrier);
            if (warpgroup::laneid() == 0) {
                dist::tma::store_async(C_out,
                                       C_smem[i % fg::NUM_C_TILES],
                                       {tile_row_idx, tile_col_idx * fg::EPILOGUE_STAGES + i});
            }
        }
        phasebits ^= (1 << config::PHASE_BIT_EPILOGUE_READY);
    };

    if (warpgroup_id >= config::EPILOGUE_WARPGROUPS) {
        warpgroup::decrease_registers<config::MAINLOOP_REGISTERS>();

        if (warp_id == config::PRODUCER_WARP_ID) {
            if (elect_warp_leader()) {
                int input_stage_id = 0;
                for (int tile_id = cluster_idx; tile_id < num_tiles_total;
                     tile_id += num_comp_clusters) {
                    auto [tile_row_id, tile_col_id] =
                        calculate_tile_idx<SUPERGROUP_WIDTH>(num_row_tiles, num_col_tiles, tile_id);
                    load(tile_row_id * config::NUM_CLUSTERS + cta_rank, tile_col_id, input_stage_id);
                }
            }
        } else if (warp_id == config::FIRST_CONSUMER_WARP_ID) {
            if (cta_rank == 0 && elect_warp_leader()) {
                int input_stage_id = 0;
                for (int iter = cluster_idx; iter < num_tiles_total; iter += num_comp_clusters) {
                    consume(input_stage_id);
                }
            }
        }
    } else {
        warpgroup::increase_registers<config::EPILOGUE_REGISTERS>();

        for (int tile_id = cluster_idx; tile_id < num_tiles_total; tile_id += num_comp_clusters) {
            auto [tile_row_id, tile_col_id] =
                calculate_tile_idx<SUPERGROUP_WIDTH>(num_row_tiles, num_col_tiles, tile_id);
            const int c_row_tile = tile_row_id * config::NUM_CLUSTERS + cta_rank;
            epilogue(c_row_tile, tile_col_id);

            dist::tma::store_async_wait();

            // The comm side gives sub-row (c_row_tile % NUM_DEVICES_PER_TILE) of the cluster
            // tiles whose comm-level index is d / NUM_DEVICES_PER_TILE mod COL_CLASSES to
            // device d; with SUPERGROUP_WIDTH % COL_CLASSES == 0 that index matches the
            // column tile's residue.
            const int device_to_signal = (c_row_tile % config::NUM_DEVICES_PER_TILE) +
                (tile_col_id % config::COL_CLASSES) * config::NUM_DEVICES_PER_TILE;

            if (warpgroup::laneid() == 0) {
                if constexpr (GEMM_TO_AR_SIGNAL_STRATEGY == GemmToArSignalStrategy::PUSH) {
                    dist::signal(
                        G.comp_comm_barrier, {c_row_tile, tile_col_id}, device_to_signal, 1);
                } else {
                    comm::atomic_u32::release_store_gpu(
                        &G.comp_comm_barrier[G.dev_idx][{c_row_tile, tile_col_id}], G.epoch);
                }
            }
        }

        tensor_before_thread_sync();
        group<config::EPILOGUE_WARPS>::sync(config::EPILOGUE_WARPGROUPS + 1);

        if (group<config::EPILOGUE_WARPS>::warpid() == 0) {
            if (elect_warp_leader()) {
                tma::cluster::arrive(tmem_finished, 1 - cta_rank);
            }
            wait(tmem_finished, 0);
            tm_alloc.deprovision();
        }
    }
}

// ============================================================================
// Intranode All-Reduce
// ============================================================================
//
// Ported from gemm_ar.cu's gemm_ar_pipelined_ar_tile
template <int AR_UNROLL, int SUBTILE_M, int SUBTILE_N>
__device__ __forceinline__ void pipelined_ar_tile(const fused_globals& G,
                                                  int row_base,
                                                  int col_base);

template <int SUPERGROUP_WIDTH, int AR_UNROLL, int GEMM_TO_AR_SIGNAL_STRATEGY, int _NUM_COMP_SM>
__device__ __forceinline__ void fused_intranode_sm(const fused_globals& G) {
    using config = config_t<_NUM_COMP_SM>;
    const int iter_gate_value = G.epoch * config::NUM_DEVICES;

    // we would like to handle tiles on a 128*256 basis, so the for loop should go based on that
    const int num_tiles_per_row = G.N / fused_globals::COL_BLOCK;
    const int num_row_tiles = G.M / (fused_globals::ROW_BLOCK / config::CONSUMER_WARPS);
    const int num_tiles_total = num_row_tiles * num_tiles_per_row;
    const int comm_block_idx = blockIdx.x - config::NUM_COMP_SM;
    constexpr int NUM_DEVICES_PER_TILE = config::NUM_DEVICES_PER_TILE;

    const int num_comm_row_tiles = num_row_tiles / (config::CONSUMER_WARPS * config::NUM_CLUSTERS);
    const int comm_row_idx = G.dev_idx % NUM_DEVICES_PER_TILE;
    static_assert(config::NUM_DEVICES >= NUM_DEVICES_PER_TILE,
                  "Intranode design was not made for fewer devices than row sub-tiles");
    static_assert(GEMM_TO_AR_SIGNAL_STRATEGY != GemmToArSignalStrategy::PUSH ||
                      SUPERGROUP_WIDTH % config::COL_CLASSES == 0,
                  "PUSH signalling needs the column residue to match the comm-level tile");

    const int tile_id_stride = config::NUM_DEVICES * config::NUM_COMM_SM;
    for (int tile_id = G.dev_idx + comm_block_idx * config::NUM_DEVICES; tile_id < num_tiles_total;
         tile_id += tile_id_stride) {
        // 4 devices handle 1 comp tile, stacked vertically, since completions come in 512 * 256
        // groups
        const int comm_level_tile_id = tile_id / NUM_DEVICES_PER_TILE;
        auto [tile_row_idx, tile_col_idx] = calculate_tile_idx<SUPERGROUP_WIDTH>(
            num_comm_row_tiles, num_tiles_per_row, comm_level_tile_id);

        // we can use a relaxed wait here, since every operation after this is multimem, which does
        // not go through the L1 cache + signal from before is a release add operation
        const int actual_tile_row = tile_row_idx * NUM_DEVICES_PER_TILE + comm_row_idx;
        if (threadIdx.x == 0) {
            // only need a gpu scope load here, since we only need the data to be present in the
            // local L2
            if constexpr (GEMM_TO_AR_SIGNAL_STRATEGY == GemmToArSignalStrategy::PUSH) {
                int val;
                do {
                    val = comm::atomic_u32::relaxed_load_s32_gpu(
                        &G.comp_comm_barrier[G.dev_idx][{actual_tile_row, tile_col_idx}]);
                } while (val < iter_gate_value);
            } else {
                int val;
                do {
                    comm::multimem<int>::ld_reduce<comm::reduce_op::MIN,
                                                   comm::memory_model::STRONG>(
                        val,
                        reinterpret_cast<const int*>(
                            G.comp_comm_barrier.mc_ptr_at({actual_tile_row, tile_col_idx})));
                } while (val < (int)G.epoch);
            }
        }
        __syncthreads();

        const int row_base = actual_tile_row * (fused_globals::ROW_BLOCK / config::CONSUMER_WARPS);
        const int col_base = tile_col_idx * fused_globals::COL_BLOCK;
        pipelined_ar_tile<AR_UNROLL,
                          fused_globals::ROW_BLOCK / config::CONSUMER_WARPS,
                          fused_globals::COL_BLOCK>(G, row_base, col_base);
    }
}

namespace ar_detail {
// create variations for how much caching can be done based on the unroll factor, to stay within
// the register limits

template <int AR_UNROLL, int SUBTILE_M, int SUBTILE_N>
__device__ __forceinline__ void ar_unroll_no_cache(
    const fused_globals::C_distributed_tensor& C_dist,
    const fused_globals::C_final_tensor& C_final,
    int row_base,
    int col_base);

template <int AR_UNROLL, int SUBTILE_M, int SUBTILE_N>
__device__ __forceinline__ void ar_unroll_ld_cached(
    const fused_globals::C_distributed_tensor& C_dist,
    const fused_globals::C_final_tensor& C_final,
    int row_base,
    int col_base);

template <int AR_UNROLL, int SUBTILE_M, int SUBTILE_N>
__device__ __forceinline__ void ar_unroll_cached(const fused_globals::C_distributed_tensor& C_dist,
                                                 const fused_globals::C_final_tensor& C_final,
                                                 int row_base,
                                                 int col_base);
}  // namespace ar_detail

template <int AR_UNROLL, int SUBTILE_M, int SUBTILE_N>
__device__ __forceinline__ void pipelined_ar_tile(const fused_globals& G,
                                                  int row_base,
                                                  int col_base) {
    if constexpr (AR_UNROLL >= 32) {
        ar_detail::ar_unroll_ld_cached<AR_UNROLL, SUBTILE_M, SUBTILE_N>(
            G.C_dist, G.C_final, row_base, col_base);
    } else {
        ar_detail::ar_unroll_cached<AR_UNROLL, SUBTILE_M, SUBTILE_N>(
            G.C_dist, G.C_final, row_base, col_base);
    }
}

template <int SUPERGROUP_WIDTH, int AR_UNROLL, int GEMM_TO_AR_SIGNAL_STRATEGY, int _NUM_COMP_SM>
__device__ __forceinline__ void fused_kernel(const fused_globals& G) {
    if (blockIdx.x < _NUM_COMP_SM) {
        fused_comp_sm<SUPERGROUP_WIDTH, GEMM_TO_AR_SIGNAL_STRATEGY, _NUM_COMP_SM>(G);
    } else {
        fused_intranode_sm<SUPERGROUP_WIDTH, AR_UNROLL, GEMM_TO_AR_SIGNAL_STRATEGY, _NUM_COMP_SM>(
            G);
    }
}

template <int SUPERGROUP_WIDTH, int AR_UNROLL, int GEMM_TO_AR_SIGNAL_STRATEGY, int _NUM_COMP_SM>
__global__ __cluster_dims__(config::NUM_CLUSTERS, 1, 1)
    __launch_bounds__(config::NUM_THREADS,
                      1) void gemm_ar_fused_kernel_stub(const __grid_constant__ fused_globals G) {
    fused_kernel<SUPERGROUP_WIDTH, AR_UNROLL, GEMM_TO_AR_SIGNAL_STRATEGY, _NUM_COMP_SM>(G);
}

template <int SUPERGROUP_WIDTH, int AR_UNROLL, int GEMM_TO_AR_SIGNAL_STRATEGY, int _NUM_COMP_SM>
void launch_fused_gemm_ar_blackwell_nvfp4(const fused_globals& G) {
    TORCH_CHECK((G.N / fused_globals::COL_BLOCK) % SUPERGROUP_WIDTH == 0,
                "gemm_ar_blackwell_nvfp4: N / 256 must be a multiple of ", SUPERGROUP_WIDTH);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    constexpr int smem_size = fused_globals::DYNAMIC_SHARED_MEMORY;
    constexpr int num_threads = config::NUM_THREADS;
    constexpr int grid = config::NUM_BLOCKS;

    auto this_kernel = gemm_ar_fused_kernel_stub<SUPERGROUP_WIDTH,
                                                 AR_UNROLL,
                                                 GEMM_TO_AR_SIGNAL_STRATEGY,
                                                 _NUM_COMP_SM>;

    MKERNEL_CUDACHECK(
        cudaFuncSetAttribute(this_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_size));

    this_kernel<<<grid, num_threads, smem_size, stream>>>(G);
}

namespace ar_detail {
template <int AR_UNROLL, int SUBTILE_M, int SUBTILE_N>
__device__ __forceinline__ void ar_unroll_cached(const fused_globals::C_distributed_tensor& C_dist,
                                                 const fused_globals::C_final_tensor& C_final,
                                                 int row_base,
                                                 int col_base) {
    constexpr int UNITS_PER_ROW = SUBTILE_N / 2;            // 128
    constexpr int TOTAL_UNITS = SUBTILE_M * UNITS_PER_ROW;  // 16384
    constexpr int NT = config::NUM_THREADS;
    constexpr int BATCH = AR_UNROLL * NT;

    for (int base = threadIdx.x; base < TOTAL_UNITS; base += BATCH) {
        comm::bf16_2* ld_ptrs[AR_UNROLL];
        comm::bf16_2* st_ptrs[AR_UNROLL];
        uint32_t tmps[AR_UNROLL];

        // Consecutive threads take consecutive bf16_2 units, so each warp's
        // requests coalesce into contiguous 128B chunks.
#pragma unroll
        for (int u = 0; u < AR_UNROLL; u++) {
            const int j = base + u * config::NUM_THREADS;
            if (j < TOTAL_UNITS) {
                const int r = row_base + j / UNITS_PER_ROW;
                const int c = col_base + (j % UNITS_PER_ROW) * 2;
                ld_ptrs[u] = reinterpret_cast<comm::bf16_2*>(C_dist.mc_ptr_at({r, c}));
                st_ptrs[u] = reinterpret_cast<comm::bf16_2*>(C_final.mc_ptr_at({r, c}));
            }
        }

        // All loads before any store — this is the whole point of the helper.
#pragma unroll
        for (int u = 0; u < AR_UNROLL; u++) {
            if (base + u * config::NUM_THREADS < TOTAL_UNITS) {
                comm::multimem<comm::bf16_2>::ld_reduce_add_weak_bits_no_clobber(tmps[u],
                                                                                 ld_ptrs[u]);
            }
        }

#pragma unroll
        for (int u = 0; u < AR_UNROLL; u++) {
            if (base + u * config::NUM_THREADS < TOTAL_UNITS) {
                comm::multimem<comm::bf16_2>::st_weak_bits_no_clobber(st_ptrs[u], tmps[u]);
            }
        }
    }
}

template <int AR_UNROLL, int SUBTILE_M, int SUBTILE_N>
__device__ __forceinline__ void ar_unroll_ld_cached(
    const fused_globals::C_distributed_tensor& C_dist,
    const fused_globals::C_final_tensor& C_final,
    int row_base,
    int col_base) {
    constexpr int UNITS_PER_ROW = SUBTILE_N / 2;            // 128
    constexpr int TOTAL_UNITS = SUBTILE_M * UNITS_PER_ROW;  // 16384
    constexpr int NT = config::NUM_THREADS;
    constexpr int BATCH = AR_UNROLL * NT;

    for (int base = threadIdx.x; base < TOTAL_UNITS; base += BATCH) {
        comm::bf16_2* ld_ptrs[AR_UNROLL];
        uint32_t tmps[AR_UNROLL];

        // Consecutive threads take consecutive bf16_2 units, so each warp's
        // requests coalesce into contiguous 128B chunks.
#pragma unroll
        for (int u = 0; u < AR_UNROLL; u++) {
            const int j = base + u * config::NUM_THREADS;
            if (j < TOTAL_UNITS) {
                const int r = row_base + j / UNITS_PER_ROW;
                const int c = col_base + (j % UNITS_PER_ROW) * 2;
                ld_ptrs[u] = reinterpret_cast<comm::bf16_2*>(C_dist.mc_ptr_at({r, c}));
            }
        }

        // All loads before any store — this is the whole point of the helper.
#pragma unroll
        for (int u = 0; u < AR_UNROLL; u++) {
            const int j = base + u * config::NUM_THREADS;
            if (j < TOTAL_UNITS) {
                comm::multimem<comm::bf16_2>::ld_reduce_add_weak_bits_no_clobber(tmps[u],
                                                                                 ld_ptrs[u]);
            }
        }

        const ptrdiff_t st_delta = C_final.mc_ptr - C_dist.mc_ptr;  // outside the loop
#pragma unroll
        for (int u = 0; u < AR_UNROLL; u++) {
            if (base + u * config::NUM_THREADS < TOTAL_UNITS) {
                comm::multimem<comm::bf16_2>::st_weak_bits_no_clobber(
                    reinterpret_cast<comm::bf16_2*>(reinterpret_cast<comm::bf16*>(ld_ptrs[u]) +
                                                    st_delta),
                    tmps[u]);
            }
        }
    }
}
};  // namespace ar_detail
};  // namespace gemm_ar_blackwell_nvfp4

#include "operators/gemm_ar/gemm_ar_blackwell_nvfp4_session.cuh"

