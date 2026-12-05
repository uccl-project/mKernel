#include "memory/tk_ops_thread_mma_tcgen05.cuh"
#ifndef MKERNEL_COMPILE_WITHOUT_TORCH
#include <ATen/ATen.h>
#include <ATen/cuda/CUDABlas.h>
#include <c10/cuda/CUDAGuard.h>

#include "dist/dbuf_buffer_bridge.cuh"
#endif

#include <cuda.h>
#include <cuda_bf16.h>

#include <algorithm>
#include <cassert>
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
#include "dist/distributed_buffer.cuh"
#include "dist/local_tensor.cuh"
#include "memory/tk_ops_group_group.cuh"
#include "memory/tk_ops_thread_memory_tile_tma.cuh"
#include "memory/tk_ops_thread_util_sync.cuh"
#include "memory/tk_ops_thread_util_tma.cuh"
#include "memory/tk_ops_thread_util_util.cuh"
#include "memory/tk_ops_thread_memory_tile_shared_to_tensor.cuh"
#include "operators/gemm_rs/gemm_rs_blackwell_nvfp4.cuh"

// clang-format off
// this has to go under tk_ops_group_group
#include "dist/tma.cuh"
#include "memory/tk_ops_group_util_util.cuh"
// clang-format on

using namespace kittens;

namespace gemm_rs_blackwell_nvfp4 {
namespace {
// Block-scaled (kind::mxf4nvf4, scale_vec::4X) ABt MMAs over one pipeline stage:
// RED_BLOCK/64 K=64 instructions, scales read from TMEM (sa, sb).
template <int NUM_CTA, int ACC, typename D, typename A, typename B, typename SA, typename SB>
__device__ __forceinline__ void mma_ABt_scaled_ncta(
    D& d, const A& a, const B& b, const SA& sa, const SB& sb, semaphore& sem) {
    kittens::mma<transpose::N, transpose::T, D, A, B, SA, SB, ACC, NUM_CTA>(d, a, b, sa, sb, sem);
}

template <int TILE_ROWS, int TILE_COLS, int STORES_PER_BATCH, bool CHECK_ROWS>
__device__ __forceinline__ void reduce_scatter_tile(const comm::bf16* multicast_tile,
                                                    comm::bf16* local_tile,
                                                    size_t row_stride,
                                                    int lane,
                                                    const int rows_remaining) {
    constexpr int ELEMENTS_PER_STORE = 128 / 8 / sizeof(comm::bf16);
    constexpr int LANES_PER_ROW = TILE_COLS / ELEMENTS_PER_STORE;
    constexpr int ROWS_PER_STORE = 32 / LANES_PER_ROW;
    constexpr int ROWS_PER_BATCH = STORES_PER_BATCH * ROWS_PER_STORE;
    // A partial batch would reduce and store rows past the end of the tile.
    static_assert(TILE_ROWS % ROWS_PER_BATCH == 0, "TILE_ROWS must be a whole number of batches");

    const int lane_col = (lane % LANES_PER_ROW) * ELEMENTS_PER_STORE;
    const int lane_row = lane / LANES_PER_ROW;

    for (int batch_row = 0; batch_row < TILE_ROWS; batch_row += ROWS_PER_BATCH) {
        uint32_t reduced[STORES_PER_BATCH][4];

#pragma unroll
        for (int store_idx = 0; store_idx < STORES_PER_BATCH; ++store_idx) {
            const int row = batch_row + store_idx * ROWS_PER_STORE + lane_row;
            if constexpr (CHECK_ROWS) {
                if (row < rows_remaining) {
                    const comm::bf16* src = multicast_tile + size_t(row) * row_stride + lane_col;
                    reduce_load_16B_no_clobber(reduced[store_idx], src);
                }
            } else {
                const comm::bf16* src = multicast_tile + size_t(row) * row_stride + lane_col;
                reduce_load_16B_no_clobber(reduced[store_idx], src);
            }
        }

#pragma unroll
        for (int store_idx = 0; store_idx < STORES_PER_BATCH; ++store_idx) {
            const int row = batch_row + store_idx * ROWS_PER_STORE + lane_row;
            if constexpr (CHECK_ROWS) {
                if (row < rows_remaining) {
                    comm::bf16* dst = local_tile + size_t(row) * row_stride + lane_col;
                    store_16B(dst, reduced[store_idx]);
                }
            } else {
                comm::bf16* dst = local_tile + size_t(row) * row_stride + lane_col;
                store_16B(dst, reduced[store_idx]);
            }
        }
    }
}

template <int SUPERGROUP_WIDTH>
__device__ __forceinline__ std::tuple<int, int> calculate_tile_idx(int num_rows,
                                                                   int num_cols,
                                                                   int tile_idx) {
    static_assert(SUPERGROUP_WIDTH > 0, "SUPERGROUP_SIZE must be greater than 0");
    const int supergroup_numel = num_rows * SUPERGROUP_WIDTH;
    const int supergroup_idx = tile_idx / supergroup_numel;
    const int supersection_cols = (num_cols / SUPERGROUP_WIDTH) * SUPERGROUP_WIDTH;
    const int supersection_numel = num_rows * supersection_cols;
    const int finalsection_cols = num_cols - supersection_cols;
    int row_idx, col_idx;
    if (tile_idx < supersection_numel) {
        row_idx = (tile_idx % supergroup_numel) / SUPERGROUP_WIDTH;
        col_idx = supergroup_idx * SUPERGROUP_WIDTH + tile_idx % SUPERGROUP_WIDTH;
    } else {
        const int remainder_task_id = tile_idx - supersection_numel;
        row_idx = remainder_task_id / finalsection_cols;
        col_idx = supersection_cols + remainder_task_id % finalsection_cols;
    }
    return {(supergroup_idx & 1) ? num_rows - row_idx - 1 : row_idx, col_idx};
}

__host__ __device__ __forceinline__ bool epoch_reached(uint32_t observed, uint32_t expected) {
    return int32_t(observed - expected) >= 0;
}

}  // namespace

template <int _SCHEDULER_SWIZZLE_SIZE,
          int _SIGNALS_PER_TILE,
          int _RS_STRIP_ROWS,
          int _CONSUMER_WARPS>
__device__ __forceinline__ void gemm_rs_blackwell(const fused_globals<_SCHEDULER_SWIZZLE_SIZE,
                                                                      _SIGNALS_PER_TILE,
                                                                      _RS_STRIP_ROWS,
                                                                      _CONSUMER_WARPS>& G) {
    using fg =
        fused_globals<_SCHEDULER_SWIZZLE_SIZE, _SIGNALS_PER_TILE, _RS_STRIP_ROWS, _CONSUMER_WARPS>;

    const int cta_rank = cluster_ctarank();
    const int warp_id = warpid();
    const int warpgroup_id = warpgroupid();

    if (warp_id == 0 && elect_warp_leader()) {
        G.A.template prefetch_tma<typename fg::A_tile>();
        G.B.template prefetch_tma<typename fg::B_tile>();
        G.C[G.dev_idx].template prefetch_tma<typename fg::C_tile>();
    }

    auto cluster_idx_fn = []() { return int(blockIdx.x) / fg::NUM_CLUSTERS; };
    constexpr int num_clusters = fg::NUM_BLOCKS / fg::NUM_CLUSTERS;

    const int tile_rows_per_device = ((G.A.rows() + fg::ROW_BLOCK - 1) / fg::ROW_BLOCK) *
        fg::CONSUMER_WARPS;  // include the padding that each device needs
    const int cta_tile_rows_per_device = tile_rows_per_device / fg::CONSUMER_WARPS;
    // Scheduler bounds are derived from G inside each role rather than held across the
    // role branches, where ptxas spills them.
    auto num_tile_rows_per_cluster_fn = [&]() {
        return fg::NUM_DEVICES * ((G.A.rows() + fg::ROW_BLOCK - 1) / fg::ROW_BLOCK) /
            fg::NUM_CLUSTERS;
    };

    const int num_tile_cols = G.N / G.COL_BLOCK;

    auto total_num_tiles_fn = [&]() {
        return num_tile_rows_per_cluster_fn() * (G.N / fg::COL_BLOCK);
    };

    extern __shared__ int __shm[];
    tma_swizzle_allocator smem_allocator((int*)&__shm[0]);

    typename fg::pipeline_inputs(&inputs_smem)[fg::PRODUCER_CONSUMER_PIPELINE_STAGES] =
        smem_allocator
            .allocate<typename fg::pipeline_inputs, fg::PRODUCER_CONSUMER_PIPELINE_STAGES>();
    typename fg::C_tile(&C_smem)[fg::EPILOGUE_PIPELINE_STAGES] =
        smem_allocator.allocate<typename fg::C_tile, fg::EPILOGUE_PIPELINE_STAGES>();

    __shared__ semaphore mma_finish[fg::PRODUCER_CONSUMER_PIPELINE_STAGES];
    __shared__ semaphore tma_load[fg::PRODUCER_CONSUMER_PIPELINE_STAGES];

    __shared__ semaphore epilogue_ready[fg::NUM_TMEM_SLOTS];
    __shared__ semaphore epilogue_tmem_finished[fg::NUM_TMEM_SLOTS];

    // Epilogue -> signal warp: a tile's stores have drained and it may be published.
    __shared__ semaphore signal_full[fg::SIGNAL_PIPELINE_STAGES];
    __shared__ semaphore signal_empty[fg::SIGNAL_PIPELINE_STAGES];

    __shared__ semaphore tmem_allocated;
    __shared__ semaphore tmem_finished;

    __shared__ uint32_t tmem_addr;
    tensor_allocator<1, fg::NUM_CLUSTERS> tm_alloc{};

    uint32_t phasebits = fg::PHASE_BITS_INIT;

    if (warp_id == 0 && elect_warp_leader()) {
#pragma unroll
        for (int i = 0; i < fg::PRODUCER_CONSUMER_PIPELINE_STAGES; i++) {
            init_semaphore(mma_finish[i], fg::CONSUMER_WARPS);
            init_semaphore(tma_load[i], fg::NUM_CLUSTERS);
        }

#pragma unroll
        for (int i = 0; i < fg::NUM_TMEM_SLOTS; i++) {
            init_semaphore(epilogue_ready[i], 1);
            init_semaphore(epilogue_tmem_finished[i], WARPGROUP_WARPS * fg::NUM_CLUSTERS);
        }

#pragma unroll
        for (int i = 0; i < fg::SIGNAL_PIPELINE_STAGES; i++) {
            init_semaphore(signal_full[i], 1);
            init_semaphore(signal_empty[i], 1);
        }

        init_semaphore(tmem_allocated, 1);
        init_semaphore(tmem_finished, fg::NUM_CLUSTERS);
    }

    // flush to ensure the mbarriers are visible
    everyone::tma::cluster::arrive_aligned();

    auto load = [&](int tile_row_idx, int tile_col_idx, int& input_stage_id) {
        const int device_idx = tile_row_idx / tile_rows_per_device;
        const int device_row_idx = tile_row_idx % tile_rows_per_device;

        for (int iter_k = 0; iter_k < G.K / fg::RED_BLOCK; iter_k++) {
            typename fg::A_tile(&A_smem)[fg::CONSUMER_WARPS] = inputs_smem[input_stage_id].A;
            typename fg::B_tile& B_smem = inputs_smem[input_stage_id].B;
            wait(mma_finish[input_stage_id], (phasebits & 0b1));

            // Own A / B / A-scale slices, plus this CTA's B-scale atom multicast to both
            // CTAs (each delivery is credited to CTA 0's barrier).
            tma::cluster::expect_bytes(
                tma_load[input_stage_id],
                sizeof(typename fg::A_tile) * fg::CONSUMER_WARPS + sizeof(typename fg::B_tile) +
                    sizeof(typename fg::SC_tile) * (1 + fg::NUM_CLUSTERS),
                0);
            tma::cluster::load_async(B_smem,
                                     G.B,
                                     {tile_col_idx * fg::NUM_CLUSTERS + cta_rank, iter_k},
                                     tma_load[input_stage_id],
                                     (uint16_t)(1 << cta_rank),
                                     0);
            tma::cluster::load_async(inputs_smem[input_stage_id].B_sc[cta_rank],
                                     G.B_sc,
                                     {tile_col_idx * fg::NUM_CLUSTERS + cta_rank, iter_k, 0},
                                     tma_load[input_stage_id],
                                     (uint16_t)(0b11),
                                     0);
            tma::cluster::load_async(inputs_smem[input_stage_id].A_sc,
                                     G.A_sc,
                                     {device_idx, device_row_idx, iter_k, 0},
                                     tma_load[input_stage_id],
                                     (uint16_t)(1 << cta_rank),
                                     0);

#pragma unroll
            for (int c = 0; c < fg::CONSUMER_WARPS; c++) {
                tma::cluster::load_async(A_smem[c],
                                         G.A,
                                         {device_idx, device_row_idx + c, iter_k},
                                         tma_load[input_stage_id],
                                         (uint16_t)(1 << cta_rank),
                                         0);
            }

            input_stage_id = (input_stage_id + 1) % fg::PRODUCER_CONSUMER_PIPELINE_STAGES;
            if (input_stage_id == 0) {
                phasebits ^= 0b1;
            }
        }
    };

    // Built from the published base rather than kept in an array: with two TMEM
    // stages, indexing an array by the runtime stage puts it on the stack.
    auto tmem_slot = [&](int consumer_id, int stage) {
        return tm_alloc.template allocate<typename fg::C_tt_tile>(
            (consumer_id * fg::TMEM_PIPELINE_STAGES + stage) * fg::COL_BLOCK);
    };

    // Scale-factor ring in TMEM, one slot per smem pipeline stage (see fused_globals).
    // (allocate() takes raw TMEM columns; an fp8 scale tile packs 4 per column.)
    auto a_sc_tmem = [&](int stage) {
        return tm_alloc.template allocate<full_tt_fp8e4m3<16 * fg::MMA_PER_STAGE>>(
            fg::A_SC_TMEM_COL + stage * 4 * fg::MMA_PER_STAGE);
    };
    auto b_sc_tmem = [&](int stage) {
        return tm_alloc.template allocate<full_tt_fp8e4m3<32 * fg::MMA_PER_STAGE>>(
            fg::B_SC_TMEM_COL + stage * 8 * fg::MMA_PER_STAGE);
    };

    // smem scale atoms -> TMEM (tcgen05.cp, both CTAs), issued in order before the MMAs
    // that read them, so no extra fence is needed.
    auto stage_scales = [&](int stage) {
        auto a_sc = a_sc_tmem(stage);
        auto b_sc = b_sc_tmem(stage);
#pragma unroll
        for (int ii = 0; ii < fg::MMA_PER_STAGE; ii++) {
            auto& a_atom = *reinterpret_cast<typename fg::SC_atom*>(
                reinterpret_cast<uint64_t>(&inputs_smem[stage].A_sc.data[0]) + nvfp4::SF_ATOM_BYTES * ii);
            auto a_dst = a_sc.template subtile<full_tt_fp8e4m3<16>>(ii * 16);
            load_mxnv_scale_async2(a_dst, a_atom);
#pragma unroll
            for (int j = 0; j < fg::B_SC_ATOMS; j++) {
                auto& b_atom = *reinterpret_cast<typename fg::SC_atom*>(
                    reinterpret_cast<uint64_t>(&inputs_smem[stage].B_sc[j].data[0]) +
                    nvfp4::SF_ATOM_BYTES * ii);
                auto b_dst =
                    b_sc.template subtile<full_tt_fp8e4m3<16>>(ii * fg::B_SC_ATOMS * 16 + j * 16);
                load_mxnv_scale_async2(b_dst, b_atom);
            }
        }
    };

    auto consume = [&](int& input_stage_id, int& epilogue_stage_id, const int consumer_id) {
        const int consumer_semaphore_idx = consumer_id + 2;
        // One handoff barrier pair per TMEM slot; the phase bit flips once per lap.
        const int tmem_slot_idx = consumer_id * fg::TMEM_PIPELINE_STAGES + epilogue_stage_id;
        wait(epilogue_tmem_finished[tmem_slot_idx], (phasebits >> consumer_semaphore_idx) & 0b1);
        auto accumulator = tmem_slot(consumer_id, epilogue_stage_id);

        for (int iter_k = 0; iter_k < G.K / fg::RED_BLOCK; iter_k++) {
            typename fg::A_tile& A_smem = inputs_smem[input_stage_id].A[consumer_id];
            typename fg::B_tile& B_smem = inputs_smem[input_stage_id].B;
            wait(tma_load[input_stage_id], (phasebits >> 1) & 0b1);
            stage_scales(input_stage_id);
            if (iter_k == 0) {
                mma_ABt_scaled_ncta<fg::NUM_CLUSTERS, 0>(accumulator, A_smem, B_smem,
                                                         a_sc_tmem(input_stage_id),
                                                         b_sc_tmem(input_stage_id),
                                                         mma_finish[input_stage_id]);
            } else {
                mma_ABt_scaled_ncta<fg::NUM_CLUSTERS, 1>(accumulator, A_smem, B_smem,
                                                         a_sc_tmem(input_stage_id),
                                                         b_sc_tmem(input_stage_id),
                                                         mma_finish[input_stage_id]);
            }

            input_stage_id = (input_stage_id + 1) % fg::PRODUCER_CONSUMER_PIPELINE_STAGES;
            if (input_stage_id == 0) {
                phasebits ^= (1 << 1);
            }
        }

        kittens::detail::tcgen05::commit<fg::NUM_CLUSTERS>(epilogue_ready[tmem_slot_idx]);
        epilogue_stage_id = (epilogue_stage_id + 1) % fg::TMEM_PIPELINE_STAGES;

        if (epilogue_stage_id == 0) {
            phasebits ^= (1 << consumer_semaphore_idx);
        }
    };

    auto epilogue = [&](int tile_row_idx,
                        int tile_col_idx,
                        const int consumer_id,
                        int& epilogue_stage_id,
                        int& epilogue_smem_idx,
                        bool is_last_tile,
                        int& signal_stage,
                        int& signal_phase) {
        constexpr int C_CHUNK_COLS = fg::COL_BLOCK / fg::C_TILE_DIVISOR;
        // Unlike the BF16 epilogue, chunks are drained, scaled and stored one at a time
        // (fp32 staged 16 columns at a time): holding all four bf16 chunks plus the fp32
        // staging spills at the 168-register budget. With a single TMEM accumulator the
        // MMA warp waits for the whole drain either way.
        rt_bf<fg::A_tile::rows / WARPGROUP_WARPS, C_CHUNK_COLS> c_reg;
        constexpr int ACC_SUB_COLS = 16;
        rt_fl<fg::A_tile::rows / WARPGROUP_WARPS, ACC_SUB_COLS> c_acc;

        const int epilogue_semaphore_idx = consumer_id + 4;

        // This consumer closes a signal region's rows; its chunks close the columns.
        const bool closes_region_rows = (consumer_id + 1) % fg::CONSUMERS_PER_SIGNAL == 0;

        // Drain, then hand the region to the signal warp. The drain is what makes the
        // region visible, so each region adds one.
        auto publish_region = [&](int region_col) {
            dist::tma::store_async_wait();
            // Only the elected thread issued and drained the TMA stores, so it alone
            // hands the region off.
            if (warp_id == 0 && elect_warp_leader()) {
                wait(signal_empty[signal_stage], signal_phase);
                arrive(signal_full[signal_stage]);
            }
            signal_stage = (signal_stage + 1) % fg::SIGNAL_PIPELINE_STAGES;
            if (signal_stage == 0) {
                signal_phase ^= 1;
            }
        };

        // Split once per tile, before waiting on the MMA: computed inside the elected
        // store branch, the division was repeated per chunk and delayed every TMA store.
        const int device_idx = tile_row_idx / tile_rows_per_device;
        const int device_row_idx = tile_row_idx % tile_rows_per_device;

        const int tmem_slot_idx = consumer_id * fg::TMEM_PIPELINE_STAGES + epilogue_stage_id;
        wait(epilogue_ready[tmem_slot_idx], (phasebits >> epilogue_semaphore_idx) & 0b1);

        // NVFP4 decode: the tensor core accumulated sum(a*sa * b*sb); multiply by the two
        // per-tensor decode scales before rounding to BF16.
        const float alpha = __ldg(G.A_dec) * __ldg(G.B_dec);
#pragma unroll
        for (int i = 0; i < fg::C_TILE_DIVISOR; i++) {
#pragma unroll
            for (int w = 0; w < C_CHUNK_COLS / ACC_SUB_COLS; w++) {
                warpgroup::load_async(
                    c_acc,
                    tmem_slot(consumer_id, epilogue_stage_id)
                        .template subtile<tt<float, fg::A_tile::rows, ACC_SUB_COLS>>(
                            i * C_CHUNK_COLS + w * ACC_SUB_COLS));
                tensor_load_wait();
#pragma unroll
                for (int h = 0; h < c_acc.height; h++) {
#pragma unroll
                    for (int k = 0; k < c_acc.tiles[h][0].packed_per_thread; k++) {
                        const float2 v = c_acc.tiles[h][0].data[k];
                        c_reg.tiles[h][w].data[k] =
                            __floats2bfloat162_rn(v.x * alpha, v.y * alpha);
                    }
                }
            }

            if (i == fg::C_TILE_DIVISOR - 1) {
                if (elect_warp_leader()) {
                    tma::cluster::arrive(epilogue_tmem_finished[tmem_slot_idx], 0);
                }
                if (is_last_tile && consumer_id == 0) {
                    warpgroup::sync(1);
                    pdl::arrive();
                }
            }

            // need to know that there is at least 1 slot of smem in C tile that is free
            dist::tma::store_async_read_wait<fg::EPILOGUE_PIPELINE_STAGES - 1>();
            warpgroup::sync(1);
            // this already does the swizzle inside it
            warpgroup::store(C_smem[epilogue_smem_idx], c_reg);
            warpgroup::sync(1);

            if (warp_id == 0 && elect_warp_leader()) {
                dist::tma::store_async(
                    G.C[G.dev_idx],
                    C_smem[epilogue_smem_idx],
                    {device_idx, device_row_idx, tile_col_idx * fg::C_TILE_DIVISOR + i});
            }

            epilogue_smem_idx = (epilogue_smem_idx + 1) % fg::EPILOGUE_PIPELINE_STAGES;

            // Column regions before the last are published mid-loop, as soon as their
            // chunks are stored; the last is published below, once all stores are issued.
            if (closes_region_rows && (i + 1) % fg::C_CHUNKS_PER_SIGNAL == 0 &&
                i + 1 < fg::C_TILE_DIVISOR) {
                publish_region((i + 1) / fg::C_CHUNKS_PER_SIGNAL - 1);
            }
        }
        if (closes_region_rows) {
            publish_region(fg::SIGNAL_COL_SPLITS - 1);
        }

        epilogue_stage_id = (epilogue_stage_id + 1) % fg::TMEM_PIPELINE_STAGES;
        if (epilogue_stage_id == 0) {
            phasebits ^= (0b1 << epilogue_semaphore_idx);
        }
    };

    if (warpgroup_id == fg::MAINLOOP_WARPGROUP) {
        warpgroup::decrease_registers<fg::MAINLOOP_REGISTERS>();

        if (warp_id == fg::PRODUCER_WARP_ID) {
            pdl::wait();
            everyone::tma::cluster::wait();

            if (elect_warp_leader()) {
                int input_stage_id = 0;
                const int cluster_idx = cluster_idx_fn();
                const int num_tile_rows_per_cluster = num_tile_rows_per_cluster_fn();
                const int total_num_tiles = total_num_tiles_fn();
                for (int i = cluster_idx; i < total_num_tiles; i += num_clusters) {
                    auto [tile_row_idx, tile_col_idx] =
                        calculate_tile_idx<fg::SCHEDULER_SWIZZLE_SIZE>(
                            num_tile_rows_per_cluster, num_tile_cols, i);
                    load(tile_row_idx * fg::NUM_CLUSTERS * fg::CONSUMER_WARPS +
                             cta_rank * fg::CONSUMER_WARPS,
                         tile_col_idx,
                         input_stage_id);
                }
            }

            pdl::arrive();
        } else if (warp_id >= fg::FIRST_CONSUMER_WARP_ID &&
                   warp_id < fg::FIRST_CONSUMER_WARP_ID + fg::CONSUMER_WARPS) {
            pdl::wait();
            everyone::tma::cluster::wait();

            // The two-CTA allocation requires a complete warp in each CTA,
            // before restricting MMA issue to the leader in CTA 0.
            if (warp_id == fg::FIRST_CONSUMER_WARP_ID) {
                tm_alloc.provision(tmem_addr);
                if (elect_warp_leader()) {
                    arrive(tmem_allocated);
                }
            } else {
                wait(tmem_allocated, 0);
            }
            tm_alloc.set_addr(tmem_addr);

            if (cta_rank == 0 && elect_warp_leader()) {
                int input_stage_id = 0;
                int epilogue_stage_id = 0;
                const int consumer_id = warp_id - fg::FIRST_CONSUMER_WARP_ID;

                const int cluster_idx = cluster_idx_fn();
                const int total_num_tiles = total_num_tiles_fn();
                for (int i = cluster_idx; i < total_num_tiles; i += num_clusters) {
                    consume(input_stage_id, epilogue_stage_id, consumer_id);
                }
            }

            pdl::arrive();
        } else if (warp_id == fg::SIGNAL_WARP_ID) {
            everyone::tma::cluster::wait();

            // Walks the epilogue's tile sequence and publishes each tile once its
            // stores drain. The release fence before the red waits on this SM's
            // outstanding traffic, which is why it is kept off the epilogue.
            if (elect_warp_leader()) {
                int signal_stage = 0;
                int signal_phase = 0;
                const int cluster_idx = cluster_idx_fn();
                const int num_tile_rows_per_cluster = num_tile_rows_per_cluster_fn();
                const int total_num_tiles = total_num_tiles_fn();
                for (int tile_id = cluster_idx; tile_id < total_num_tiles;
                     tile_id += num_clusters) {
                    auto [tile_row_idx, tile_col_idx] =
                        calculate_tile_idx<fg::SCHEDULER_SWIZZLE_SIZE>(
                            num_tile_rows_per_cluster, num_tile_cols, tile_id);
                    // Split once per tile, before waiting on the epilogue, so the
                    // division stays off the path from drained stores to the signal.
                    const int cta_tile_row = tile_row_idx * fg::NUM_CLUSTERS + cta_rank;
                    const int device_to_signal = cta_tile_row / cta_tile_rows_per_device;
                    const int local_tile_row = cta_tile_row % cta_tile_rows_per_device;
#pragma unroll
                    for (int s = 0; s < fg::SIGNALS_PER_TILE; s++) {
                        wait(signal_full[signal_stage], signal_phase);
                        comm::atomic_u32::fence_acq_rel_gpu();

                        comm::atomic_u32::relaxed_add_gpu(
                            G.C_barrier[device_to_signal].raw_ptr +
                                fg::ready_idx(local_tile_row, tile_col_idx, num_tile_cols, s),
                            1);
                        arrive(signal_empty[signal_stage]);

                        signal_stage = (signal_stage + 1) % fg::SIGNAL_PIPELINE_STAGES;
                        if (signal_stage == 0) {
                            signal_phase ^= 1;
                        }
                    }
                }
            }
        }
    } else if (warpgroup_id == fg::RS_WARPGROUP) {
        warpgroup::decrease_registers<fg::RS_REGISTERS>();
        const int lane = laneid();

        pdl::wait();
        everyone::tma::cluster::wait();

        constexpr uint32_t ready_count = uint32_t(fg::NUM_DEVICES);

        const int rs_warp = warp_id - fg::FIRST_RS_WARP_ID;
        for (int unit_idx = blockIdx.x + rs_warp * fg::NUM_BLOCKS;
             unit_idx < cta_tile_rows_per_device * num_tile_cols * fg::RS_STRIPS_PER_TILE;
             unit_idx += fg::NUM_BLOCKS * fg::REDUCE_SCATTER_WARPS) {
            // split the tile into (tile, strip)
            const int strip_idx = unit_idx % fg::RS_STRIPS_PER_TILE;

            // split the tile into (tile, region, strip_row, strip_col)
            const int region =
                strip_idx / fg::RS_STRIPS_PER_SIGNAL;  // each region is a RS::ROW x RS::COL chunk
            const int strip_row = (region / fg::SIGNAL_COL_SPLITS) * fg::SIGNAL_ROWS +
                (strip_idx % fg::RS_STRIPS_PER_SIGNAL) * fg::RS_M_STRIP_SIZE;
            const int strip_col = (region % fg::SIGNAL_COL_SPLITS) * fg::SIGNAL_COLS;

            // Walk this device's tiles in the GEMM's rasterization
            const auto [local_tile_row, tile_col] = calculate_tile_idx<fg::SCHEDULER_SWIZZLE_SIZE>(
                cta_tile_rows_per_device, num_tile_cols, unit_idx / fg::RS_STRIPS_PER_TILE);

            // These match the coordinates used by the epilogue's signal.
            if (elect_warp_leader()) {
                // Seeing the region's counter complete also proves all of its adds
                // have landed, which the exit barrier's reset relies on.
                const auto* ready_counter = G.C_barrier[G.dev_idx].raw_ptr +
                    fg::ready_idx(local_tile_row, tile_col, num_tile_cols, region);
                while (comm::atomic_u32::acquire_load_gpu(ready_counter) < ready_count) {
                    __nanosleep(16);
                }
            }
            __syncwarp();

            const int local_row = local_tile_row * fg::ROW_BLOCK + strip_row;
            const int tile_col_start = tile_col * fg::COL_BLOCK + strip_col;
            const comm::bf16* mc_strip = G.C.mc_ptr_at({G.dev_idx, local_row, tile_col_start});
            comm::bf16* local_strip = &G.C[G.dev_idx][{G.dev_idx, local_row, tile_col_start}];
            const size_t row_stride = G.C[G.dev_idx].cols();
            const int rows_remaining = G.A.rows() - local_row;

            // The check version adds 1-2% of overhead to the speed of this kernel, so we want to
            // avoid it as much as possible
            if (rows_remaining < fg::RS_M_STRIP_SIZE) {
                // Cold tail strip: a smaller batch keeps its hoisted per-row addresses from
                // holding registers across the loop, which made the full path spill.
                constexpr int TAIL_STORES_PER_BATCH =
                    fg::RS_STORES_PER_BATCH < 4 ? fg::RS_STORES_PER_BATCH : 4;
                reduce_scatter_tile<fg::RS_M_STRIP_SIZE, fg::RS_COLS, TAIL_STORES_PER_BATCH, true>(
                    mc_strip, local_strip, row_stride, lane, rows_remaining);
            } else {
                reduce_scatter_tile<fg::RS_M_STRIP_SIZE,
                                    fg::RS_COLS,
                                    fg::RS_STORES_PER_BATCH,
                                    false>(mc_strip, local_strip, row_stride, lane, rows_remaining);
            }
        }

        pdl::arrive();
    } else {
        warpgroup::increase_registers<fg::EPILOGUE_REGISTERS>();

        int epilogue_stage_id[fg::CONSUMER_WARPS] = {};
        int epilogue_smem_idx = 0;
        int signal_stage = 0;
        // Fresh mbarriers complete the phase before parity 0, so the first lap
        // of signal_empty passes without waiting.
        int signal_phase = 1;

        everyone::tma::cluster::wait();
        wait(tmem_allocated, 0);
        // Tile views and the eventual deallocation use the published base.
        tm_alloc.set_addr(tmem_addr);

        const int cluster_idx = cluster_idx_fn();
        const int num_tile_rows_per_cluster = num_tile_rows_per_cluster_fn();
        const int total_num_tiles = total_num_tiles_fn();
        for (int tile_id = cluster_idx; tile_id < total_num_tiles; tile_id += num_clusters) {
            auto [tile_row_idx, tile_col_idx] = calculate_tile_idx<fg::SCHEDULER_SWIZZLE_SIZE>(
                num_tile_rows_per_cluster, num_tile_cols, tile_id);

            // The signal warp derives the same row from tile_id; keep the two in step.
            const int cluster_level_tile_id = tile_row_idx * fg::NUM_CLUSTERS * fg::CONSUMER_WARPS +
                cta_rank * fg::CONSUMER_WARPS;
#pragma unroll
            for (int c = 0; c < fg::CONSUMER_WARPS; c++) {
                const int warp_level_tile_id = cluster_level_tile_id + c;
                epilogue(warp_level_tile_id,
                         tile_col_idx,
                         c,
                         epilogue_stage_id[c],
                         epilogue_smem_idx,
                         tile_id + num_clusters >= total_num_tiles,
                         signal_stage,
                         signal_phase);
            }
        }

        tensor_before_thread_sync();
        group<fg::EPILOGUE_WARPS>::sync(1);

        if (group<fg::EPILOGUE_WARPS>::warpid() == 0) {
            if (elect_warp_leader()) {
#pragma unroll
                for (int peer = 0; peer < fg::NUM_CLUSTERS; peer++) {
                    tma::cluster::arrive(tmem_finished, peer);
                }
            }
            // Only reach here if we finish with our tmem. Other party as well
            wait(tmem_finished, 0);
            tm_alloc.deprovision();
        }
    }

    uint32_t* block_completion_counter = G.completion_epochs[G.dev_idx].raw_ptr + 1;
    cuda::atomic_ref<uint32_t, cuda::thread_scope_device> ctr(*block_completion_counter);
    __shared__ int completion_counter;

    // Every role in this CTA has finished before it counts itself done.
    __syncthreads();
    if (warp_id == 0 && elect_warp_leader()) {
        completion_counter = ctr.fetch_add(1u, cuda::memory_order_acq_rel) + 1u;
    }
    // Publish the count to the whole CTA before anyone branches on it.
    __syncthreads();

    if (completion_counter == fg::NUM_BLOCKS) {
        auto* local_epoch = G.completion_epochs[G.dev_idx].raw_ptr;
        uint32_t completed_epoch = 0;
        if (laneid() == 0) {
            completed_epoch = comm::atomic_u32::acquire_load_gpu(local_epoch) + 1u;
        }
        // ensure that all threads read the same completed epoch before subsequent store
        completed_epoch = __shfl_sync(0xffffffff, completed_epoch, 0);

        // we choose to clear the buffer rather than increment an epoch so that
        // we are not bound to the same input length (so we can signal and poll different
        // lengths of the ready buffer)
        for (int i = threadIdx.x; i < fg::ready_numel(G.M, G.N); i += blockDim.x) {
            G.C_barrier[G.dev_idx].raw_ptr[i] = 0;
        }
        __syncthreads();

        if (warp_id == 0 && threadIdx.x == 0) {
            comm::atomic_u32::release_store_sys(local_epoch, completed_epoch);
        }

        for (int peer = threadIdx.x; peer < INTRA_NUM_DEVICES; peer += blockDim.x) {
            while (!epoch_reached(
                comm::atomic_u32::acquire_load_sys(G.completion_epochs[peer].raw_ptr),
                completed_epoch)) {
                __nanosleep(16);
            }
        }

        if (warp_id == 0) {
            if (elect_warp_leader()) {
                ctr.store(0, cuda::memory_order_relaxed);
            }
        }
    }
    __syncthreads();
}

template <int _SCHEDULER_SWIZZLE_SIZE,
          int _SIGNALS_PER_TILE,
          int _RS_STRIP_ROWS,
          int _CONSUMER_WARPS>
__global__ __cluster_dims__(
    fused_globals<_SCHEDULER_SWIZZLE_SIZE, _SIGNALS_PER_TILE, _RS_STRIP_ROWS, _CONSUMER_WARPS>::
        NUM_CLUSTERS,
    1,
    1)
    __launch_bounds__(
        fused_globals<_SCHEDULER_SWIZZLE_SIZE, _SIGNALS_PER_TILE, _RS_STRIP_ROWS, _CONSUMER_WARPS>::
            NUM_THREADS,
        1) void fused_kernel_stub(const __grid_constant__ fused_globals<_SCHEDULER_SWIZZLE_SIZE,
                                                                        _SIGNALS_PER_TILE,
                                                                        _RS_STRIP_ROWS,
                                                                        _CONSUMER_WARPS> G) {
    gemm_rs_blackwell<_SCHEDULER_SWIZZLE_SIZE, _SIGNALS_PER_TILE, _RS_STRIP_ROWS, _CONSUMER_WARPS>(
        G);
}

template <int _SCHEDULER_SWIZZLE_SIZE,
          int _SIGNALS_PER_TILE,
          int _RS_STRIP_ROWS,
          int _CONSUMER_WARPS>
inline void launch_gemm_rs_blackwell(const fused_globals<_SCHEDULER_SWIZZLE_SIZE,
                                                         _SIGNALS_PER_TILE,
                                                         _RS_STRIP_ROWS,
                                                         _CONSUMER_WARPS>& G) {
    cudaStream_t stream = G.stream;

#ifndef MKERNEL_COMPILE_WITHOUT_TORCH
    if (!G.stream) {
        stream = at::cuda::getCurrentCUDAStream().stream();
    }
#endif

    using fg =
        fused_globals<_SCHEDULER_SWIZZLE_SIZE, _SIGNALS_PER_TILE, _RS_STRIP_ROWS, _CONSUMER_WARPS>;
    constexpr int smem_size = fg::DYNAMIC_SHARED_MEMORY;
    constexpr int num_threads = fg::NUM_THREADS;
    constexpr int grid = fg::NUM_BLOCKS;

    auto this_kernel = fused_kernel_stub<_SCHEDULER_SWIZZLE_SIZE,
                                         _SIGNALS_PER_TILE,
                                         _RS_STRIP_ROWS,
                                         _CONSUMER_WARPS>;

    MKERNEL_CUDACHECK(
        cudaFuncSetAttribute(this_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_size));

    cudaLaunchAttribute pdl_attr = {};
    pdl_attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    pdl_attr.val.programmaticStreamSerializationAllowed = 1;

    cudaLaunchConfig_t launch_config = {};
    launch_config.gridDim = grid;
    launch_config.blockDim = num_threads;
    launch_config.dynamicSmemBytes = smem_size;
    launch_config.stream = stream;
    launch_config.attrs = &pdl_attr;
    launch_config.numAttrs = 1;

    MKERNEL_CUDACHECK(cudaLaunchKernelEx(&launch_config, this_kernel, G));
    MKERNEL_CUDACHECK(cudaGetLastError());
}
#ifndef MKERNEL_COMPILE_WITHOUT_TORCH
inline void prepare(at::Tensor& A,
                    at::Tensor& B,
                    dist::ParallelBuffer& C,
                    dist::ParallelBuffer& sync) {
    // Shape checks on A, B and C run at launch, when the config is known.
    TORCH_CHECK(
        sync.data_.element_size() == sizeof(uint32_t) && sync.data_.numel() == SYNC_BUFFER_WORDS,
        "sync must be an int32 buffer of shape gemm_rs_blackwell_sync_shape");
    MKERNEL_CUDACHECK(cudaMemsetAsync(
        sync.data_.data_ptr(), 0, sync.data_.nbytes(), at::cuda::getCurrentCUDAStream().stream()));
}
#endif  // MKERNEL_COMPILE_WITHOUT_TORCH

// NOTE: assume that M is rounded up to the nearest multple of 8
template <typename LocalTensor, typename DistributedTensor, typename ReadyTensor>
inline void launch(LocalTensor& A,
                   LocalTensor& A_sc,
                   LocalTensor& A_dec,
                   LocalTensor& B,
                   LocalTensor& B_sc,
                   LocalTensor& B_dec,
                   DistributedTensor& C,
                   ReadyTensor& sync,
                   const int M,
                   const int N,
                   const int K,
                   const int dev_idx,
                   cudaStream_t stream = nullptr) {
#ifndef MKERNEL_COMPILE_WITHOUT_TORCH
    if (!stream) {
        stream = at::cuda::getCurrentCUDAStream().stream();
    }
#endif
    // Same per-M choices as the BF16 kernel (all of which already use one MMA warp).
    // TODO(B300): retune once measured; the NVFP4 mainloop is ~4x shorter per K, so the
    // RS strip size / signal granularity balance moves toward finer strips.
    if (M <= 4096) {
        auto globals = gemm_rs_blackwell_nvfp4_make_globals<2, 2, 32, 1>(
            A, A_sc, A_dec, B, B_sc, B_dec, C, sync, dev_idx, M, N, K, stream);
        launch_gemm_rs_blackwell(globals);
    } else if (M <= 16384) {
        auto globals = gemm_rs_blackwell_nvfp4_make_globals<1, 2, 16, 1>(
            A, A_sc, A_dec, B, B_sc, B_dec, C, sync, dev_idx, M, N, K, stream);
        launch_gemm_rs_blackwell(globals);
    } else if (M <= 32768) {
        auto globals = gemm_rs_blackwell_nvfp4_make_globals<2, 2, 16, 1>(
            A, A_sc, A_dec, B, B_sc, B_dec, C, sync, dev_idx, M, N, K, stream);
        launch_gemm_rs_blackwell(globals);
    } else {
        std::fprintf(stderr, "gemm_rs_blackwell_nvfp4 is not tuned for M > 32768, got M=%d\n", M);
        std::abort();
    }
}
};  // namespace gemm_rs_blackwell_nvfp4

#ifndef MKERNEL_COMPILE_WITHOUT_TORCH
#include "operators/gemm_rs/gemm_rs_blackwell_nvfp4_session.cuh"
#endif
