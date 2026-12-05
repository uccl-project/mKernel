#include "memory/tk_ops_thread_mma_tcgen05.cuh"
#ifndef MKERNEL_COMPILE_WITHOUT_TORCH
#include <ATen/ATen.h>
#include <c10/cuda/CUDAGuard.h>

#include "dist/dbuf_buffer_bridge.cuh"
#endif

#include <cuda.h>
#include <cuda_bf16.h>

#include <cstdint>
#include <cstdio>
#include <tuple>

#include "comm/atomic_u32.cuh"
#include "comm/comm.cuh"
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
#include "operators/ag_gemm/ag_gemm_nvfp4.cuh"

// clang-format off
// this has to go under tk_ops_group_group
#include "dist/tma.cuh"
#include "memory/tk_ops_group_util_util.cuh"
// clang-format on

using namespace kittens;

namespace ag_gemm_nvfp4 {

namespace {

struct ACopyPipelineState {
    cudaStream_t stream = nullptr;
    cudaEvent_t main_pre_event = nullptr;
    cudaEvent_t copy_completion = nullptr;
    bool initialized = false;
};

inline ACopyPipelineState& get_A_copy_state(int dev_idx) {
    static ACopyPipelineState states[INTRA_NUM_DEVICES];
    ACopyPipelineState& state = states[dev_idx];
    if (!state.initialized) {
        cudaStreamCaptureMode capture_mode = cudaStreamCaptureModeRelaxed;
        MKERNEL_CUDACHECK(cudaThreadExchangeStreamCaptureMode(&capture_mode));
        MKERNEL_CUDACHECK(cudaStreamCreateWithFlags(&state.stream, cudaStreamNonBlocking));
        MKERNEL_CUDACHECK(cudaEventCreateWithFlags(&state.main_pre_event, cudaEventDisableTiming));
        MKERNEL_CUDACHECK(cudaEventCreateWithFlags(&state.copy_completion, cudaEventDisableTiming));
        MKERNEL_CUDACHECK(cudaThreadExchangeStreamCaptureMode(&capture_mode));
        state.initialized = true;
    }
    return state;
}

// Block-scaled (kind::mxf4nvf4, scale_vec::4X) ABt MMAs over one pipeline stage:
// RED_BLOCK/64 K=64 instructions, scales read from TMEM (sa, sb).
template <int NUM_CTA, int ACC, typename D, typename A, typename B, typename SA, typename SB>
__device__ __forceinline__ void mma_ABt_scaled_ncta(
    D& d, const A& a, const B& b, const SA& sa, const SB& sb, semaphore& sem) {
    kittens::mma<transpose::N, transpose::T, D, A, B, SA, SB, ACC, NUM_CTA>(d, a, b, sa, sb, sem);
}

template <typename ST>
__device__ inline void store_async_3d(
    const CUtensorMap& map, const ST& src, int column, int row, int device) {
    uint64_t map_ptr = reinterpret_cast<uint64_t>(&map);
    uint32_t src_ptr = static_cast<uint32_t>(__cvta_generic_to_shared(&src));
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    asm volatile(
        "cp.async.bulk.tensor.3d.global.shared::cta.tile.bulk_group"
        " [%0, {%2, %3, %4}], [%1];"
        :
        : "l"(map_ptr), "r"(src_ptr), "r"(column), "r"(row), "r"(device)
        : "memory");
    kittens::tma::store_commit_group();
}

template <int SUPERGROUP_WIDTH>
__device__ __forceinline__ std::tuple<int, int> calculate_tile_idx(int num_rows,
                                                                   int num_cols,
                                                                   int tile_idx) {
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

}  // namespace

// Same entry barrier as the BF16 kernel (one per prepare/launch pair).
__global__ void prepare_epoch_barrier(A_ready_distributed_tensor ready, int dev_idx) {
    __shared__ uint32_t epoch;
    auto* local = ready[dev_idx].raw_ptr;
    if (threadIdx.x == 0) {
        epoch = comm::atomic_u32::acquire_load_gpu(local + EPOCH_SLOT) + 1u;
        comm::atomic_u32::release_store_sys(local + EPOCH_SLOT, epoch);
    }
    __syncthreads();
    for (int peer = threadIdx.x; peer < INTRA_NUM_DEVICES; peer += blockDim.x) {
        auto* flag = ready[peer].raw_ptr + EPOCH_SLOT;
        while (!epoch_reached(comm::atomic_u32::acquire_load_sys(flag), epoch)) {
            __nanosleep(16);
        }
    }
}

void prepare_ready(const A_ready_distributed_tensor& ready, int dev_idx, cudaStream_t stream) {
    prepare_epoch_barrier<<<1, 32, 0, stream>>>(ready, dev_idx);
    MKERNEL_CUDACHECK(cudaGetLastError());
}

template <AgStrategy STRATEGY, int SUPERGROUP_WIDTH>
__device__ __forceinline__ void ag_gemm_nvfp4_device(const fused_globals& G) {
    using fg = fused_globals;

    const uint32_t copy_epoch =
        comm::atomic_u32::acquire_load_gpu(G.A_copy_ready[G.dev_idx].raw_ptr + EPOCH_SLOT);
    const int cta_rank = cluster_ctarank();
    const int warp_id = warpid();
    const int warpgroup_id = warpgroupid();

    if (warp_id == 0 && elect_warp_leader()) {
        G.A[G.dev_idx].template prefetch_tma<typename fg::A_tile>();
        G.A_sc[G.dev_idx].template prefetch_tma<typename fg::SC_tile>();
        G.B.template prefetch_tma<typename fg::B_tile>();
        G.B_sc.template prefetch_tma<typename fg::SC_tile>();
        G.C.prefetch_tma();
    }

    const int cluster_idx = blockIdx.x / fg::NUM_CLUSTERS;
    const int row_tiles_per_device = (G.local_m + fg::ROW_BLOCK - 1) / fg::ROW_BLOCK;
    const int cluster_rows_per_device =
        (row_tiles_per_device + fg::NUM_CLUSTERS - 1) / fg::NUM_CLUSTERS;
    const int num_comp_clusters = fg::NUM_BLOCKS / fg::NUM_CLUSTERS;
    const int num_col_tiles = G.N / fg::COL_BLOCK;
    const int cluster_tiles_per_device = cluster_rows_per_device * num_col_tiles;
    const int total_num_tiles = cluster_tiles_per_device * fg::NUM_DEVICES;

    extern __shared__ int __shm[];
    tma_swizzle_allocator smem_allocator((int*)&__shm[0]);

    typename fg::pipeline_inputs(&inputs_smem)[fg::PRODUCER_CONSUMER_PIPELINE_STAGES] =
        smem_allocator.allocate<fg::pipeline_inputs, fg::PRODUCER_CONSUMER_PIPELINE_STAGES>();
    typename fg::C_tile(&C_smem)[fg::EPILOGUE_PIPELINE_STAGES] =
        smem_allocator.allocate<fg::C_tile, fg::EPILOGUE_PIPELINE_STAGES>();

    __shared__ semaphore tma_load[fg::PRODUCER_CONSUMER_PIPELINE_STAGES];
    __shared__ semaphore mma_finish[fg::PRODUCER_CONSUMER_PIPELINE_STAGES];
    __shared__ semaphore epilogue_ready;
    __shared__ semaphore epilogue_tmem_finished;
    __shared__ semaphore tmem_allocated;
    __shared__ semaphore tmem_finished;
    __shared__ uint32_t tmem_addr;
    tensor_allocator<1, fg::NUM_CLUSTERS> tm_alloc{};

    uint32_t phasebits = fg::PHASE_BITS_INIT;

    if (warp_id == 0 && elect_warp_leader()) {
#pragma unroll
        for (int i = 0; i < fg::PRODUCER_CONSUMER_PIPELINE_STAGES; i++) {
            init_semaphore(tma_load[i], 0, fg::NUM_CLUSTERS);
            init_semaphore(mma_finish[i], 0, fg::CONSUMER_WARPS);
        }
        init_semaphore(epilogue_ready, 0, 1);
        init_semaphore(epilogue_tmem_finished, WARPGROUP_WARPS * fg::NUM_CLUSTERS);
        init_semaphore(tmem_allocated, 1);
        init_semaphore(tmem_finished, fg::NUM_CTA);
    }

    everyone::tma::cluster::arrive_aligned();

    // ---------------------------------------------------------------- producer
    auto load = [&](int tile_row_idx, int tile_col_idx, int target_device, int& input_stage_id) {
        const int actual_target_device = (target_device + G.dev_idx) % fg::NUM_DEVICES;
        const bool is_local = actual_target_device == G.dev_idx;

        // The copy stream publishes the FP4 shard and the scale shard (with its decode
        // scale) before the epoch, so one flag covers all three.
        if (!is_local) {
            if constexpr (STRATEGY == AgStrategy::MULTICAST_PUSH) {
                while (!epoch_reached(comm::atomic_u32::acquire_load_sys(
                                          G.A_copy_ready[actual_target_device].raw_ptr),
                                      copy_epoch)) {
                    __nanosleep(16);
                }
            } else {
                while (!epoch_reached(comm::atomic_u32::acquire_load_gpu(
                                          G.A_copy_ready[G.dev_idx].raw_ptr + actual_target_device),
                                      copy_epoch)) {
                    __nanosleep(16);
                }
            }
        }

        for (int iter_k = 0; iter_k < G.K / fg::RED_BLOCK; iter_k++) {
            wait(mma_finish[input_stage_id], (phasebits >> 0 & 0b1));

            // Own A / B / A-scale slices, plus this CTA's B-scale atom multicast to both
            // CTAs (each delivery is credited to CTA 0's barrier).
            tma::cluster::expect_bytes(tma_load[input_stage_id],
                                       sizeof(typename fg::A_tile) + sizeof(typename fg::B_tile) +
                                           sizeof(typename fg::SC_tile) * (1 + fg::NUM_CLUSTERS),
                                       0);
            tma::cluster::load_async(inputs_smem[input_stage_id].B,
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
                                     G.A_sc[G.dev_idx],
                                     {actual_target_device, tile_row_idx, iter_k, 0},
                                     tma_load[input_stage_id],
                                     (uint16_t)(1 << cta_rank),
                                     0);
            tma::cluster::load_async(inputs_smem[input_stage_id].A[0],
                                     G.A[G.dev_idx],
                                     {actual_target_device, tile_row_idx, iter_k},
                                     tma_load[input_stage_id],
                                     (uint16_t)(1 << cta_rank),
                                     0);

            input_stage_id = (input_stage_id + 1) % fg::PRODUCER_CONSUMER_PIPELINE_STAGES;
            if (input_stage_id == 0) {
                phasebits ^= 0b1;
            }
        }
    };

    // ---------------------------------------------------------------- MMA
    auto accumulator_tmem = [&]() {
        return tm_alloc.template allocate<typename fg::C_tt_tile>(0);
    };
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
            auto& a_atom = *reinterpret_cast<typename fg::SC_atom*>(
                reinterpret_cast<uint64_t>(&inputs_smem[stage].A_sc.data[0]) +
                nvfp4::SF_ATOM_BYTES * ii);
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

    auto consume = [&](int& input_stage_id) {
        wait(epilogue_tmem_finished, (phasebits >> 2) & 0b1);
        auto accumulator = accumulator_tmem();
        for (int iter_k = 0; iter_k < G.K / fg::RED_BLOCK; iter_k++) {
            wait(tma_load[input_stage_id], (phasebits >> 1) & 0b1);
            stage_scales(input_stage_id);
            if (iter_k == 0) {
                mma_ABt_scaled_ncta<fg::NUM_CLUSTERS, 0>(accumulator,
                                                         inputs_smem[input_stage_id].A[0],
                                                         inputs_smem[input_stage_id].B,
                                                         a_sc_tmem(input_stage_id),
                                                         b_sc_tmem(input_stage_id),
                                                         mma_finish[input_stage_id]);
            } else {
                mma_ABt_scaled_ncta<fg::NUM_CLUSTERS, 1>(accumulator,
                                                         inputs_smem[input_stage_id].A[0],
                                                         inputs_smem[input_stage_id].B,
                                                         a_sc_tmem(input_stage_id),
                                                         b_sc_tmem(input_stage_id),
                                                         mma_finish[input_stage_id]);
            }
            input_stage_id = (input_stage_id + 1) % fg::PRODUCER_CONSUMER_PIPELINE_STAGES;
            if (input_stage_id == 0) {
                phasebits ^= (1 << 1);
            }
        }
        kittens::detail::tcgen05::commit<fg::NUM_CLUSTERS>(epilogue_ready);
        phasebits ^= (1 << 2);  // single TMEM stage: the phase flips every tile
    };

    // ---------------------------------------------------------------- epilogue
    auto epilogue = [&](int target_device,
                        int tile_row_idx,
                        int tile_col_idx,
                        int& epilogue_transfer_stage_id,
                        bool is_last_tile) {
        constexpr int C_CHUNK_COLS = fg::COL_BLOCK / fg::C_TILE_DIVISOR;
        constexpr int ACC_SUB_COLS = 16;
        // Drain / scale / store one 64-column chunk at a time (fp32 staged 16 columns at
        // a time): holding all four bf16 chunks plus the fp32 staging spills.
        rt_bf<fg::ROW_BLOCK / WARPGROUP_WARPS, C_CHUNK_COLS> c_reg;
        rt_fl<fg::ROW_BLOCK / WARPGROUP_WARPS, ACC_SUB_COLS> c_acc;

        wait(epilogue_ready, (phasebits >> 3) & 0b1);
        auto accumulator = accumulator_tmem();

        // Decode scale of the rank this row block came from: it sits in the extra row
        // block of that rank's scale shard (gathered together with the scales). Read it
        // only after epilogue_ready: the producer waits for the peer's ready flag before
        // it loads this tile, so before that the peer's shard may not have arrived.
        const uint8_t* sc_base = reinterpret_cast<const uint8_t*>(G.A_sc[G.dev_idx].raw_ptr);
        const float a_dec = __ldcg(reinterpret_cast<const float*>(
            sc_base + static_cast<size_t>(target_device) *
                          sc_shard_bytes(G.local_m, G.K) + G.sc_dec_offset));
        const float alpha = a_dec * __ldg(G.B_dec);

#pragma unroll
        for (int i = 0; i < fg::C_TILE_DIVISOR; i++) {
#pragma unroll
            for (int w = 0; w < C_CHUNK_COLS / ACC_SUB_COLS; w++) {
                warpgroup::load_async(
                    c_acc,
                    accumulator.template subtile<tt<float, fg::ROW_BLOCK, ACC_SUB_COLS>>(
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
                    tma::cluster::arrive(epilogue_tmem_finished, 0);
                }
                if (is_last_tile) {
                    warpgroup::sync(1);
                    pdl::arrive();
                }
            }

            dist::tma::store_async_read_wait<fg::EPILOGUE_PIPELINE_STAGES - 1>();
            warpgroup::sync(1);
            warpgroup::store(C_smem[epilogue_transfer_stage_id], c_reg);
            warpgroup::sync(1);

            if (warpgroup::laneid() == 0) {
                const int column = (tile_col_idx * fg::C_TILE_DIVISOR + i) * C_CHUNK_COLS;
                const int row = tile_row_idx * fg::ROW_BLOCK;
                store_async_3d(
                    G.C.map, C_smem[epilogue_transfer_stage_id], column, row, target_device);
            }
            epilogue_transfer_stage_id =
                (epilogue_transfer_stage_id + 1) % fg::EPILOGUE_PIPELINE_STAGES;
        }
        phasebits ^= (1 << 3);
    };

    if (warpgroup_id >= fg::EPILOGUE_WARPGROUPS) {
        if (warp_id == 4) {
            pdl::wait();
            everyone::tma::cluster::wait();
            if (elect_warp_leader()) {
                int input_stage_id = 0;
                for (int tile_id = cluster_idx; tile_id < total_num_tiles;
                     tile_id += num_comp_clusters) {
                    auto [local_row_id, tile_col_idx] = calculate_tile_idx<SUPERGROUP_WIDTH>(
                        cluster_rows_per_device, num_col_tiles, tile_id % cluster_tiles_per_device);
                    const int target_device = tile_id / cluster_tiles_per_device;
                    load(local_row_id * fg::NUM_CLUSTERS + cta_rank,
                         tile_col_idx,
                         target_device,
                         input_stage_id);
                }
            }
            pdl::arrive();
        } else if (warp_id == 5) {
            int input_stage_id = 0;
            pdl::wait();
            everyone::tma::cluster::wait();

            tm_alloc.provision(tmem_addr);
            if (elect_warp_leader()) {
                arrive(tmem_allocated);
            }
            tm_alloc.set_addr(tmem_addr);

            if (cta_rank == 0 && elect_warp_leader()) {
                for (int tile_id = cluster_idx; tile_id < total_num_tiles;
                     tile_id += num_comp_clusters) {
                    consume(input_stage_id);
                }
            }
            pdl::arrive();
        }
    } else {
        int epilogue_transfer_stage_id = 0;

        everyone::tma::cluster::wait();
        wait(tmem_allocated, 0);
        tm_alloc.set_addr(tmem_addr);

        for (int tile_id = cluster_idx; tile_id < total_num_tiles; tile_id += num_comp_clusters) {
            auto [local_row_id, tile_col_idx] = calculate_tile_idx<SUPERGROUP_WIDTH>(
                cluster_rows_per_device, num_col_tiles, tile_id % cluster_tiles_per_device);
            const int target_device =
                (tile_id / cluster_tiles_per_device + G.dev_idx) % fg::NUM_DEVICES;
            epilogue(target_device,
                     local_row_id * fg::NUM_CLUSTERS + cta_rank,
                     tile_col_idx,
                     epilogue_transfer_stage_id,
                     tile_id + num_comp_clusters >= total_num_tiles);
        }

        if (warpgroup::laneid() == 0) {
            dist::tma::store_async_wait();
        }

        tensor_before_thread_sync();
        group<fg::EPILOGUE_WARPS>::sync(1);

        if (group<fg::EPILOGUE_WARPS>::warpid() == 0) {
            if (elect_warp_leader()) {
#pragma unroll
                for (int peer = 0; peer < fg::NUM_CTA; peer++) {
                    tma::cluster::arrive(tmem_finished, peer);
                }
            }
            wait(tmem_finished, 0);
            tm_alloc.deprovision();
        }
    }
}

template <AgStrategy STRATEGY, int SUPERGROUP_WIDTH>
__global__ __cluster_dims__(fused_globals::NUM_CLUSTERS, 1, 1)
    __launch_bounds__(fused_globals::NUM_THREADS, 1) void fused_kernel_stub(
        const __grid_constant__ fused_globals G) {
    ag_gemm_nvfp4_device<STRATEGY, SUPERGROUP_WIDTH>(G);
}

template <AgStrategy STRATEGY, int SUPERGROUP_WIDTH>
void launch_ag_gemm_nvfp4(const fused_globals& G) {
    using fg = fused_globals;
    cudaStream_t stream = G.stream;
#ifndef MKERNEL_COMPILE_WITHOUT_TORCH
    if (!stream) {
        stream = at::cuda::getCurrentCUDAStream().stream();
    }
#endif
    ACopyPipelineState& copy_state = get_A_copy_state(G.dev_idx);
    MKERNEL_CUDACHECK(cudaEventRecord(copy_state.main_pre_event, stream));
    MKERNEL_CUDACHECK(cudaStreamWaitEvent(copy_state.stream, copy_state.main_pre_event, 0));

    // Bytes per rank: the packed FP4 shard and the scale shard (incl. its decode scale).
    const size_t a_shard = static_cast<size_t>(G.local_m) * (G.K / 2);
    const size_t sc_shard = sc_shard_bytes(G.local_m, G.K);
    auto a_ptr = [&](int rank, int slot) {
        return reinterpret_cast<uint8_t*>(G.A[rank].raw_ptr) + static_cast<size_t>(slot) * a_shard;
    };
    auto sc_ptr = [&](int rank, int slot) {
        return reinterpret_cast<uint8_t*>(G.A_sc[rank].raw_ptr) +
               static_cast<size_t>(slot) * sc_shard;
    };

    if constexpr (STRATEGY == AgStrategy::MULTICAST_PUSH) {
        auto* a_mc = reinterpret_cast<uint8_t*>(G.A.mc_ptr) + static_cast<size_t>(G.dev_idx) * a_shard;
        auto* sc_mc =
            reinterpret_cast<uint8_t*>(G.A_sc.mc_ptr) + static_cast<size_t>(G.dev_idx) * sc_shard;
        MKERNEL_CUDACHECK(cudaMemcpyAsync(a_mc, a_ptr(G.dev_idx, G.dev_idx), a_shard,
                                          cudaMemcpyDeviceToDevice, copy_state.stream));
        MKERNEL_CUDACHECK(cudaMemcpyAsync(sc_mc, sc_ptr(G.dev_idx, G.dev_idx), sc_shard,
                                          cudaMemcpyDeviceToDevice, copy_state.stream));
        MKERNEL_CUDACHECK(cudaMemcpyAsync(G.A_copy_ready[G.dev_idx].raw_ptr,
                                          G.A_copy_ready[G.dev_idx].raw_ptr + EPOCH_SLOT,
                                          sizeof(uint32_t), cudaMemcpyDeviceToDevice,
                                          copy_state.stream));
    } else {
        for (int distance = 1; distance < fg::NUM_DEVICES; ++distance) {
            const int peer = (G.dev_idx + distance) % fg::NUM_DEVICES;
            MKERNEL_CUDACHECK(cudaMemcpyAsync(a_ptr(G.dev_idx, peer), a_ptr(peer, peer), a_shard,
                                              cudaMemcpyDeviceToDevice, copy_state.stream));
            MKERNEL_CUDACHECK(cudaMemcpyAsync(sc_ptr(G.dev_idx, peer), sc_ptr(peer, peer),
                                              sc_shard, cudaMemcpyDeviceToDevice,
                                              copy_state.stream));
            MKERNEL_CUDACHECK(cudaMemcpyAsync(G.A_copy_ready[G.dev_idx].raw_ptr + peer,
                                              G.A_copy_ready[G.dev_idx].raw_ptr + EPOCH_SLOT,
                                              sizeof(uint32_t), cudaMemcpyDeviceToDevice,
                                              copy_state.stream));
        }
    }

    auto this_kernel = fused_kernel_stub<STRATEGY, SUPERGROUP_WIDTH>;
    MKERNEL_CUDACHECK(cudaFuncSetAttribute(
        this_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, fg::DYNAMIC_SHARED_MEMORY));

    cudaLaunchAttribute pdl_attr = {};
    pdl_attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    pdl_attr.val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t launch_config = {};
    launch_config.gridDim = fg::NUM_BLOCKS;
    launch_config.blockDim = fg::NUM_THREADS;
    launch_config.dynamicSmemBytes = fg::DYNAMIC_SHARED_MEMORY;
    launch_config.stream = stream;
    launch_config.attrs = &pdl_attr;
    launch_config.numAttrs = 1;
    MKERNEL_CUDACHECK(cudaLaunchKernelEx(&launch_config, this_kernel, G));

    MKERNEL_CUDACHECK(cudaEventRecord(copy_state.copy_completion, copy_state.stream));
    MKERNEL_CUDACHECK(cudaStreamWaitEvent(stream, copy_state.copy_completion));
    MKERNEL_CUDACHECK(cudaGetLastError());
}

template void launch_ag_gemm_nvfp4<AgStrategy::PULL, 10>(const fused_globals&);
template void launch_ag_gemm_nvfp4<AgStrategy::MULTICAST_PUSH, 10>(const fused_globals&);

}  // namespace ag_gemm_nvfp4

#ifndef MKERNEL_COMPILE_WITHOUT_TORCH
#include "operators/ag_gemm/ag_gemm_nvfp4_session.cuh"
#endif
