/**
 * @file dispatch_gemm_blackwell_nvfp4.cu
 * @brief NVFP4 MoE token gather (peer bulk TMA) + persistent block-scaled tcgen05 GEMM.
 *
 * Same SM split and row_ready protocol as dispatch_gemm_blackwell.cu; see the
 * header for the data layout.
 */
#include "operators/dispatch_gemm_blackwell/dispatch_gemm_blackwell_nvfp4.cuh"

namespace moe_dispatch_gemm_blackwell_nvfp4 {

__device__ __forceinline__ void fence_proxy_async_global() {
    asm volatile("fence.proxy.async.global;\n" ::: "memory");
}

__device__ inline void dispatch_slice(const fused_globals &G, int slice) {
    using fg = fused_globals;
    extern __shared__ int __shm[];
    tma_swizzle_allocator allocator(&__shm[0]);
    fg::dispatch_token (&tokens)[fg::TOKENS_PER_BLOCK] =
        allocator.allocate<fg::dispatch_token, fg::TOKENS_PER_BLOCK>();
    __shared__ semaphore arrived;
    __shared__ int src_gpus[fg::TOKENS_PER_BLOCK];
    __shared__ int src_tokens[fg::TOKENS_PER_BLOCK];

    const int lane = threadIdx.x;
    if (lane < 32) {
        const int dst_token = slice * fg::TOKENS_PER_BLOCK + lane;
        const bool valid_dst = lane < fg::TOKENS_PER_BLOCK && dst_token < G.num_output_tokens;
        int src_gpu = -1;
        int src_token = -1;
        if (valid_dst) {
            src_gpu = G.pull_dispatch_indices[{dst_token, 0}];
            src_token = G.pull_dispatch_indices[{dst_token, 1}];
        }
        const bool valid_src = src_gpu >= 0 && src_token >= 0;
        const bool padded_src = src_gpu < 0 && src_token < 0;
        if (lane < fg::TOKENS_PER_BLOCK) {
            src_gpus[lane] = src_gpu;
            src_tokens[lane] = src_token;
        }
        __syncwarp();

        // Decode scale: one fp32 per token, read straight from the owner.
        if (valid_dst && valid_src) {
            G.post_dec[dst_token] = __ldcv(G.pre_dec[src_gpu] + src_token);
        }

        int source_rows = 0;
#pragma unroll
        for (int i = 0; i < fg::TOKENS_PER_BLOCK; ++i) {
            source_rows += src_gpus[i] >= 0 && src_tokens[i] >= 0;
        }
        if (lane == 0) {
            if (source_rows != 0) {
                init_semaphore(arrived, 0, 1);
                ::dist::tma::expect_bytes(arrived,
                                          source_rows * (fg::H_BYTES + fg::SF_BYTES));
#pragma unroll
                for (int i = 0; i < fg::TOKENS_PER_BLOCK; ++i) {
                    if (src_gpus[i] >= 0 && src_tokens[i] >= 0) {
                        const int64_t t = src_tokens[i];
                        ::dist::tma::bulk_load_async(&tokens[i].fp4[0],
                                                     G.pre_fp4[src_gpus[i]] + t * fg::H_BYTES,
                                                     fg::H_BYTES, arrived);
                        ::dist::tma::bulk_load_async(&tokens[i].sf[0],
                                                     G.pre_sf[src_gpus[i]] + t * fg::SF_BYTES,
                                                     fg::SF_BYTES, arrived);
                    }
                }
            }
        }
        __syncwarp();
        // Every lane reads the staged scales with generic loads, so every lane waits
        // on the transaction barrier (not only the issuing lane).
        if (source_rows != 0) {
            wait(arrived, 0);
        }

        // FP4 values: one bulk store per token row.
        if (valid_dst && valid_src) {
            uint8_t *dst = reinterpret_cast<uint8_t *>(G.post_fp4.raw_ptr) +
                           static_cast<int64_t>(dst_token) * fg::H_BYTES;
            ::dist::tma::bulk_store_async(dst, &tokens[lane].fp4[0], fg::H_BYTES);
        }

        // Scales: the 4 scales of one (token, 64-K group) are contiguous in both the
        // linear and the swizzled layout, so the whole warp scatters 4-byte words.
#pragma unroll 1
        for (int i = 0; i < fg::TOKENS_PER_BLOCK; ++i) {
            if (src_gpus[i] < 0 || src_tokens[i] < 0) continue;
            const int dst = slice * fg::TOKENS_PER_BLOCK + i;
            const uint32_t *src_sf = reinterpret_cast<const uint32_t *>(&tokens[i].sf[0]);
            for (int k64 = lane; k64 < fg::K64; k64 += 32) {
                *reinterpret_cast<uint32_t *>(
                    G.post_sf_raw + nvfp4::sf_swizzled_offset4(dst, k64, fg::K64)) = src_sf[k64];
            }
        }

        if (valid_dst && valid_src) {
            ::dist::tma::store_async_wait();
        }
        // The GEMM SMs read post_fp4 / post_sf with TMA (async proxy): order the
        // generic stores before the release.
        fence_proxy_async_global();

        const unsigned copied_mask = __ballot_sync(0xffffffffu, valid_dst && valid_src);
        const unsigned padded_mask = __ballot_sync(0xffffffffu, valid_dst && padded_src);
        const unsigned ready_mask = copied_mask | padded_mask;
        __syncwarp();
        if (lane == 0 && ready_mask != 0u) {
            constexpr int SLICES_PER_ROW_BLOCK = fg::ROW_BLOCK / fg::TOKENS_PER_BLOCK;
            const int row_block = slice / SLICES_PER_ROW_BLOCK;
            __threadfence();
            comm::atomic_u32::release_add_gpu(&G.row_ready[{row_block}], __popc(ready_mask));
        }
        // The smem staging is reused by the next slice: every lane's bulk store has
        // finished reading it (store_async_wait above) before the warp moves on.
        __syncwarp();
    }
}

__device__ inline void wait_row_ready(const fused_globals &G, int row_block, int expected_rows) {
    int ready = comm::atomic_u32::acquire_load_s32_gpu(&G.row_ready[{row_block}]);
    while (ready != expected_rows) {
        __nanosleep(64);
        ready = comm::atomic_u32::acquire_load_s32_gpu(&G.row_ready[{row_block}]);
    }
}

struct gemm_task {
    int expert;
    int row_block;
    int col_block;
};

__device__ inline void super_m_decode(int task_id, int row_blocks, int &row, int &col) {
    constexpr int COL_BLOCKS = fused_globals::I / fused_globals::COL_BLOCK;
    constexpr int SUPER_M = fused_globals::SUPER_M;
    const int super_rows = (row_blocks / SUPER_M) * SUPER_M;
    const int super_tasks = super_rows * COL_BLOCKS;
    if (task_id < super_tasks) {
        const int tasks_per_group = SUPER_M * COL_BLOCKS;
        const int task_in_group = task_id % tasks_per_group;
        row = (task_id / tasks_per_group) * SUPER_M + task_in_group % SUPER_M;
        col = task_in_group / SUPER_M;
    } else {
        const int final_rows = row_blocks - super_rows;
        const int remainder = task_id - super_tasks;
        row = super_rows + remainder % final_rows;
        col = remainder / final_rows;
    }
}

struct gemm_task_iterator {
    const fused_globals &G;
    int stride;
    int expert = 0;
    int cumulative_rows = 0;
    int local_task;

    __device__ gemm_task_iterator(const fused_globals &globals, int worker, int worker_count)
        : G(globals), stride(worker_count), local_task(worker) {}

    __device__ bool next(gemm_task &task) {
        constexpr int COL_BLOCKS = fused_globals::I / fused_globals::COL_BLOCK;
        while (expert < G.num_local_experts) {
            const int padded = G.padded_tokens_per_expert[{expert}];
            const int row_begin = cumulative_rows / fused_globals::ROW_BLOCK;
            const int next_cumulative = cumulative_rows + padded;
            const int row_end =
                (next_cumulative + fused_globals::ROW_BLOCK - 1) / fused_globals::ROW_BLOCK;
            const int row_blocks = row_end - row_begin;
            const int num_tasks = row_blocks * COL_BLOCKS;
            if (local_task < num_tasks) {
                int row_in_expert;
                super_m_decode(local_task, row_blocks, row_in_expert, task.col_block);
                task.expert = expert;
                task.row_block = row_begin + row_in_expert;
                local_task += stride;
                return true;
            }
            local_task -= num_tasks;
            cumulative_rows = next_cumulative;
            ++expert;
        }
        return false;
    }
};

__device__ inline void gemm_sm(const fused_globals &G, int worker) {
    using fg = fused_globals;
    extern __shared__ int __shm[];
    tma_swizzle_allocator allocator(&__shm[0]);
    fg::pipeline_input (&inputs)[fg::PIPELINE_STAGES] =
        allocator.allocate<fg::pipeline_input, fg::PIPELINE_STAGES>();
    fg::C_tile &C_smem = allocator.allocate<fg::C_tile>();

    __shared__ semaphore inputs_arrived[fg::PIPELINE_STAGES];
    __shared__ semaphore inputs_finished[fg::PIPELINE_STAGES];
    __shared__ semaphore outputs_arrived;
    __shared__ semaphore outputs_finished;
    __shared__ uint32_t tmem_addr;

    if (threadIdx.x == 0) {
#pragma unroll
        for (int i = 0; i < fg::PIPELINE_STAGES; ++i) {
            init_semaphore(inputs_arrived[i], 0, 1);
            init_semaphore(inputs_finished[i], 0, 1);
        }
        init_semaphore(outputs_arrived, 0, 1);
        init_semaphore(outputs_finished, 0, 1);
    }
    __syncthreads();

    tensor_allocator<1> tm_allocator;
    using C_tmem = tt<float, fg::ROW_BLOCK, fg::COL_BLOCK>;
    const int wg = warpgroup::groupid();
    const int warp_in_wg = warpgroup::warpid();
    const int lane = warp::laneid();

    if (wg == 0 && warp_in_wg == 0) {
        tm_allocator.provision(tmem_addr);
    }
    tensor_before_thread_sync();
    __syncthreads();
    tensor_after_thread_sync();
    tm_allocator.set_addr(tmem_addr);
    C_tmem C_tm = tm_allocator.allocate<C_tmem>(0);

    auto a_sc_tmem = [&](int stage) {
        return tm_allocator.template allocate<full_tt_fp8e4m3<16 * fg::MMA_PER_STAGE>>(
            fg::A_SC_TMEM_COL + stage * 4 * fg::MMA_PER_STAGE);
    };
    auto b_sc_tmem = [&](int stage) {
        return tm_allocator.template allocate<full_tt_fp8e4m3<32 * fg::MMA_PER_STAGE>>(
            fg::B_SC_TMEM_COL + stage * 8 * fg::MMA_PER_STAGE);
    };

    if (wg == 0) {
        // Epilogue warpgroup: drain 32 columns at a time, apply the per-row
        // (per-token) decode scale times the expert's decode scale, store bf16.
        int output_phase = 0;
        gemm_task_iterator tasks(G, worker, G.num_gemm_sms);
        gemm_task task;
        while (tasks.next(task)) {
            const int expected_rows =
                min(fg::ROW_BLOCK, G.num_output_tokens - task.row_block * fg::ROW_BLOCK);
            // Already satisfied (the producer waited on it); acquiring here makes the
            // dispatch SMs' post_dec stores visible to this warpgroup.
            wait_row_ready(G, task.row_block, expected_rows);
            const float w_dec = __ldg(G.w_dec + task.expert);
            // Row of data[k] in a 16x16 base tile: lane/4 (+8 for odd k); this warp
            // owns rows [32*warp, 32*warp + 32) of the 128-row tile.
            float row_scale[2][2];
#pragma unroll
            for (int h = 0; h < 2; ++h) {
#pragma unroll
                for (int odd = 0; odd < 2; ++odd) {
                    const int r = task.row_block * fg::ROW_BLOCK + warp_in_wg * 32 + h * 16 +
                                  lane / 4 + 8 * odd;
                    row_scale[h][odd] =
                        r < G.num_output_tokens ? __ldcg(G.post_dec + r) * w_dec : 0.f;
                }
            }

            wait(outputs_arrived, output_phase);
            output_phase ^= 1;

            rt_fl<32, 32> C_acc;
            rt_bf<32, 32> C_reg;
#pragma unroll
            for (int n = 0; n < fg::COL_BLOCK / 32; ++n) {
                warpgroup::load_async(
                    C_acc, C_tm.template subtile<tt<float, fg::ROW_BLOCK, 32>>(0, n * 32));
                tensor_load_wait();
#pragma unroll
                for (int h = 0; h < C_acc.height; ++h) {
#pragma unroll
                    for (int w = 0; w < C_acc.width; ++w) {
#pragma unroll
                        for (int k = 0; k < C_acc.tiles[h][w].packed_per_thread; ++k) {
                            const float s = row_scale[h][k & 1];
                            const float2 v = C_acc.tiles[h][w].data[k];
                            C_reg.tiles[h][w].data[k] = __floats2bfloat162_rn(v.x * s, v.y * s);
                        }
                    }
                }
                if (n == fg::COL_BLOCK / 32 - 1) {
                    // Accumulator fully read: let the MMA warp start the next tile.
                    tensor_before_thread_sync();
                    warpgroup::sync(1);
                    if (warp_in_wg == 0 && lane == 0) {
                        arrive(outputs_finished);
                    }
                }
                warpgroup::sync(1);
                warpgroup::store(C_smem, C_reg);
                warpgroup::sync(1);
                if (warp_in_wg == 0 && lane == 0) {
                    ::dist::tma::store_async(
                        G.outputs, C_smem,
                        {task.row_block, task.col_block * (fg::COL_BLOCK / 32) + n});
                    ::dist::tma::store_async_read_wait<0>();
                }
                warpgroup::sync(1);
            }
        }
        if (warp_in_wg == 0 && lane == 0) {
            ::dist::tma::store_async_wait();
        }
    } else if (warp_in_wg == 3 && lane == 0) {
        // Producer: wait for the row block's tokens, then stream A, B and both scales.
        int stage = 0;
        int finished_phase[fg::PIPELINE_STAGES];
#pragma unroll
        for (int i = 0; i < fg::PIPELINE_STAGES; ++i) finished_phase[i] = 1;
        gemm_task_iterator tasks(G, worker, G.num_gemm_sms);
        gemm_task task;
        while (tasks.next(task)) {
            const int expected_rows =
                min(fg::ROW_BLOCK, G.num_output_tokens - task.row_block * fg::ROW_BLOCK);
            wait_row_ready(G, task.row_block, expected_rows);
            fence_proxy_async_global();

#pragma unroll 1
            for (int k = 0; k < fg::H / fg::RED_BLOCK; ++k) {
                wait(inputs_finished[stage], finished_phase[stage]);
                finished_phase[stage] ^= 1;
                ::dist::tma::expect_bytes(inputs_arrived[stage], sizeof(fg::pipeline_input));
                ::dist::tma::load_async(inputs[stage].A, G.post_fp4, {task.row_block, k},
                                        inputs_arrived[stage]);
                ::dist::tma::load_async(inputs[stage].B, G.weights,
                                        {task.expert, task.col_block, k}, inputs_arrived[stage]);
                ::dist::tma::load_async(inputs[stage].A_sc, G.post_sf, {task.row_block, k, 0},
                                        inputs_arrived[stage]);
#pragma unroll
                for (int j = 0; j < fg::B_SC_ATOMS; ++j) {
                    ::dist::tma::load_async(
                        inputs[stage].B_sc[j], G.w_sf,
                        {task.expert, task.col_block * fg::B_SC_ATOMS + j, k, 0},
                        inputs_arrived[stage]);
                }
                stage = (stage + 1) % fg::PIPELINE_STAGES;
            }
        }
    } else if (warp_in_wg == 0 && lane == 0) {
        // MMA issuer: scales smem -> TMEM (tcgen05.cp), then RED_BLOCK/64 block-scaled MMAs.
        int stage = 0;
        int arrived_phase[fg::PIPELINE_STAGES];
#pragma unroll
        for (int i = 0; i < fg::PIPELINE_STAGES; ++i) arrived_phase[i] = 0;
        int reuse_phase = 1;
        gemm_task_iterator tasks(G, worker, G.num_gemm_sms);
        gemm_task task;
        while (tasks.next(task)) {
            wait(outputs_finished, reuse_phase);
            reuse_phase ^= 1;
            tensor_after_thread_sync();

#pragma unroll 1
            for (int k = 0; k < fg::H / fg::RED_BLOCK; ++k) {
                wait(inputs_arrived[stage], arrived_phase[stage]);
                arrived_phase[stage] ^= 1;
                auto a_sc = a_sc_tmem(stage);
                auto b_sc = b_sc_tmem(stage);
#pragma unroll
                for (int ii = 0; ii < fg::MMA_PER_STAGE; ++ii) {
                    auto &a_atom = *reinterpret_cast<fg::SC_atom *>(
                        reinterpret_cast<uint64_t>(&inputs[stage].A_sc.data[0]) +
                        nvfp4::SF_ATOM_BYTES * ii);
                    auto a_dst = a_sc.template subtile<full_tt_fp8e4m3<16>>(ii * 16);
                    load_mxnv_scale_async<1>(a_dst, a_atom);
#pragma unroll
                    for (int j = 0; j < fg::B_SC_ATOMS; ++j) {
                        auto &b_atom = *reinterpret_cast<fg::SC_atom *>(
                            reinterpret_cast<uint64_t>(&inputs[stage].B_sc[j].data[0]) +
                            nvfp4::SF_ATOM_BYTES * ii);
                        auto b_dst = b_sc.template subtile<full_tt_fp8e4m3<16>>(
                            ii * fg::B_SC_ATOMS * 16 + j * 16);
                        load_mxnv_scale_async<1>(b_dst, b_atom);
                    }
                }
                if (k == 0) {
                    kittens::mma<transpose::N, transpose::T, C_tmem, fg::A_tile, fg::B_tile,
                                 decltype(a_sc), decltype(b_sc), 0, 1>(
                        C_tm, inputs[stage].A, inputs[stage].B, a_sc, b_sc,
                        inputs_finished[stage]);
                } else {
                    kittens::mma<transpose::N, transpose::T, C_tmem, fg::A_tile, fg::B_tile,
                                 decltype(a_sc), decltype(b_sc), 1, 1>(
                        C_tm, inputs[stage].A, inputs[stage].B, a_sc, b_sc,
                        inputs_finished[stage]);
                }
                stage = (stage + 1) % fg::PIPELINE_STAGES;
            }
            tensor_commit<1>(outputs_arrived);
        }
    }

    __syncthreads();
    if (wg == 0 && warp_in_wg == 0) {
        tm_allocator.deprovision();
    }
}

__global__ __launch_bounds__(256, 1)
void fused_kernel(const __grid_constant__ fused_globals G) {
    if (blockIdx.x < G.num_dispatch_sms) {
        const int total_slices = (G.num_output_tokens + fused_globals::TOKENS_PER_BLOCK - 1) /
                                 fused_globals::TOKENS_PER_BLOCK;
        for (int slice = blockIdx.x; slice < total_slices; slice += G.num_dispatch_sms) {
            dispatch_slice(G, slice);
        }
    } else {
        gemm_sm(G, blockIdx.x - G.num_dispatch_sms);
    }
}

void launch_fused(const fused_globals &G, cudaStream_t stream) {
    MKERNEL_CUDACHECK(cudaFuncSetAttribute(
        fused_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, DYNAMIC_SHARED_MEMORY));
    fused_kernel<<<G.num_dispatch_sms + G.num_gemm_sms, 256, DYNAMIC_SHARED_MEMORY, stream>>>(G);
    MKERNEL_CUDACHECK(cudaGetLastError());
}

}  // namespace moe_dispatch_gemm_blackwell_nvfp4

#include "operators/dispatch_gemm_blackwell/dispatch_gemm_blackwell_nvfp4_session.cuh"
