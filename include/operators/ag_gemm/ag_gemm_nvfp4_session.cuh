#pragma once

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <torch/csrc/utils/pybind.h>

#include "dist/parallel_buffer.cuh"
#include "operators/nvfp4/nvfp4_quantize.cuh"
#include "pybind11/cast.h"

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    BIND_DIST_PARALLEL_BUFFER(m);
    m.attr("ag_gemm_nvfp4_world_size") = INTRA_NUM_DEVICES;
    m.attr("ag_gemm_nvfp4_ready_words") = ag_gemm_nvfp4::READY_WORDS;
    m.def(
        "ag_gemm_nvfp4_shapes",
        [](int local_m, int K) {
            const int W = INTRA_NUM_DEVICES;
            return pybind11::make_tuple(
                pybind11::make_tuple(W, local_m, K / 2),
                pybind11::make_tuple(W, ag_gemm_nvfp4::sc_row_blocks(local_m), K / 64, 512));
        },
        pybind11::arg("local_m"),
        pybind11::arg("K"),
        "Shapes of the uint8 A and A_sc DistBuffers (both multicast=True).");
    m.def(
        "ag_gemm_nvfp4_quantize_shard",
        [](const at::Tensor& x, dist::ParallelBuffer& A, dist::ParallelBuffer& A_sc) {
            // Quantize this rank's bf16 shard [local_m, K] straight into its own slot of
            // the gathered buffers: FP4 values, swizzled scales and the decode scale (in
            // the extra row block of the scale shard).
            const int rank = A.local_rank_;
            c10::cuda::CUDAGuard device_guard(rank);
            TORCH_CHECK(x.scalar_type() == at::kBFloat16 && x.dim() == 2 && x.is_contiguous(),
                        "x must be contiguous bf16 [local_m, K]");
            const int local_m = int(x.size(0));
            const int K = int(x.size(1));
            TORCH_CHECK(K % 256 == 0, "K must be a multiple of 256");
            TORCH_CHECK(A.data_.scalar_type() == at::kByte && A.data_.dim() == 3 &&
                            A.data_.size(1) == local_m && A.data_.size(2) * 2 == K,
                        "A must be the uint8 DistBuffer from ag_gemm_nvfp4_shapes");
            const size_t sc_shard = ag_gemm_nvfp4::sc_shard_bytes(local_m, K);
            TORCH_CHECK(A_sc.data_.scalar_type() == at::kByte &&
                            size_t(A_sc.data_.numel()) == INTRA_NUM_DEVICES * sc_shard,
                        "A_sc must be the uint8 DistBuffer from ag_gemm_nvfp4_shapes");
            auto* a = reinterpret_cast<uint8_t*>(A.data_.data_ptr()) +
                      static_cast<size_t>(rank) * local_m * (K / 2);
            auto* sc = reinterpret_cast<uint8_t*>(A_sc.data_.data_ptr()) + rank * sc_shard;
            auto* dec = reinterpret_cast<float*>(sc + ag_gemm_nvfp4::sc_dec_offset(local_m, K));
            nvfp4::quantize_swizzled(reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
                                     a,
                                     sc,
                                     dec,
                                     local_m,
                                     K,
                                     local_m,
                                     at::cuda::getCurrentCUDAStream().stream());
        },
        pybind11::arg("x"),
        pybind11::arg("A"),
        pybind11::arg("A_sc"));
    m.def(
        "ag_gemm_nvfp4_prepare",
        [](dist::ParallelBuffer& A_copy_ready) {
            const int dev_idx = A_copy_ready.local_rank_;
            c10::cuda::CUDAGuard device_guard(dev_idx);
            ag_gemm_nvfp4::prepare(A_copy_ready, dev_idx, at::cuda::getCurrentCUDAStream().stream());
        },
        pybind11::arg("A_copy_ready"));
    m.def(
        "ag_gemm_nvfp4_launch",
        [](dist::ParallelBuffer& A,
           dist::ParallelBuffer& A_sc,
           dist::ParallelBuffer& A_copy_ready,
           const at::Tensor& B,
           const at::Tensor& B_sc,
           const at::Tensor& B_dec,
           at::Tensor& C) {
            const int dev_idx = A.local_rank_;
            c10::cuda::CUDAGuard device_guard(dev_idx);
            ag_gemm_nvfp4::launch(A, A_sc, A_copy_ready, B, B_sc, B_dec, C, dev_idx,
                                  at::cuda::getCurrentCUDAStream().stream());
        },
        pybind11::arg("A"),
        pybind11::arg("A_sc"),
        pybind11::arg("A_copy_ready"),
        pybind11::arg("B"),
        pybind11::arg("B_sc"),
        pybind11::arg("B_dec"),
        pybind11::arg("C"),
        "NVFP4 AG+GEMM: C[r] = dec(A_r)*dec(B) * (A_r_fp4*A_r_sc) @ (B_fp4*B_sc)^T for every "
        "rank r. Fill this rank's slot with ag_gemm_nvfp4_quantize_shard first; "
        "B, B_sc, B_dec = nvfp4_quantize(B_bf16 [N, K]). C is bf16 [world_size, local_m, N]. "
        "Call ag_gemm_nvfp4_prepare before every launch.");
}
