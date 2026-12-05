#pragma once

#include <ATen/ATen.h>
#include <torch/csrc/utils/pybind.h>

#include "dist/parallel_buffer.cuh"
#include "pybind11/cast.h"

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    BIND_DIST_PARALLEL_BUFFER(m);
    m.attr("gemm_rs_blackwell_nvfp4_world_size") = INTRA_NUM_DEVICES;
    // Same fixed-size int32 sync DistBuffer as the BF16 kernel (multicast=False).
    m.attr("gemm_rs_blackwell_nvfp4_sync_shape") =
        pybind11::make_tuple(gemm_rs_blackwell_nvfp4::SYNC_BUFFER_WORDS);
    m.def(
        "gemm_rs_blackwell_nvfp4_prepare",
        [](at::Tensor A, at::Tensor B, dist::ParallelBuffer& C, dist::ParallelBuffer& sync) {
            c10::cuda::CUDAGuard device_guard(C.local_rank_);
            gemm_rs_blackwell_nvfp4::prepare(A, B, C, sync);
        },
        pybind11::arg("A"),
        pybind11::arg("B"),
        pybind11::arg("C"),
        pybind11::arg("sync"),
        "Initialize local counters once. Synchronize the stream and all ranks before launch.");
    m.def(
        "gemm_rs_blackwell_nvfp4_launch",
        [](at::Tensor A, at::Tensor A_sc, at::Tensor A_dec, at::Tensor B, at::Tensor B_sc,
           at::Tensor B_dec, dist::ParallelBuffer& C, dist::ParallelBuffer& sync) {
            c10::cuda::CUDAGuard device_guard(C.local_rank_);
            const int M = int(A.size(0));
            const int N = int(B.size(0));
            const int K = int(A.size(1)) * 2;
            gemm_rs_blackwell_nvfp4::launch(
                A, A_sc, A_dec, B, B_sc, B_dec, C, sync, M, N, K, C.local_rank_);
        },
        pybind11::arg("A"),
        pybind11::arg("A_sc"),
        pybind11::arg("A_dec"),
        pybind11::arg("B"),
        pybind11::arg("B_sc"),
        pybind11::arg("B_dec"),
        pybind11::arg("C"),
        pybind11::arg("sync"),
        "NVFP4 GEMM+RS: C = reduce_scatter_rows(dec(A)*dec(B) * (A_fp4*A_sc) @ (B_fp4*B_sc)^T). "
        "A, A_sc, A_dec = nvfp4_quantize(A_bf16 [M, K], row_groups=world_size); "
        "B, B_sc, B_dec = nvfp4_quantize(B_bf16 [N, K]). C is the same bf16 [M, N] "
        "multicast DistBuffer as gemm_rs_blackwell; the result is rows "
        "[rank*M/world, (rank+1)*M/world) of C.data_. K must be a multiple of 256.");
}
