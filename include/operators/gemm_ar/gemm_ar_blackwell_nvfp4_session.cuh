#pragma once

#include <torch/csrc/utils/pybind.h>

#include "pybind11/cast.h"

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    BIND_DIST_PARALLEL_BUFFER(m);
    m.def("gemm_ar_blackwell_nvfp4",
          &gemm_ar_blackwell_nvfp4::entrypoint,
          pybind11::arg("A"),
          pybind11::arg("A_sc"),
          pybind11::arg("A_dec"),
          pybind11::arg("B"),
          pybind11::arg("B_sc"),
          pybind11::arg("B_dec"),
          pybind11::arg("C"),
          pybind11::arg("barrier"),
          pybind11::arg("C_final"),
          pybind11::arg("epoch"),
          "NVFP4 GEMM+AR: C_final = sum_r dec(A_r)*dec(B_r) * (A_r_fp4*A_r_sc) @ (B_r_fp4*B_r_sc)^T. "
          "A, A_sc, A_dec = nvfp4_quantize(A_bf16 [M, K]); B, B_sc, B_dec = nvfp4_quantize(B_bf16 "
          "[N, K]) (note B is [N, K], unlike gemm_ar_intranode_blackwell). C, barrier, C_final "
          "and epoch are used exactly as in gemm_ar_intranode_blackwell.");
}
