// Torch bindings for the NVFP4 quantizers (include/operators/nvfp4/nvfp4_quantize.cuh).
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/csrc/utils/pybind.h>

#include "operators/nvfp4/nvfp4_quantize.cuh"

namespace {

void check_bf16_2d(const at::Tensor& x, int k_multiple) {
    TORCH_CHECK(x.is_cuda() && x.dim() == 2 && x.scalar_type() == at::kBFloat16 && x.is_contiguous(),
                "x must be a contiguous 2-D bf16 CUDA tensor");
    TORCH_CHECK(x.size(1) % k_multiple == 0, "x.size(1) must be a multiple of ", k_multiple);
}

// Returns (x_fp4 uint8 [rows, K/2], sf uint8 [groups, ceil(rows_per_group/128), K/64, 512],
//          dec_global float32 [1]).
std::tuple<at::Tensor, at::Tensor, at::Tensor> quantize_swizzled(const at::Tensor& x, int64_t row_groups) {
    check_bf16_2d(x, nvfp4::SF_ATOM_K);
    c10::cuda::CUDAGuard guard(x.device());
    const int rows = int(x.size(0)), K = int(x.size(1));
    TORCH_CHECK(row_groups > 0 && rows % row_groups == 0, "rows must be divisible by row_groups");
    const int rpg = rows / int(row_groups);
    auto u8 = x.options().dtype(at::kByte);
    at::Tensor x_fp4 = at::empty({rows, K / 2}, u8);
    at::Tensor sf = at::empty({row_groups, nvfp4::ceil_div(rpg, 128), K / 64, 512}, u8);
    at::Tensor dec = at::empty({1}, x.options().dtype(at::kFloat));
    nvfp4::quantize_swizzled(reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), x_fp4.data_ptr<uint8_t>(),
                             sf.data_ptr<uint8_t>(), dec.data_ptr<float>(), rows, K, rpg,
                             at::cuda::getCurrentCUDAStream().stream());
    return {x_fp4, sf, dec};
}

// Returns (x_fp4 uint8 [T, H/2], sf uint8 [T, H/16] (linear), dec float32 [T]).
std::tuple<at::Tensor, at::Tensor, at::Tensor> quantize_per_token(const at::Tensor& x) {
    check_bf16_2d(x, 64);
    c10::cuda::CUDAGuard guard(x.device());
    const int T = int(x.size(0)), H = int(x.size(1));
    auto u8 = x.options().dtype(at::kByte);
    at::Tensor x_fp4 = at::empty({T, H / 2}, u8);
    at::Tensor sf = at::empty({T, H / 16}, u8);
    at::Tensor dec = at::empty({T}, x.options().dtype(at::kFloat));
    nvfp4::quantize_per_token(reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), x_fp4.data_ptr<uint8_t>(),
                              sf.data_ptr<uint8_t>(), dec.data_ptr<float>(), T, H,
                              at::cuda::getCurrentCUDAStream().stream());
    return {x_fp4, sf, dec};
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("nvfp4_quantize", &quantize_swizzled, pybind11::arg("x"), pybind11::arg("row_groups") = 1,
          "bf16 [rows, K] -> (fp4x2 uint8 [rows, K/2], swizzled e4m3 scales uint8 "
          "[row_groups, ceil(rows/row_groups/128), K/64, 512], dec_global fp32 [1]). "
          "Use row_groups = world_size for the A operand of gemm_rs_blackwell_nvfp4.");
    m.def("nvfp4_quantize_per_token", &quantize_per_token, pybind11::arg("x"),
          "bf16 [T, H] -> (fp4x2 uint8 [T, H/2], e4m3 scales uint8 [T, H/16], dec fp32 [T]).");
}
