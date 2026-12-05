#pragma once

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <torch/csrc/utils/pybind.h>

#include "dist/parallel_buffer.cuh"
#include "operators/nvfp4/nvfp4_quantize.cuh"

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    using fg = moe_dispatch_gemm_blackwell_nvfp4::fused_globals;
    BIND_DIST_PARALLEL_BUFFER(m);
    m.attr("moe_h") = fg::H;
    m.attr("moe_i") = fg::I;

    m.def(
        "moe_nvfp4_quantize_tokens",
        [](const at::Tensor& x, dist::ParallelBuffer& pre_fp4, dist::ParallelBuffer& pre_sf,
           dist::ParallelBuffer& pre_dec) {
            // bf16 [T, H] -> this rank's pre_fp4 [T, H/2], pre_sf [T, H/16], pre_dec [T].
            c10::cuda::CUDAGuard guard(pre_fp4.local_rank_);
            TORCH_CHECK(x.scalar_type() == at::kBFloat16 && x.dim() == 2 && x.is_contiguous() &&
                            x.size(1) == fg::H,
                        "x must be contiguous bf16 [T, H]");
            const int T = int(x.size(0));
            TORCH_CHECK(pre_fp4.data_.numel() == int64_t(T) * fg::H_BYTES &&
                            pre_sf.data_.numel() == int64_t(T) * fg::SF_BYTES &&
                            pre_dec.data_.numel() == T,
                        "pre_* buffers must be [T, H/2] u8, [T, H/16] u8, [T] fp32");
            nvfp4::quantize_per_token(reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
                                      reinterpret_cast<uint8_t*>(pre_fp4.data_.data_ptr()),
                                      reinterpret_cast<uint8_t*>(pre_sf.data_.data_ptr()),
                                      reinterpret_cast<float*>(pre_dec.data_.data_ptr()), T, fg::H,
                                      at::cuda::getCurrentCUDAStream().stream());
        },
        pybind11::arg("x"), pybind11::arg("pre_fp4"), pybind11::arg("pre_sf"),
        pybind11::arg("pre_dec"));

    m.def(
        "moe_nvfp4_quantize_weights",
        [](const at::Tensor& w) {
            // bf16 [E, H, I] (the BF16 kernel's layout) -> (uint8 [E, I, H/2],
            // uint8 [E, I/128, H/64, 512], fp32 [E]); one decode scale per expert.
            TORCH_CHECK(w.is_cuda() && w.scalar_type() == at::kBFloat16 && w.dim() == 3 &&
                            w.size(1) == fg::H && w.size(2) == fg::I,
                        "w must be bf16 [E, H, I]");
            c10::cuda::CUDAGuard guard(w.device());
            const int E = int(w.size(0));
            at::Tensor wt = w.transpose(1, 2).contiguous();  // [E, I, H]
            auto u8 = w.options().dtype(at::kByte);
            at::Tensor q = at::empty({E, fg::I, fg::H_BYTES}, u8);
            at::Tensor sf = at::empty({E, fg::I / 128, fg::K64, 512}, u8);
            at::Tensor dec = at::empty({E}, w.options().dtype(at::kFloat));
            auto stream = at::cuda::getCurrentCUDAStream().stream();
            for (int e = 0; e < E; ++e) {
                nvfp4::quantize_swizzled(
                    reinterpret_cast<const __nv_bfloat16*>(wt[e].data_ptr()),
                    q[e].data_ptr<uint8_t>(), sf[e].data_ptr<uint8_t>(),
                    dec.data_ptr<float>() + e, fg::I, fg::H, fg::I, stream);
            }
            return std::make_tuple(q, sf, dec);
        },
        pybind11::arg("w"));

    m.def(
        "moe_nvfp4_post_shapes",
        [](int64_t N) {
            return pybind11::make_tuple(
                pybind11::make_tuple(N, fg::H_BYTES),
                pybind11::make_tuple(nvfp4::ceil_div(int(N), 128), fg::K64, 512),
                pybind11::make_tuple(N));
        },
        pybind11::arg("N"), "Shapes of post_fp4 (u8), post_sf (u8, swizzled), post_dec (fp32).");

    m.def("moe_dispatch_gemm_blackwell_nvfp4",
          &moe_dispatch_gemm_blackwell_nvfp4::dispatch_gemm_nvfp4,
          pybind11::arg("pre_fp4"),
          pybind11::arg("pre_sf"),
          pybind11::arg("pre_dec"),
          pybind11::arg("post_fp4"),
          pybind11::arg("post_sf"),
          pybind11::arg("post_dec"),
          pybind11::arg("pull_dispatch_indices"),
          pybind11::arg("row_ready"),
          pybind11::arg("weights"),
          pybind11::arg("w_sf"),
          pybind11::arg("w_dec"),
          pybind11::arg("outputs"),
          pybind11::arg("padded_tokens_per_expert"),
          pybind11::arg("num_dispatch_sms") = 24,  // 24 + 124 = 148 SMs on B300 (upstream BF16 default 28 exceeds it)
          pybind11::arg("num_gemm_sms") = 124,
          "NVFP4 MoE dispatch + expert GEMM. row_ready must be zeroed before each call "
          "(as in the BF16 op). Rows of padded slots are undefined in outputs.");
}
