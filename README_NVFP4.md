# mKernel NVFP4 path (Blackwell, sm_103a)

NVFP4 versions of GEMM+ReduceScatter, AllGather+GEMM, GEMM+AllReduce and MoE Dispatch+GEMM for a single
NVSwitch node. They are separate libraries next to the BF16 ones; the BF16 kernels are not changed.

Status: run on 2 GPUs of one B300 node (built with `INTRA_NUM_DEVICES=2`). The default 8-GPU configuration
compiles but has not been run yet, and performance has not been measured.

## Format

| Part | Content |
|---|---|
| Values | e2m1, two per byte, first value in the low 4 bits |
| Block scale | e4m3, one per 16 values (along K) |
| Global scale | fp32 `dec`. Weights and GEMM activations: one per tensor, `enc = 6 * 448 / amax`, `dec = 1 / enc`. MoE tokens: one per token |
| Quantization | `sf = e4m3_satfinite(amax16 / 6 * enc)`, `q = e2m1_rn_satfinite(x * enc / sf)` |
| Dequantization | `x ≈ e2m1(q) * e4m3(sf) * dec` |
| MMA | `tcgen05.mma` with `kind::mxf4nvf4.block_scale`; the two `dec` factors are applied in the epilogue |

Block scales use the swizzled 128x4 layout that tcgen05 expects. For row `r` and the `k16`-th scale of that
row, the byte offset is

```
(r / 128 * (K / 64) + k16 / 4) * 512 + (r % 32) * 16 + ((r % 128) / 32) * 4 + k16 % 4
```

Rows are padded to a multiple of 128 and the padding scales are 0 (0x7f is NaN in e4m3, so they must not be
left uninitialised). `swizzle` / `unswizzle` in `tests/nvfp4/nvfp4_ref.py` are the reference for this layout.

## Libraries

`nvfp4_quantize`, `gemm_rs_blackwell_nvfp4`, `ag_gemm_nvfp4`, `gemm_ar_blackwell_nvfp4`,
`dispatch_gemm_blackwell_nvfp4`. `B` is passed as `[N, K]`. GEMM+RS and GEMM+AR take NVFP4 inputs and
write and reduce bf16 outputs. AG+GEMM and MoE dispatch move NVFP4 data: block scales and `dec` travel with
it, about 1/3.6 of the BF16 bytes. For the calling sequence see `tests/nvfp4/test_nvfp4_collectives.py` and
`tests/nvfp4/test_nvfp4_moe_dispatch.py`.

## Build and test

Needs CUDA 13 and a CUDA build of PyTorch.

```bash
python3 tests/nvfp4/check_ref_cpu.py      # NumPy reference self-check, no GPU or torch needed
make GPU=blackwell nvfp4-all              # the five libraries
make GPU=blackwell check-nvfp4            # quantizer, collectives and MoE dispatch tests
make GPU=blackwell bench-nvfp4            # NVFP4 vs BF16 timing on the same shapes
```

`NVFP4_ARGS`, `NVFP4_MOE_ARGS` and `NVFP4_BENCH_ARGS` are passed to the test and bench scripts.

## Known limitations

- GEMM+RS and MoE Dispatch+GEMM use a single TMEM accumulator stage, because the scales take TMEM columns.
- The GEMM+AR shape table and compute/communication SM split are copied from the BF16 kernel and not retuned.
- The AG+GEMM supergroup width is not tuned.
- MoE covers Dispatch+GEMM only.
- Activation quantization is a separate launch and derives the global scale from the tensor's `amax` each time.
