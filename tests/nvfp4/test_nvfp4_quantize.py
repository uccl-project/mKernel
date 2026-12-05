"""Single-GPU check of the NVFP4 quantizers against the NumPy oracle.

    make GPU=blackwell nvfp4-quantize && python3 tests/nvfp4/test_nvfp4_quantize.py
"""
from __future__ import annotations

import sys

import numpy as np
import torch

from common_nvfp4 import R, dequant, load, self_check_dequant, unswizzle


def compare(name, packed_k, sf_k, dec_k, packed_r, sf_r, dec_r, x_f32) -> bool:
    codes_k = R.canonical_codes(packed_k)
    codes_r = R.canonical_codes(packed_r)
    code_mis = float((codes_k != codes_r).mean())
    sf_mis = float((sf_k != sf_r).mean())
    dec_rel = float(np.max(np.abs(np.asarray(dec_k) - np.asarray(dec_r)) / np.abs(np.asarray(dec_r))))
    deq_k = R.dequantize(packed_k, sf_k, dec_k)
    deq_r = R.dequantize(packed_r, sf_r, dec_r)
    gap = R.rel_err(deq_k, deq_r)
    err = R.rel_err(deq_k, x_f32)
    # --use_fast_math makes the kernel's divisions approximate, so a rare scale or
    # code may land one step away from the oracle; anything systematic shows up here.
    ok = code_mis < 1e-3 and sf_mis < 1e-3 and dec_rel < 1e-5 and gap < 5e-3 and err < 0.12
    print(f"{'PASS' if ok else 'FAIL'}  {name}: codes differ {code_mis:.2e}, scales differ {sf_mis:.2e}, "
          f"dec rel {dec_rel:.1e}, dequant gap {gap:.1e}, round-trip err {err:.4f}")
    return ok


def main() -> int:
    torch.cuda.set_device(0)
    q = load("nvfp4_quantize")
    self_check_dequant()
    ok = True
    gen = torch.Generator(device="cuda").manual_seed(0)

    for rows, K, groups in [(256, 1024, 1), (1000, 2048, 1), (4096, 7168, 8), (520, 512, 4)]:
        x = torch.randn((rows, K), device="cuda", generator=gen, dtype=torch.float32)
        x[3, 100] = 40.0  # an outlier
        x = x.to(torch.bfloat16)
        packed, sf, dec = q.nvfp4_quantize(x, row_groups=groups)
        torch.cuda.synchronize()
        x_np = x.float().cpu().numpy()
        rpg = rows // groups
        # The oracle quantizes the whole tensor with one global scale; scales are
        # swizzled per row group.
        p_r, s_r, d_r = R.quantize_tensor(x_np)
        sf_lin = torch.cat([unswizzle(sf[g], rpg, K) for g in range(groups)]).cpu().numpy()
        ok &= compare(f"nvfp4_quantize rows={rows} K={K} groups={groups}",
                      packed.cpu().numpy(), sf_lin, float(dec.item()), p_r, s_r, d_r, x_np)
        # Padded scale rows must be zero (an e4m3 0x7f is NaN).
        if rpg % 128:
            pad = sf.reshape(groups, -1).cpu().numpy()
            used = np.zeros(pad.shape[1], bool)
            used[R.swizzle_offsets(rpg, K).ravel()] = True
            pad_ok = bool((pad[:, ~used] == 0).all())
            print(f"{'PASS' if pad_ok else 'FAIL'}  padded scale rows are zero")
            ok &= pad_ok
        # The torch dequant used by the multi-GPU tests agrees with the oracle.
        deq_t = dequant(packed[:rpg], unswizzle(sf[0], rpg, K), dec).cpu().numpy()
        same = np.array_equal(deq_t, R.dequantize(packed[:rpg].cpu().numpy(), sf_lin[:rpg],
                                                  float(dec.item())))
        print(f"{'PASS' if same else 'FAIL'}  torch dequant == numpy dequant")
        ok &= same

    for T, H in [(64, 7168), (777, 1024)]:
        x = torch.randn((T, H), device="cuda", generator=gen) * torch.logspace(
            -3, 3, T, device="cuda").unsqueeze(1)
        x = x.to(torch.bfloat16)
        packed, sf, dec = q.nvfp4_quantize_per_token(x)
        torch.cuda.synchronize()
        x_np = x.float().cpu().numpy()
        p_r, s_r, d_r = R.quantize_per_token(x_np)
        ok &= compare(f"nvfp4_quantize_per_token T={T} H={H}", packed.cpu().numpy(),
                      sf.cpu().numpy(), dec.cpu().numpy(), p_r, s_r, d_r, x_np)

    print("ALL PASS" if ok else "SOME CHECKS FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
