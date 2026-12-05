"""CPU self-check of the NumPy NVFP4 reference (no GPU, no torch needed).

    python3 tests/nvfp4/check_ref_cpu.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import nvfp4_ref as R  # noqa: E402


def main() -> int:
    ok = True

    def check(name: str, cond: bool, detail: str = "") -> None:
        nonlocal ok
        ok &= bool(cond)
        print(f"{'PASS' if cond else 'FAIL'}  {name} {detail}")

    # e2m1: every representable value round-trips, ties go to the even code.
    vals = np.concatenate([R.E2M1_VALUES, -R.E2M1_VALUES[1:]])
    check("e2m1 exact values", np.array_equal(R.E2M1_LUT[R.e2m1_encode(vals)], vals))
    ties = np.array([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, 7.0], np.float32)
    check("e2m1 ties to even", np.array_equal(R.E2M1_LUT[R.e2m1_encode(ties)],
                                              np.array([0, 1, 1, 2, 2, 4, 4, 6], np.float32)))

    # e4m3: all finite positive codes round-trip, saturation at 448, RNE ties.
    pos = R.E4M3_LUT[:0x7F]
    check("e4m3 exact values", np.array_equal(R.e4m3_encode(pos), np.arange(0x7F, dtype=np.uint8)))
    check("e4m3 saturates", R.E4M3_LUT[R.e4m3_encode(np.float32(1e6))] == 448.0)
    mid = np.float32((pos[8] + pos[9]) / 2)  # tie between codes 8 and 9 -> 8
    check("e4m3 tie to even", R.e4m3_encode(mid) == 8)

    # Swizzle is a bijection onto [0, bytes) for full 128-row blocks.
    rows, K = 256, 512
    off = R.swizzle_offsets(rows, K).ravel()
    check("swizzle bijective", np.array_equal(np.sort(off), np.arange(R.swizzled_bytes(rows, K))))
    sf = np.random.default_rng(1).integers(0, 127, size=(200, K // 16), dtype=np.uint8)
    check("swizzle round trip (padded rows)", np.array_equal(R.unswizzle(R.swizzle(sf), 200, K), sf))
    # The 4 scales of one (row, 64-K group) are contiguous: the MoE dispatch relies on it.
    o = R.swizzle_offsets(130, 128)
    check("4-scale groups contiguous", np.all(o[:, 1::4] == o[:, 0::4] + 1) and
          np.all(o[:, 3::4] == o[:, 0::4] + 3))

    # Quantization error on Gaussian data (per tensor and per token).
    rng = np.random.default_rng(0)
    x = rng.standard_normal((512, 1024)).astype(np.float32)
    p, s, d = R.quantize_tensor(x)
    e_t = R.rel_err(R.dequantize(p, s, d), x)
    check("per-tensor round trip", e_t < 0.12, f"rel_err={e_t:.4f}")
    x2 = x * rng.choice([1e-3, 1.0, 1e3], size=(512, 1))
    p, s, d = R.quantize_per_token(x2)
    e_k = max(R.rel_err(R.dequantize(p[i:i + 1], s[i:i + 1], d[i:i + 1]), x2[i:i + 1])
              for i in range(0, 512, 37))
    check("per-token round trip (mixed scales)", e_k < 0.12, f"max_row_rel_err={e_k:.4f}")

    # A GEMM over dequantized operands: the error a correct kernel should show vs BF16.
    a = rng.standard_normal((256, 1024)).astype(np.float32)
    b = rng.standard_normal((384, 1024)).astype(np.float32)
    pa, sa, da = R.quantize_tensor(a)
    pb, sb, db = R.quantize_tensor(b)
    c_q = R.dequantize(pa, sa, da) @ R.dequantize(pb, sb, db).T
    e_g = R.rel_err(c_q, a @ b.T)
    check("expected NVFP4 GEMM error vs full precision", e_g < 0.2, f"rel_err={e_g:.4f}")

    print("ALL PASS" if ok else "SOME CHECKS FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
