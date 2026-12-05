"""NumPy reference for the NVFP4 format used by mKernel's NVFP4 kernels.

Mirrors include/common/nvfp4.cuh and include/operators/nvfp4/nvfp4_quantize.cuh:

    enc_global = 6*448 / amax            (amax of the tensor, or of one token)
    sf         = e4m3_satfinite(amax16 * (1/6) * enc_global)      per 16 values
    q          = e2m1_rn_satfinite(x * enc_global / sf)
    x         ~= q * sf * dec_global
      per tensor : dec_global = amax / (6*448)
      per token  : dec_global = 1 / enc_global

Packed values: two e2m1 codes per byte, first value in the low nibble.
Swizzled scales (what tcgen05 block-scaled MMA reads, one 512 B atom per
128 rows x 64 K):

    off = (rb*(K/64) + k64)*512 + (r%32)*16 + ((r%128)//32)*4 + (k16%4)

Pure NumPy on purpose: it is checked on a CPU (tests/nvfp4/check_ref_cpu.py)
and used as the oracle by the GPU tests.
"""
from __future__ import annotations

import numpy as np

FP4_MAX = np.float32(6.0)
E4M3_MAX = np.float32(448.0)
E2M1_VALUES = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=np.float32)
# code -> value for all 16 codes (bit 3 is the sign)
E2M1_LUT = np.concatenate([E2M1_VALUES, -E2M1_VALUES]).astype(np.float32)


def _e4m3_lut() -> np.ndarray:
    vals = np.zeros(256, dtype=np.float32)
    for b in range(256):
        s = -1.0 if b & 0x80 else 1.0
        e = (b >> 3) & 0xF
        m = b & 0x7
        if e == 0xF and m == 0x7:
            vals[b] = np.nan
        elif e == 0:
            vals[b] = s * (m / 8.0) * 2.0 ** -6
        else:
            vals[b] = s * (1.0 + m / 8.0) * 2.0 ** (e - 7)
    return vals


E4M3_LUT = _e4m3_lut()
_E4M3_POS = E4M3_LUT[:0x7F]  # codes 0x00..0x7e, increasing, max 448


def e4m3_encode(v: np.ndarray) -> np.ndarray:
    """float32 >= 0 -> e4m3 byte, round to nearest even, saturate to 448."""
    v = np.minimum(np.asarray(v, dtype=np.float32), E4M3_MAX)
    v = np.maximum(v, 0.0)
    hi = np.clip(np.searchsorted(_E4M3_POS, v, side="left"), 0, 0x7E)
    lo = np.clip(hi - 1, 0, 0x7E)
    d_hi = _E4M3_POS[hi] - v
    d_lo = v - _E4M3_POS[lo]
    pick_lo = (d_lo < d_hi) | ((d_lo == d_hi) & (lo % 2 == 0))
    return np.where(pick_lo, lo, hi).astype(np.uint8)


def e2m1_encode(x: np.ndarray) -> np.ndarray:
    """float32 -> e2m1 code (uint8 0..15), RNE with saturation to +-6."""
    a = np.abs(x)
    code = ((a > 0.25).astype(np.uint8) + (a >= 0.75) + (a > 1.25) + (a >= 1.75)
            + (a > 2.5) + (a >= 3.5) + (a > 5.0)).astype(np.uint8)
    code = np.where((x < 0) & (code != 0), code | 0x8, code)
    return code.astype(np.uint8)


def pack_e2m1(codes: np.ndarray) -> np.ndarray:
    codes = codes.reshape(*codes.shape[:-1], codes.shape[-1] // 2, 2)
    return (codes[..., 0] | (codes[..., 1] << 4)).astype(np.uint8)


def unpack_e2m1(packed: np.ndarray) -> np.ndarray:
    lo = packed & 0xF
    hi = packed >> 4
    return np.stack([lo, hi], axis=-1).reshape(*packed.shape[:-1], packed.shape[-1] * 2)


def canonical_codes(packed: np.ndarray) -> np.ndarray:
    """Unpacked codes with -0 (0x8) folded to +0, for bitwise comparisons."""
    c = unpack_e2m1(packed)
    return np.where(c == 0x8, 0, c)


def _quantize_rows(x: np.ndarray, enc: np.ndarray):
    """x [R, K] float32, enc [R, 1] float32 -> (packed [R, K/2], sf bytes [R, K/16])."""
    R, K = x.shape
    blk = x.reshape(R, K // 16, 16)
    amax16 = np.abs(blk).max(axis=-1)
    sf = e4m3_encode(amax16 * np.float32(1.0 / 6.0) * enc)
    sf_f = E4M3_LUT[sf]
    enc_b = np.where(sf_f > 0, enc / np.where(sf_f > 0, sf_f, 1), 0).astype(np.float32)
    q = e2m1_encode(blk * enc_b[..., None])
    return pack_e2m1(q.reshape(R, K)), sf


def enc_from_amax(amax):
    amax = np.asarray(amax, dtype=np.float32)
    return np.where(amax > 0, (FP4_MAX * E4M3_MAX) / np.where(amax > 0, amax, 1), 1).astype(np.float32)


def quantize_tensor(x: np.ndarray):
    """Per-tensor recipe (nvfp4_quantize): returns packed, linear sf [R, K/16], dec (float)."""
    x = np.asarray(x, dtype=np.float32)
    amax = np.float32(np.abs(x).max())
    enc = enc_from_amax(amax)
    packed, sf = _quantize_rows(x, np.full((x.shape[0], 1), enc, np.float32))
    dec = np.float32(amax / (FP4_MAX * E4M3_MAX)) if amax > 0 else np.float32(1.0)
    return packed, sf, dec


def quantize_per_token(x: np.ndarray):
    """Per-token recipe (nvfp4_quantize_per_token): packed, linear sf [T, H/16], dec [T]."""
    x = np.asarray(x, dtype=np.float32)
    amax = np.abs(x).max(axis=1, keepdims=True)
    enc = enc_from_amax(amax)
    packed, sf = _quantize_rows(x, enc)
    dec = (np.float32(1.0) / enc[:, 0]).astype(np.float32)
    return packed, sf, dec


def swizzle_offsets(rows: int, K: int) -> np.ndarray:
    """[rows, K/16] -> byte offset of each scale in the swizzled layout."""
    r = np.arange(rows)[:, None]
    k16 = np.arange(K // 16)[None, :]
    k64 = k16 // 4
    num_k64 = K // 64
    return ((r // 128) * num_k64 + k64) * 512 + (r % 32) * 16 + ((r % 128) // 32) * 4 + (k16 % 4)


def swizzled_bytes(rows: int, K: int) -> int:
    return -(-rows // 128) * (K // 64) * 512


def swizzle(sf_linear: np.ndarray) -> np.ndarray:
    rows, k16 = sf_linear.shape
    K = k16 * 16
    out = np.zeros(swizzled_bytes(rows, K), dtype=np.uint8)
    out[swizzle_offsets(rows, K)] = sf_linear
    return out


def unswizzle(sf_swizzled: np.ndarray, rows: int, K: int) -> np.ndarray:
    flat = np.asarray(sf_swizzled, dtype=np.uint8).reshape(-1)
    return flat[swizzle_offsets(rows, K)]


def dequantize(packed: np.ndarray, sf_linear: np.ndarray, dec) -> np.ndarray:
    """packed [R, K/2], sf [R, K/16], dec scalar or [R] -> float32 [R, K]."""
    vals = E2M1_LUT[unpack_e2m1(packed)]
    R, K = vals.shape
    scale = E4M3_LUT[sf_linear].astype(np.float32)
    out = (vals.reshape(R, K // 16, 16) * scale[..., None]).reshape(R, K)
    dec = np.asarray(dec, dtype=np.float32)
    return out * (dec.reshape(-1, 1) if dec.ndim else dec)


def rel_err(a: np.ndarray, b: np.ndarray) -> float:
    """Relative Frobenius error ||a-b|| / ||b||."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-30))
