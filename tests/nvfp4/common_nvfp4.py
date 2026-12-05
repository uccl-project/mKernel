"""Shared helpers for the NVFP4 GPU tests and benchmarks (torch on the GPU,
checked against the NumPy oracle in nvfp4_ref.py)."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(HERE))
import load_module  # noqa: E402
import nvfp4_ref as R  # noqa: E402

_E2M1 = None
_E4M3 = None


def luts(device):
    global _E2M1, _E4M3
    if _E2M1 is None or _E2M1.device != torch.device(device):
        _E2M1 = torch.from_numpy(R.E2M1_LUT).to(device)
        _E4M3 = torch.from_numpy(np.nan_to_num(R.E4M3_LUT, nan=0.0)).to(device)
    return _E2M1, _E4M3


def unswizzle(sf_swizzled: torch.Tensor, rows: int, K: int) -> torch.Tensor:
    """Swizzled scale bytes (any shape, one group) -> linear uint8 [rows, K/16]."""
    off = torch.from_numpy(R.swizzle_offsets(rows, K)).to(sf_swizzled.device)
    return sf_swizzled.reshape(-1)[off]


def dequant(packed: torch.Tensor, sf_linear: torch.Tensor, dec) -> torch.Tensor:
    """packed u8 [R, K/2], sf u8 [R, K/16], dec (fp32 tensor [1] / [R] or float) -> fp32 [R, K]."""
    e2m1, e4m3 = luts(packed.device)
    rows = packed.shape[0]
    codes = torch.stack([packed & 0xF, packed >> 4], dim=-1).reshape(rows, -1).long()
    vals = e2m1[codes]
    K = vals.shape[1]
    scale = e4m3[sf_linear.long()]
    out = (vals.view(rows, K // 16, 16) * scale.unsqueeze(-1)).view(rows, K)
    if isinstance(dec, torch.Tensor):
        dec = dec.float().reshape(-1, 1) if dec.numel() > 1 else dec.float().reshape(1, 1)
    return out * dec


def rel_err(a: torch.Tensor, b: torch.Tensor) -> float:
    a = a.double()
    b = b.double()
    return float((a - b).norm() / b.norm().clamp_min(1e-30))


def self_check_dequant(device="cuda") -> None:
    """Torch dequant/unswizzle == NumPy oracle on a small random case."""
    rng = np.random.default_rng(7)
    x = rng.standard_normal((200, 512)).astype(np.float32)
    p, s, d = R.quantize_tensor(x)
    ref = R.dequantize(p, s, d)
    sw = torch.from_numpy(R.swizzle(s)).to(device)
    got = dequant(torch.from_numpy(p).to(device), unswizzle(sw, 200, 512), float(d))
    assert np.array_equal(got.cpu().numpy(), ref), "torch dequant disagrees with nvfp4_ref"


def init_dist():
    rank = int(os.environ["LOCAL_RANK"])
    world = int(os.environ.get("LOCAL_WORLD_SIZE", os.environ["WORLD_SIZE"]))
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", device_id=torch.device(f"cuda:{rank}"))
    torch.backends.cuda.matmul.allow_tf32 = False
    return rank, world


def all_ok(ok: bool) -> bool:
    v = torch.tensor([int(ok)], device="cuda")
    dist.all_reduce(v, op=dist.ReduceOp.MIN)
    return bool(v.item())


def report(rank: int, name: str, out: torch.Tensor, ref_q: torch.Tensor, ref_bf16: torch.Tensor,
           tol_q: float = 1e-2, tol_gap: float = 0.02, tol_bf16: float = 0.25) -> bool:
    """Accuracy verdict for one NVFP4 op.

    err_q    : kernel vs fp32 GEMM of the dequantized operands  (kernel bugs)
    err_bf16 : kernel vs the BF16 path's reference                (format error)
    err_fmt  : dequantized reference vs the BF16 reference        (what NVFP4 costs)
    A correct kernel has err_q ~ bf16 rounding and err_bf16 ~= err_fmt.
    """
    out = out.float()
    err_q = rel_err(out, ref_q)
    err_bf16 = rel_err(out, ref_bf16)
    err_fmt = rel_err(ref_q, ref_bf16)
    finite = bool(torch.isfinite(out).all())
    ok = finite and err_q < tol_q and abs(err_bf16 - err_fmt) < tol_gap and err_bf16 < tol_bf16
    errs = torch.tensor([err_q, err_bf16, err_fmt], device="cuda", dtype=torch.float64)
    dist.all_reduce(errs, op=dist.ReduceOp.MAX)
    ok = all_ok(ok)
    if rank == 0:
        e = errs.tolist()
        print(f"{'PASS' if ok else 'FAIL'}  {name}: rel_err vs dequant-ref={e[0]:.2e} "
              f"vs BF16={e[1]:.4f} (NVFP4 format alone {e[2]:.4f})", flush=True)
    return ok


def load(name: str):
    return load_module.load(name)
