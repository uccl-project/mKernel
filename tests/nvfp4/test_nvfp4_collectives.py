"""Correctness of the NVFP4 GEMM collectives on one 8-GPU NVLink node (B300).

    make GPU=blackwell nvfp4-all
    python3 -m torch.distributed.run --standalone --nproc-per-node=8 \\
        tests/nvfp4/test_nvfp4_collectives.py --op all

For every op the output is compared with
  * the fp32 GEMM of the dequantized NVFP4 operands (catches kernel bugs:
    expect ~1e-3, bf16 rounding of the output), and
  * the BF16 path's reference on the unquantized inputs (NVFP4 format error:
    expect ~0.13 on Gaussian data, the same as the dequantized reference).
"""
from __future__ import annotations

import argparse
import sys
import time

import torch
import torch.distributed as dist

from common_nvfp4 import dequant, init_dist, load, report, self_check_dequant, unswizzle


def int_list(s: str) -> list[int]:
    return [int(v) for v in s.split(",") if v]


def deq_grouped(q, sc, dec, groups: int, rows_per_group: int, K: int) -> torch.Tensor:
    sf = torch.cat([unswizzle(sc[g], rows_per_group, K) for g in range(groups)])
    return dequant(q, sf, dec)


def sync():
    torch.cuda.synchronize()
    dist.barrier()


def test_gemm_rs(q, rank, W, M, N, K) -> bool:
    mod = load("gemm_rs_blackwell_nvfp4")
    torch.manual_seed(1000 + rank)
    A = (torch.randn((M, K), device="cuda") / K ** 0.25).bfloat16()
    B = (torch.randn((N, K), device="cuda") / K ** 0.25).bfloat16()
    Aq, Asc, Adec = q.nvfp4_quantize(A, row_groups=W)
    Bq, Bsc, Bdec = q.nvfp4_quantize(B)
    C = mod.DistBuffer((M, N), dtype=torch.bfloat16, local_rank=rank, local_world_size=W,
                       multicast=True)
    C.data_.zero_()
    sync_buf = mod.DistBuffer(mod.gemm_rs_blackwell_nvfp4_sync_shape, dtype=torch.int32,
                              local_rank=rank, local_world_size=W, multicast=False)
    mod.gemm_rs_blackwell_nvfp4_prepare(Aq, Bq, C, sync_buf)
    sync()
    mod.gemm_rs_blackwell_nvfp4_launch(Aq, Asc, Adec, Bq, Bsc, Bdec, C, sync_buf)
    sync()
    rows = M // W
    out = C.data_[rank * rows:(rank + 1) * rows]

    ref_q = deq_grouped(Aq, Asc, Adec, W, rows, K) @ dequant(Bq, unswizzle(Bsc, N, K), Bdec).T
    ref_bf = (A @ B.T).float()
    rs_q = torch.empty((rows, N), device="cuda")
    rs_bf = torch.empty((rows, N), device="cuda")
    dist.reduce_scatter_tensor(rs_q, ref_q.contiguous())
    dist.reduce_scatter_tensor(rs_bf, ref_bf.contiguous())
    return report(rank, f"GEMM+RS nvfp4 M={M} N={N} K={K}", out, rs_q, rs_bf)


def test_ag_gemm(q, rank, W, local_m, N, K, skew_ms=0) -> bool:
    mod = load("ag_gemm_nvfp4")
    a_shape, sc_shape = mod.ag_gemm_nvfp4_shapes(local_m, K)
    A = mod.DistBuffer(tuple(a_shape), dtype=torch.uint8, local_rank=rank, local_world_size=W,
                       multicast=True)
    A_sc = mod.DistBuffer(tuple(sc_shape), dtype=torch.uint8, local_rank=rank,
                          local_world_size=W, multicast=True)
    A_sc.data_.zero_()
    ready = mod.DistBuffer((mod.ag_gemm_nvfp4_ready_words,), dtype=torch.int32, local_rank=rank,
                           local_world_size=W, multicast=True)
    ready.data_.zero_()
    torch.manual_seed(2000 + rank)
    x = (torch.randn((local_m, K), device="cuda") / K ** 0.25).bfloat16()
    torch.manual_seed(3000 + rank)
    B = (torch.randn((N, K), device="cuda") / K ** 0.25).bfloat16()
    mod.ag_gemm_nvfp4_quantize_shard(x, A, A_sc)
    Bq, Bsc, Bdec = q.nvfp4_quantize(B)
    C = torch.zeros((W, local_m, N), device="cuda", dtype=torch.bfloat16)
    sync()  # every rank's shard must be written before any peer pulls it
    mod.ag_gemm_nvfp4_prepare(ready)
    # Later ranks push their shard late, so earlier ranks' kernels are already running
    # while that shard (and its decode scale) is still missing.
    time.sleep(rank * skew_ms / 1000)
    mod.ag_gemm_nvfp4_launch(A, A_sc, ready, Bq, Bsc, Bdec, C)
    sync()

    rb = -(-local_m // 128)
    shard = A_sc.data_[rank].reshape(-1)
    dec = shard[rb * (K // 64) * 512:][:4].view(torch.float32)
    deq_local = dequant(A.data_[rank], unswizzle(shard, local_m, K), dec)
    deq_all = torch.empty((W * local_m, K), device="cuda")
    dist.all_gather_into_tensor(deq_all, deq_local.contiguous())
    x_all = torch.empty((W * local_m, K), device="cuda", dtype=torch.bfloat16)
    dist.all_gather_into_tensor(x_all, x)
    ref_q = deq_all @ dequant(Bq, unswizzle(Bsc, N, K), Bdec).T
    ref_bf = (x_all @ B.T).float()
    return report(rank, f"AG+GEMM nvfp4 local_m={local_m} N={N} K={K}",
                  C.reshape(W * local_m, N), ref_q, ref_bf)


def test_gemm_ar(q, rank, W, M, N, K) -> bool:
    mod = load("gemm_ar_blackwell_nvfp4")
    torch.manual_seed(4000 + rank)
    A = (torch.randn((M, K), device="cuda") / K ** 0.25).bfloat16()
    B = (torch.randn((N, K), device="cuda") / K ** 0.25).bfloat16()
    Aq, Asc, Adec = q.nvfp4_quantize(A)
    Bq, Bsc, Bdec = q.nvfp4_quantize(B)
    mk = dict(local_rank=rank, local_world_size=W, multicast=True)
    C = mod.DistBuffer((M, N), dtype=torch.bfloat16, **mk)
    C_final = mod.DistBuffer((M, N), dtype=torch.bfloat16, **mk)
    barrier = mod.DistBuffer((2, 1024, 1024), dtype=torch.int, **mk)
    C.data_.zero_()
    C_final.data_.zero_()
    barrier.data_.zero_()
    sync()
    mod.gemm_ar_blackwell_nvfp4(Aq, Asc, Adec, Bq, Bsc, Bdec, C, barrier, C_final, 1)
    sync()

    local_q = dequant(Aq, unswizzle(Asc, M, K), Adec) @ dequant(Bq, unswizzle(Bsc, N, K), Bdec).T
    ok_local = report(rank, f"GEMM+AR nvfp4 local GEMM M={M}", C.data_, local_q,
                      (A @ B.T).float())
    ref_bf = (A @ B.T).float()
    dist.all_reduce(local_q)
    dist.all_reduce(ref_bf)
    # The all-reduce sums 8 bf16 partials, so allow more than one bf16 rounding.
    ok = report(rank, f"GEMM+AR nvfp4 M={M} N={N} K={K}", C_final.data_, local_q, ref_bf,
                tol_q=2e-2)
    return ok and ok_local


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--op", choices=("gemm_rs", "ag_gemm", "gemm_ar", "all"), default="all")
    p.add_argument("--rs-shapes", type=int_list, default=[4096, 16384],
                   help="GEMM+RS global M (N=K=4096 by default)")
    p.add_argument("--ag-local-m", type=int_list, default=[512, 1000, 2048])
    p.add_argument("--ar-shapes", type=int_list, default=[2048, 4096, 8192])
    p.add_argument("--ag-skew-ms", type=int, default=0,
                   help="AG+GEMM: rank r launches r * this many ms late")
    p.add_argument("--n", type=int, default=4096)
    p.add_argument("--k", type=int, default=4096)
    args = p.parse_args()

    rank, W = init_dist()
    if rank == 0:
        self_check_dequant()
    q = load("nvfp4_quantize")
    ok = True
    if args.op in ("gemm_rs", "all"):
        for M in args.rs_shapes:
            ok &= test_gemm_rs(q, rank, W, M, args.n, args.k)
    if args.op in ("ag_gemm", "all"):
        for m in args.ag_local_m:
            ok &= test_ag_gemm(q, rank, W, m, args.n, args.k, args.ag_skew_ms)
    if args.op in ("gemm_ar", "all"):
        for n in args.ar_shapes:
            # Same shapes as bench/gemm_ar_blackwell_bench.py: M = N = n, K = n / W.
            ok &= test_gemm_ar(q, rank, W, n, n, n // W)
    if rank == 0:
        print("ALL PASS" if ok else "SOME CHECKS FAILED", flush=True)
    dist.destroy_process_group()
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
