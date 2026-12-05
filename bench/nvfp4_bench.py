"""NVFP4 vs BF16 timing for the fused GEMM collectives and the MoE dispatch (8x B300).

    make GPU=blackwell nvfp4-all gemm-rs-blackwell gemm-ar-blackwell \\
        ag-gemm-warp-specialized dispatch-gemm-blackwell
    python3 -m torch.distributed.run --standalone --nproc-per-node=8 \\
        bench/nvfp4_bench.py --op all

Both paths get the same shapes and the same launch/reset pattern; every timed
iteration is synchronized and fenced by a host barrier, then the per-rank
median is maxed over ranks. TFLOPS is per GPU and counts 2*M*N*K of the GEMM.
Weight quantization is done once outside the timer (offline in a real
deployment). Activation quantization is timed separately and printed as
"+quant": for GEMM+RS / GEMM+AR / AG+GEMM it is the per-call cost a producer
that does not already emit NVFP4 would add. For the MoE path the tokens are
quantized on their source rank before dispatch, which is part of the win
(dispatch moves ~3.6x fewer bytes), so it is shown the same way.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import torch
import torch.distributed as dist

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "bench"))
import load_module  # noqa: E402


def int_list(s: str) -> list[int]:
    return [int(v) for v in s.split(",") if v]


def host_barrier() -> None:
    t = torch.zeros(1, dtype=torch.int32)
    dist.all_reduce(t, group=CPU_GROUP)


def timed(run, reset=None, warmup: int = 5, iters: int = 20) -> float:
    """Median ms of `run` on this rank, maxed over ranks."""
    for _ in range(warmup):
        if reset:
            reset()
        torch.cuda.synchronize()
        host_barrier()
        run()
    torch.cuda.synchronize()
    samples = []
    for _ in range(iters):
        if reset:
            reset()
        torch.cuda.synchronize()
        host_barrier()
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        run()
        e.record()
        torch.cuda.synchronize()
        samples.append(s.elapsed_time(e))
    samples.sort()
    t = torch.tensor([samples[len(samples) // 2]], dtype=torch.float64)
    dist.all_reduce(t, op=dist.ReduceOp.MAX, group=CPU_GROUP)
    return float(t.item())


def line(rank, name, flops, ms_bf16, ms_fp4, ms_quant) -> None:
    if rank:
        return
    tf = lambda ms: flops / ms / 1e9  # noqa: E731
    print(f"{name:<40} BF16 {ms_bf16:8.3f} ms {tf(ms_bf16):7.0f} TF | "
          f"NVFP4 {ms_fp4:8.3f} ms {tf(ms_fp4):7.0f} TF | x{ms_bf16 / ms_fp4:5.2f} | "
          f"+quant {ms_quant:6.3f} ms", flush=True)


def randn(shape, k, seed):
    torch.manual_seed(seed)
    return (torch.randn(shape, device="cuda") / k ** 0.25).bfloat16()


def bench_gemm_rs(args, rank, W, q):
    bf = load_module.load("gemm_rs_blackwell")
    fp = load_module.load("gemm_rs_blackwell_nvfp4")
    N, K = args.n, args.k
    for M in args.rs_shapes:
        A, B = randn((M, K), K, 1 + rank), randn((N, K), K, 2 + rank)
        dbuf = dict(local_rank=rank, local_world_size=W)
        C_bf = bf.DistBuffer((M, N), dtype=torch.bfloat16, multicast=True, **dbuf)
        s_bf = bf.DistBuffer(bf.gemm_rs_blackwell_sync_shape, dtype=torch.int32, multicast=False,
                             **dbuf)
        bf.gemm_rs_blackwell_prepare(A, B, C_bf, s_bf)
        Aq, Asc, Adec = q.nvfp4_quantize(A, row_groups=W)
        Bq, Bsc, Bdec = q.nvfp4_quantize(B)
        C_fp = fp.DistBuffer((M, N), dtype=torch.bfloat16, multicast=True, **dbuf)
        s_fp = fp.DistBuffer(fp.gemm_rs_blackwell_nvfp4_sync_shape, dtype=torch.int32,
                             multicast=False, **dbuf)
        fp.gemm_rs_blackwell_nvfp4_prepare(Aq, Bq, C_fp, s_fp)
        torch.cuda.synchronize()
        host_barrier()
        t_bf = timed(lambda: bf.gemm_rs_blackwell_launch(A, B, C_bf, s_bf),
                     warmup=args.warmup, iters=args.iters)
        t_fp = timed(lambda: fp.gemm_rs_blackwell_nvfp4_launch(Aq, Asc, Adec, Bq, Bsc, Bdec,
                                                                C_fp, s_fp),
                     warmup=args.warmup, iters=args.iters)
        t_q = timed(lambda: q.nvfp4_quantize(A, row_groups=W), warmup=2, iters=args.iters)
        line(rank, f"GEMM+RS M={M} N={N} K={K}", 2 * M * N * K, t_bf, t_fp, t_q)
        del C_bf, s_bf, C_fp, s_fp
        torch.cuda.empty_cache()


def bench_ag_gemm(args, rank, W, q):
    bf = load_module.load("ag_gemm_warp_specialized")
    fp = load_module.load("ag_gemm_nvfp4")
    N, K = args.n, args.k
    dbuf = dict(local_rank=rank, local_world_size=W, multicast=True)
    for local_m in args.ag_local_m:
        x, B = randn((local_m, K), K, 3 + rank), randn((N, K), K, 4)
        A_bf = bf.DistBuffer((W, local_m, K), dtype=torch.bfloat16, **dbuf)
        A_bf.data_[rank].copy_(x)
        r_bf = bf.DistBuffer((bf.ag_gemm_warp_specialized_ready_words,), dtype=torch.int32, **dbuf)
        r_bf.data_.zero_()
        C_bf = torch.zeros((W, local_m, N), device="cuda", dtype=torch.bfloat16)

        a_shape, sc_shape = fp.ag_gemm_nvfp4_shapes(local_m, K)
        A_fp = fp.DistBuffer(tuple(a_shape), dtype=torch.uint8, **dbuf)
        A_sc = fp.DistBuffer(tuple(sc_shape), dtype=torch.uint8, **dbuf)
        A_sc.data_.zero_()
        r_fp = fp.DistBuffer((fp.ag_gemm_nvfp4_ready_words,), dtype=torch.int32, **dbuf)
        r_fp.data_.zero_()
        fp.ag_gemm_nvfp4_quantize_shard(x, A_fp, A_sc)
        Bq, Bsc, Bdec = q.nvfp4_quantize(B)
        C_fp = torch.zeros((W, local_m, N), device="cuda", dtype=torch.bfloat16)
        torch.cuda.synchronize()
        host_barrier()

        def run_bf():
            bf.ag_gemm_warp_specialized_prepare(r_bf, C_bf.size(0) * C_bf.size(1), B.size(0))
            bf.ag_gemm_warp_specialized_launch(A_bf, r_bf, B, C_bf)

        def run_fp():
            fp.ag_gemm_nvfp4_prepare(r_fp)
            fp.ag_gemm_nvfp4_launch(A_fp, A_sc, r_fp, Bq, Bsc, Bdec, C_fp)

        t_bf = timed(run_bf, warmup=args.warmup, iters=args.iters)
        t_fp = timed(run_fp, warmup=args.warmup, iters=args.iters)
        # Re-quantizing the shard in place is safe only once every peer has
        # finished pulling it, which timed() guarantees per iteration.
        t_q = timed(lambda: fp.ag_gemm_nvfp4_quantize_shard(x, A_fp, A_sc), warmup=2,
                    iters=args.iters)
        line(rank, f"AG+GEMM M={W * local_m} N={N} K={K}", 2 * W * local_m * N * K,
             t_bf, t_fp, t_q)
        del A_bf, r_bf, C_bf, A_fp, A_sc, r_fp, C_fp
        torch.cuda.empty_cache()


def bench_gemm_ar(args, rank, W, q):
    bf = load_module.load("gemm_ar_blackwell")
    fp = load_module.load("gemm_ar_blackwell_nvfp4")
    dbuf = dict(local_rank=rank, local_world_size=W, multicast=True)
    for n in args.ar_shapes:
        M, N, K = n, n, n // W
        A, Bt = randn((M, K), K, 5 + rank), randn((N, K), K, 6 + rank)
        B_kn = Bt.T.contiguous()  # the BF16 kernel takes B as [K, N]
        Aq, Asc, Adec = q.nvfp4_quantize(A)
        Bq, Bsc, Bdec = q.nvfp4_quantize(Bt)
        state = {}
        for name, mod in (("bf", bf), ("fp", fp)):
            C = mod.DistBuffer((M, N), dtype=torch.bfloat16, **dbuf)
            Cf = mod.DistBuffer((M, N), dtype=torch.bfloat16, **dbuf)
            bar = mod.DistBuffer((2, 1024, 1024), dtype=torch.int, **dbuf)
            C.data_.zero_()
            Cf.data_.zero_()
            bar.data_.zero_()
            state[name] = [C, Cf, bar, 0]
        torch.cuda.synchronize()
        host_barrier()

        def run_bf():  # the barrier is never cleared, so epochs must keep increasing
            s = state["bf"]
            s[3] += 1
            bf.gemm_ar_intranode_blackwell(A, B_kn, s[0], s[2], s[1], s[3])

        def run_fp():
            s = state["fp"]
            s[3] += 1
            fp.gemm_ar_blackwell_nvfp4(Aq, Asc, Adec, Bq, Bsc, Bdec, s[0], s[2], s[1], s[3])

        t_bf = timed(run_bf, warmup=args.warmup, iters=args.iters)
        t_fp = timed(run_fp, warmup=args.warmup, iters=args.iters)
        t_q = timed(lambda: q.nvfp4_quantize(A), warmup=2, iters=args.iters)
        line(rank, f"GEMM+AR M={M} N={N} K={K}", 2 * M * N * K, t_bf, t_fp, t_q)
        del state
        torch.cuda.empty_cache()


def bench_moe(args, rank, W, q):
    from dispatch_gemm_blackwell_bench import (H, I, NUM_EXPERTS, ROW_BLOCK, build_choices,
                                               build_local_routes)
    bf = load_module.load("dispatch_gemm_blackwell")
    fp = load_module.load("dispatch_gemm_blackwell_nvfp4")
    for num_tokens in args.moe_shapes:
        choices = build_choices(num_tokens, args.routing, rank)
        pull, padded, _, actual_rows = build_local_routes(choices, rank, W)
        local_tokens, local_experts, Np = num_tokens // W, NUM_EXPERTS // W, pull.size(0)
        dbuf = dict(local_rank=rank, local_world_size=W, multicast=False, backing="vmm")

        pre = bf.DistBuffer((local_tokens, H), dtype=torch.bfloat16, **dbuf)
        pre.data_.copy_(randn((local_tokens, H), H, 42 + rank))
        w = randn((local_experts, H, I), H, 100 + rank)
        post = torch.zeros((Np, H), device="cuda", dtype=torch.bfloat16)
        ready = torch.zeros(-(-Np // ROW_BLOCK), device="cuda", dtype=torch.int32)
        out = torch.empty((Np, I), device="cuda", dtype=torch.bfloat16)

        pf = fp.DistBuffer((local_tokens, H // 2), dtype=torch.uint8, **dbuf)
        ps = fp.DistBuffer((local_tokens, H // 16), dtype=torch.uint8, **dbuf)
        pd = fp.DistBuffer((local_tokens,), dtype=torch.float32, **dbuf)
        fp.moe_nvfp4_quantize_tokens(pre.data_, pf, ps, pd)
        wq, wsf, wdec = fp.moe_nvfp4_quantize_weights(w)
        s_fp4, s_sf, s_dec = fp.moe_nvfp4_post_shapes(Np)
        post_fp4 = torch.zeros(tuple(s_fp4), device="cuda", dtype=torch.uint8)
        post_sf = torch.zeros(tuple(s_sf), device="cuda", dtype=torch.uint8)
        post_dec = torch.zeros(tuple(s_dec), device="cuda", dtype=torch.float32)
        torch.cuda.synchronize()
        host_barrier()

        def run_bf():
            bf.moe_dispatch_gemm_blackwell(pre, post, pull, ready, w, out, padded,
                                           num_dispatch_sms=args.dispatch_sms,
                                           num_gemm_sms=args.gemm_sms)

        def run_fp():
            fp.moe_dispatch_gemm_blackwell_nvfp4(
                pf, ps, pd, post_fp4, post_sf, post_dec, pull, ready, wq, wsf, wdec, out, padded,
                num_dispatch_sms=args.dispatch_sms, num_gemm_sms=args.gemm_sms)

        t_bf = timed(run_bf, ready.zero_, args.warmup, args.iters)
        t_fp = timed(run_fp, ready.zero_, args.warmup, args.iters)
        t_q = timed(lambda: fp.moe_nvfp4_quantize_tokens(pre.data_, pf, ps, pd), None, 2,
                    args.iters)
        rows = torch.tensor([actual_rows], dtype=torch.float64)
        dist.all_reduce(rows, op=dist.ReduceOp.MAX, group=CPU_GROUP)
        line(rank, f"MoE Dispatch+GEMM tokens={num_tokens} {args.routing}",
             2 * rows.item() * H * I, t_bf, t_fp, t_q)
        del pre, w, post, out, pf, ps, pd, wq, wsf, post_fp4, post_sf, post_dec
        torch.cuda.empty_cache()


CPU_GROUP = None


def main() -> int:
    global CPU_GROUP
    p = argparse.ArgumentParser()
    p.add_argument("--op", choices=("all", "gemm_rs", "ag_gemm", "gemm_ar", "moe"), default="all")
    p.add_argument("--rs-shapes", type=int_list, default=[4096, 8192, 16384, 32768])
    p.add_argument("--ag-local-m", type=int_list, default=[512, 1024, 2048, 4096])
    p.add_argument("--ar-shapes", type=int_list, default=[4096, 8192, 16384, 32768])
    p.add_argument("--moe-shapes", type=int_list, default=[8192, 16384, 32768, 65536])
    p.add_argument("--n", type=int, default=8192)
    p.add_argument("--k", type=int, default=8192)
    p.add_argument("--routing", choices=("uniform", "multinomial"), default="multinomial")
    p.add_argument("--dispatch-sms", type=int, default=24)
    p.add_argument("--gemm-sms", type=int, default=124)
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--iters", type=int, default=20)
    args = p.parse_args()

    rank = int(os.environ["LOCAL_RANK"])
    W = int(os.environ.get("LOCAL_WORLD_SIZE", os.environ["WORLD_SIZE"]))
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", device_id=torch.device(f"cuda:{rank}"))
    CPU_GROUP = dist.new_group(backend="gloo")
    q = load_module.load("nvfp4_quantize")
    if rank == 0:
        print(f"world={W}  {torch.cuda.get_device_name()}  (times: median per rank, max over ranks)")
    for op, fn in (("gemm_rs", bench_gemm_rs), ("ag_gemm", bench_ag_gemm),
                   ("gemm_ar", bench_gemm_ar), ("moe", bench_moe)):
        if args.op in (op, "all"):
            fn(args, rank, W, q)
            time.sleep(1)
    dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    sys.exit(main())
