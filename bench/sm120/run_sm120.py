#!/usr/bin/env python3
"""Correctness check + timing for the SM120 (RTX 6000D) PCIe kernels.

Launch one process per GPU, one host, e.g.:

    bench/sm120/run_local.sh bench/sm120/run_sm120.py gemm_rs --check

On a two-socket 8-GPU host add --vnode 4 (the two sockets act as two nodes).
Shapes and semantics match bench/nccl_baseline_bench.py, so the NCCL numbers
from that script are the baseline for the same `--shapes`.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import torch
import torch.distributed as dist

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent.parent / "build"))
import mkernel_sm120 as mk  # noqa: E402
from check_util import (add_stress_args, add_vnode_args, bad, burst, errors,  # noqa: E402
                        merge_stress, node_peer_ip, stress, time_loop, topology)

DEFAULT_SHAPES = {
    "gemm_rs": [2048, 4096, 8192, 16384],
    "gemm_ar": [2048, 4096, 8192, 16384],
    "ag_gemm": [4096, 8192, 16384, 24576],
}
CHECK_SHAPES = {"gemm_rs": [2048], "gemm_ar": [2048], "ag_gemm": [4096]}


class _CudaArray:
    """Wrap a raw device pointer so torch.as_tensor can view it (no copy)."""

    def __init__(self, ptr, shape):
        self.__cuda_array_interface__ = {
            "data": (int(ptr), False),
            "shape": tuple(shape),
            "typestr": "<f2",  # reinterpreted as bf16 below
            "version": 3,
        }


def view_bf16(ptr, shape):
    t = torch.as_tensor(_CudaArray(ptr, shape), device="cuda")
    return t.view(torch.bfloat16)


def parse():
    p = argparse.ArgumentParser()
    p.add_argument("op", choices=["gemm_rs", "gemm_ar", "ag_gemm", "gemm"])
    p.add_argument("--shapes", default=None, help="comma list of M")
    p.add_argument("--check", action="store_true", help="correctness only, small shapes")
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--iters", type=int, default=10)
    p.add_argument("--num-qps", type=int, default=int(os.environ.get("MKERNEL_SM120_QPS", "4")))
    p.add_argument("--port", type=int, default=int(os.environ.get("MKERNEL_SM120_PORT", "29700")))
    p.add_argument("--save", default=str(HERE.parent / "results"))
    add_stress_args(p)
    add_vnode_args(p)
    return p.parse_args()


def shape_of(op, M, W):
    if op == "ag_gemm":  # A_local [M/W, K], B [K, N]
        return M, M // W, M
    return M, M, M // W  # gemm_rs / gemm_ar: N = M, K = M / W


def make_inputs(op, M, N, K, rank, W, off=0):
    g = torch.Generator(device="cuda")

    def rnd(shape, seed, scale):
        g.manual_seed(seed)
        return (torch.randn(shape, device="cuda", generator=g) * scale).to(torch.bfloat16)

    s = K ** -0.25
    if op == "ag_gemm":
        return rnd((M // W, K), 42 + rank + off, s), rnd((K, N), 100 + off, s)
    return rnd((M, K), 42 + rank + off, s), rnd((K, N), 100 + rank + off, s)


def reference(op, M, N, K, rank, W, off=0):
    if op == "ag_gemm":
        A = torch.cat([make_inputs(op, M, N, K, r, W, off)[0] for r in range(W)]).float()
        return (A @ make_inputs(op, M, N, K, 0, W, off)[1].float())
    acc = torch.zeros(M, N, device="cuda", dtype=torch.float32)
    for r in range(W):
        a, b = make_inputs(op, M, N, K, r, W, off)
        acc += a.float() @ b.float()
    if op == "gemm_rs":
        Ms = M // W
        return acc[rank * Ms:(rank + 1) * Ms]
    return acc


def main():
    args = parse()
    dist.init_process_group("gloo")
    rank, W = dist.get_rank(), dist.get_world_size()
    L, R, n, g, local, rail_direct = topology(args, rank, W)
    torch.cuda.set_device(local)
    if rank == 0:
        print(json.dumps(mk.probe(local)), flush=True)

    if args.op == "gemm":  # single-GPU MMA core check
        any_bad = False
        for M in [int(x) for x in (args.shapes or "4096").split(",")]:
            A = torch.randn(M, M, device="cuda").to(torch.bfloat16)
            B = torch.randn(M, M, device="cuda").to(torch.bfloat16)
            C = torch.empty(M, M, device="cuda", dtype=torch.bfloat16)
            mk.gemm(A.data_ptr(), B.data_ptr(), C.data_ptr(), M, M, M,
                    torch.cuda.current_stream().cuda_stream)
            ref = A.float() @ B.float()
            err, tile = errors(C, ref)
            any_bad |= bad(err, tile)
            st, en = torch.cuda.Event(True), torch.cuda.Event(True)
            st.record()
            for _ in range(args.iters):
                mk.gemm(A.data_ptr(), B.data_ptr(), C.data_ptr(), M, M, M,
                        torch.cuda.current_stream().cuda_stream)
            en.record()
            torch.cuda.synchronize()
            ms = st.elapsed_time(en) / args.iters
            print(f"[rank {rank}] gemm M={M} rel_err={err:.3e} tile_err={tile:.3e} "
                  f"{'FAILED' if bad(err, tile) else 'ok'} {ms:.3f} ms "
                  f"{2 * M ** 3 / ms / 1e9:.1f} TFLOPS", flush=True)
        verdicts = [None] * W
        dist.all_gather_object(verdicts, any_bad)
        dist.destroy_process_group()
        sys.exit(1 if any(verdicts) else 0)

    peer_ip = "" if rail_direct else node_peer_ip(rank, W, L, R, n, g)
    any_failed = False

    shapes = ([int(x) for x in args.shapes.split(",")] if args.shapes
              else (CHECK_SHAPES if args.check else DEFAULT_SHAPES)[args.op])
    results = []
    for si, M in enumerate(shapes):
        M_, N, K = shape_of(args.op, M, W)
        ctx = mk.Ctx(args.op, M_, N, K, L, g, R, n, local, peer_ip,
                     args.port + si * 16 + local, args.num_qps, rail_direct)
        handles = [None] * W
        dist.all_gather_object(handles, ctx.ipc_handle())
        ctx.open_peers(handles[n * L:(n + 1) * L])
        if rail_direct:
            ctx.open_rail(handles[(1 - n) * L + g])
        A, B = make_inputs(args.op, M_, N, K, rank, W)
        if args.op == "gemm_rs":
            out = torch.empty(M_ // W, N, device="cuda", dtype=torch.bfloat16)
        elif args.op == "ag_gemm":
            out = torch.empty(M_, N, device="cuda", dtype=torch.bfloat16)
        else:
            out = None
        stream = torch.cuda.current_stream()

        def step():
            ctx.prepare()
            dist.barrier()
            ctx.commit()
            st, en = torch.cuda.Event(True), torch.cuda.Event(True)
            st.record(stream)
            ctx.launch(A.data_ptr(), B.data_ptr(), out.data_ptr() if out is not None else 0,
                       stream.cuda_stream)
            en.record(stream)
            en.synchronize()
            return st.elapsed_time(en)

        step()
        res = view_bf16(ctx.c_ptr(), (M_, N)) if args.op == "gemm_ar" else out
        if args.op == "gemm_ar":  # checks and NaN poisoning need a view, not a copy
            assert res.data_ptr() == ctx.c_ptr()
        need_ref = args.check or args.stress or M_ <= 4096
        ref = reference(args.op, M_, N, K, rank, W) if need_ref else None
        err = tile = None
        if ref is not None:
            err, tile = errors(res, ref)
        for _ in range(args.warmup):
            step()
        times = [step() for _ in range(args.iters)]
        ms = sum(times) / len(times)

        def launch(ab, o):  # o = None: GEMM+AR, whose result lives in the arena
            ctx.launch(ab[0].data_ptr(), ab[1].data_ptr(), o.data_ptr() if o is not None else 0,
                       stream.cuda_stream)

        loop_ms = loop_nb = None
        if args.loop:  # back to back, as the torch+NCCL baseline is timed
            run1 = lambda: launch((A, B), out)  # noqa: E731
            loop_ms = time_loop(ctx, run1, stream, args.iters, True)
            if ctx.info()["rail"] != "rdma":
                loop_nb = time_loop(ctx, run1, stream, args.iters, False)
        if ref is not None:  # the last timed iteration as well as the first
            e2, t2 = errors(res, ref)
            err, tile = max(err, e2), max(tile, t2)
        rank_bad = ref is not None and bad(err, tile)

        st_res = burst_res = None
        if args.stress or args.burst:
            sets = [((A, B), ref)]
            for k in range(1, args.sets):
                sets.append((make_inputs(args.op, M_, N, K, rank, W, 1000 * k),
                             reference(args.op, M_, N, K, rank, W, 1000 * k)))
            if args.stress:
                st_res = stress(ctx, sets, lambda ab: launch(ab, out), res, args.stress,
                                args.jitter_us, rank)
                rank_bad |= st_res["bad_iters"] > 0
            if args.burst:
                def into(ab, o):
                    if out is None:  # copy the arena result before the next launch overwrites it
                        launch(ab, None)
                        o.copy_(res)
                    else:
                        launch(ab, o)

                outs = [torch.empty_like(res) for _ in range(args.burst)]
                burst_res = burst(ctx, sets, into, outs, 10, args.jitter_us, rank)
                rank_bad |= burst_res["bad_iters"] > 0
                del outs
        if rank_bad:
            print(f"[rank {rank}] FAILED M={M} rel_err={err:.3e} tile_err={tile:.3e} "
                  f"stress={st_res}", flush=True)

        all_ms = [None] * W
        dist.all_gather_object(all_ms, (ms, err, tile, rank_bad, st_res, loop_ms, loop_nb, burst_res))
        any_failed |= any(x[3] for x in all_ms)
        if rank == 0:
            errs = [x[1] for x in all_ms if x[1] is not None]
            tiles = [x[2] for x in all_ms if x[2] is not None]
            row = {"op": args.op, "M": M, "N": N, "K": K, "world": W, "nodes": R,
                   "ms": max(x[0] for x in all_ms),
                   "loop_ms": max(x[5] for x in all_ms) if args.loop else None,
                   "loop_nobarrier_ms": max(x[6] for x in all_ms) if loop_nb is not None else None,
                   "iters": args.iters, "warmup": args.warmup,
                   "max_rel_err": max(errs) if errs else None,
                   "max_tile_err": max(tiles) if tiles else None,
                   "verified": bool(errs), "pass": (not any(x[3] for x in all_ms)) if errs else None,
                   "stress": merge_stress([x[4] for x in all_ms]),
                   "burst": merge_stress([x[7] for x in all_ms]), "info": ctx.info()}
            results.append(row)
            print(json.dumps(row), flush=True)
        # Unmap peers everywhere before anyone frees an arena.
        torch.cuda.synchronize()
        dist.barrier()
        ctx.close_peers()
        dist.barrier()
        del ctx
        dist.barrier()

    if rank == 0 and not args.check:
        Path(args.save).mkdir(parents=True, exist_ok=True)
        out_path = Path(args.save) / f"sm120_{args.op}_{R}x{L}{'_vnode' if rail_direct else ''}.json"
        out_path.write_text(json.dumps(results, indent=2))
        print(f"saved {out_path}")
    dist.destroy_process_group()
    if any_failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
