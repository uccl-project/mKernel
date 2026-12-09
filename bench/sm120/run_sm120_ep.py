#!/usr/bin/env python3
"""Correctness + timing for the SM120 MoE and ring-attention kernels
(Dispatch+GEMM, Dispatch+FFN+Combine, ring attention) on PCIe nodes.

Launch one process per GPU, one host, e.g.:

    bench/sm120/run_local.sh bench/sm120/run_sm120_ep.py dispatch_gemm --check

On a two-socket 8-GPU host add --vnode 4 (the two sockets act as two nodes).

Shapes follow the main-repo benches: dispatch_gemm / ffn_combine take global
token counts (default 8192..131072, H=7168, I=2048, 256 experts, top-8);
ring_attn takes the per-GPU sequence length (default 768..12288, B=4, 16
heads, D=128, non-causal). NCCL baselines with the same shapes:
bench/nccl_baseline_bench.py {dispatch_gemm, ring_attention} and
bench/baseline_glu_combine.py (see README.sm120.md).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent.parent / "build"))
import mkernel_sm120 as mk  # noqa: E402
from moe_tables import MoeLayout, build_routing, routing_weights  # noqa: E402
from check_util import (add_stress_args, add_vnode_args, bad, burst, errors,  # noqa: E402
                        merge_stress, node_peer_ip, stress, time_loop, topology)

DEFAULT_SHAPES = {
    "dispatch_gemm": [8192, 16384, 32768, 65536, 131072],
    "ffn_combine": [8192, 16384, 32768, 65536, 131072],
    "ring_attn": [768, 1536, 3072, 6144, 12288],
}
CHECK_SHAPES = {"dispatch_gemm": [8192], "ffn_combine": [8192], "ring_attn": [768]}
BATCH, HEADS, D_HEAD = 4, 16, 128


def parse():
    p = argparse.ArgumentParser()
    p.add_argument("op", choices=list(DEFAULT_SHAPES))
    p.add_argument("--shapes", default=None)
    p.add_argument("--check", action="store_true", help="correctness only, small shapes")
    p.add_argument("--H", type=int, default=None, help="hidden (default 7168; 1024 with --check for ffn)")
    p.add_argument("--I", type=int, default=None, help="intermediate (default 2048; 512 with --check for ffn)")
    p.add_argument("--experts", type=int, default=256)
    p.add_argument("--topk", type=int, default=8)
    p.add_argument("--routing", default="uniform", choices=["uniform", "multinomial"])
    p.add_argument("--waves", type=int, default=1,
                   help="cut the token blocks of every GPU into this many waves so dispatch, GEMMs "
                        "and combine of different waves overlap (1 = phase by phase)")
    p.add_argument("--comm-ctas", type=int, default=0,
                   help="dedicate this many CTAs to the data-movement tasks (0 = one shared queue)")
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--iters", type=int, default=10)
    p.add_argument("--num-qps", type=int, default=int(os.environ.get("MKERNEL_SM120_QPS", "4")))
    p.add_argument("--port", type=int, default=int(os.environ.get("MKERNEL_SM120_PORT", "29700")))
    p.add_argument("--save", default=str(HERE.parent / "results"))
    add_stress_args(p)
    add_vnode_args(p)
    return p.parse_args()


def randn(shape, seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    return torch.randn(shape, device="cuda", dtype=torch.bfloat16)


# ---------------------------------------------------------------------------
# MoE
# ---------------------------------------------------------------------------
def moe_inputs(op, G, T_loc, E, H, I, off=0):
    tok = randn((T_loc, H), 42 + G + off) / (H ** 0.25)
    if op == "dispatch_gemm":
        return tok, randn((E, H, I), 100 + G + off) / (H ** 0.25), None
    return (tok, randn((E, H, 2 * I), 100 + G + off) * (H ** -0.5),
            randn((E, I, H), 200 + G + off) * (I ** -0.5))


def moe_reference(op, lay, tab, G, W, T_loc, E, H, I, wts, off=0):
    if op == "dispatch_gemm":
        all_tok = torch.cat([moe_inputs(op, r, T_loc, E, H, I, off)[0] for r in range(W)]).float()
        Wt = moe_inputs(op, G, T_loc, E, H, I, off)[1].float()
        rc = torch.from_numpy(tab["row_contrib"]).cuda()
        live = rc >= 0
        post = torch.zeros(tab["rows"], H, device="cuda")
        post[live] = all_tok[rc[live] // lay.topk]
        out = torch.empty(tab["rows"], I, device="cuda")
        rbe = tab["rb_expert"]
        for rb in range(len(rbe)):
            out[rb * 128:(rb + 1) * 128] = post[rb * 128:(rb + 1) * 128] @ Wt[int(rbe[rb])]
        return out
    # ffn_combine: y_out[t] = sum_k w[t,k] * FFN_{ex[t,k]}(x_t) for my tokens
    x = moe_inputs(op, G, T_loc, E, H, I, off)[0].float()
    sel = lay.og == G
    t_loc = torch.from_numpy(lay.tg[sel] - G * T_loc).cuda()
    eg = lay.eg[sel]
    el = torch.from_numpy(lay.el[sel]).cuda()
    w = torch.from_numpy(wts[lay.tg[sel] * lay.topk + lay.kk[sel]]).cuda()
    y = torch.zeros(T_loc, H, device="cuda")
    for src in np.unique(eg):
        m = torch.from_numpy(eg == src).cuda()
        _, W1, W2 = moe_inputs(op, int(src), T_loc, E, H, I, off)
        for e in torch.unique(el[m]).tolist():
            mm = m & (el == e)
            h = x[t_loc[mm]] @ W1[e].float()
            a = F.silu(h[:, :I]) * h[:, I:]
            y.index_add_(0, t_loc[mm], (a @ W2[e].float()) * w[mm][:, None])
        del W1, W2
    return y


def dev_i32(a):
    return torch.from_numpy(np.ascontiguousarray(a, dtype=np.int32)).cuda()


def run_moe(args, rank, W, topo, peer_ip, shapes):
    L, R, n, g, local, rail_direct = topo
    check_small = args.check and args.op == "ffn_combine"
    H = args.H or (1024 if check_small else 7168)
    I = args.I or (512 if check_small else 2048)
    E = args.experts // W
    assert args.experts % W == 0, "experts must divide the world size"
    results, any_failed = [], False
    for si, T_glob in enumerate(shapes):
        assert T_glob % W == 0
        T_loc = T_glob // W
        ex = build_routing(T_glob, args.experts, args.topk, args.routing, seed=T_glob)
        lay = MoeLayout(ex, W, L, R, T_loc, E, waves=args.waves)
        tab = lay.for_gpu(rank)
        ffn = args.op == "ffn_combine"
        sched, nA = lay.schedule(tab, rank, ffn, I // 128, H // 128, split=args.comm_ctas > 0)
        wts = routing_weights(T_glob, args.topk).reshape(-1)
        names = ["rb_expert", "rb_dep", "row_src", "ptask", "psrc"]
        if R == 2:
            names += ["mir_ptr", "mir_rows"]
        if ffn:
            names += ["u_rows", "u_dest", "uw_ptr", "red_dep_ptr", "red_dep", "wave_tb", "tok_slots"]
            if R == 2:
                names.append("fwd_slots")
        keep = {k: dev_i32(tab[k]) for k in names}
        keep["sched"] = dev_i32(sched)
        if ffn:
            rc = tab["row_contrib"]
            keep["row_w"] = torch.from_numpy(
                np.where(rc >= 0, wts[np.maximum(rc, 0)], 0).astype(np.float32)).cuda()
        ctx = mk.MoeCtx(args.op, H, I, T_loc, args.topk, lay.cap_rows, lay.cap_chunks, lay.npl,
                        lay.npr, lay.Q, tab["rows"], L, g, R, n, local, peer_ip,
                        args.port + si * 16 + local, args.num_qps, rail_direct)
        handles = [None] * W
        dist.all_gather_object(handles, ctx.ipc_handle())
        ctx.open_peers(handles[n * L:(n + 1) * L])
        if rail_direct:
            ctx.open_rail(handles[(1 - n) * L + g])
        ctx.set_tables({k: (v.data_ptr() if v.numel() else 0) for k, v in keep.items()},
                       len(sched), nA, args.comm_ctas)
        tok, W1, W2 = moe_inputs(args.op, rank, T_loc, E, H, I)
        out = torch.zeros((tab["rows"], I) if args.op == "dispatch_gemm" else (T_loc, H),
                          device="cuda", dtype=torch.bfloat16)
        stream = torch.cuda.current_stream()

        def step():
            ctx.prepare()
            dist.barrier()
            ctx.commit()
            st, en = torch.cuda.Event(True), torch.cuda.Event(True)
            st.record(stream)
            ctx.launch(tok.data_ptr(), W1.data_ptr(), W2.data_ptr() if W2 is not None else 0,
                       out.data_ptr() if out.numel() else 0, stream.cuda_stream)
            en.record(stream)
            en.synchronize()
            return st.elapsed_time(en)

        step()
        err = tile = ref = None
        if args.check or args.stress or T_glob <= 8192:
            ref = moe_reference(args.op, lay, tab, rank, W, T_loc, E, H, I, wts)
            err, tile = errors(out, ref)
        for _ in range(args.warmup):
            step()
        times = [step() for _ in range(args.iters)]
        ms = sum(times) / len(times)
        def launch(x, o):
            ctx.launch(x[0].data_ptr(), x[1].data_ptr(), x[2].data_ptr() if x[2] is not None else 0,
                       o.data_ptr() if o.numel() else 0, stream.cuda_stream)

        loop_ms = loop_nb = None
        if args.loop:
            run1 = lambda: launch((tok, W1, W2), out)  # noqa: E731
            loop_ms = time_loop(ctx, run1, stream, args.iters, True)
            if ctx.info()["rail"] != "rdma":
                loop_nb = time_loop(ctx, run1, stream, args.iters, False)
        if ref is not None:  # the last timed iteration as well as the first
            e2, t2 = errors(out, ref)
            err, tile = max(err, e2), max(tile, t2)
        rank_bad = ref is not None and bad(err, tile)

        st_res = burst_res = None
        if args.stress or args.burst:
            sets = [((tok, W1, W2), ref)]
            for k in range(1, args.sets):
                sets.append((moe_inputs(args.op, rank, T_loc, E, H, I, 1000 * k),
                             moe_reference(args.op, lay, tab, rank, W, T_loc, E, H, I, wts,
                                           1000 * k)))
            if args.stress:
                st_res = stress(ctx, sets, lambda x: launch(x, out), out, args.stress,
                                args.jitter_us, rank)
                rank_bad |= st_res["bad_iters"] > 0
            if args.burst:
                outs = [torch.empty_like(out) for _ in range(args.burst)]
                burst_res = burst(ctx, sets, launch, outs, 10, args.jitter_us, rank)
                rank_bad |= burst_res["bad_iters"] > 0
                del outs
            del sets
        if rank_bad:
            print(f"[rank {rank}] FAILED T={T_glob} rel_err={err:.3e} tile_err={tile:.3e} "
                  f"stress={st_res}", flush=True)

        allr = [None] * W
        dist.all_gather_object(allr, (ms, err, tile, rank_bad, st_res, tab["rows"], loop_ms,
                                      loop_nb, burst_res))
        any_failed |= any(x[3] for x in allr)
        if rank == 0:
            errs = [x[1] for x in allr if x[1] is not None]
            tiles = [x[2] for x in allr if x[2] is not None]
            row = {"op": args.op, "tokens": T_glob, "H": H, "I": I, "experts": args.experts,
                   "topk": args.topk, "routing": args.routing, "world": W, "nodes": R,
                   "ms": max(x[0] for x in allr),
                   "loop_ms": max(x[6] for x in allr) if args.loop else None,
                   "loop_nobarrier_ms": max(x[7] for x in allr) if loop_nb is not None else None,
                   "iters": args.iters, "warmup": args.warmup,
                   "max_rel_err": max(errs) if errs else None,
                   "max_tile_err": max(tiles) if tiles else None,
                   "verified": bool(errs), "pass": (not any(x[3] for x in allr)) if errs else None,
                   "stress": merge_stress([x[4] for x in allr]),
                   "burst": merge_stress([x[8] for x in allr]),
                   "max_rows": max(x[5] for x in allr), "waves": lay.Q,
                   "comm_ctas": args.comm_ctas, "dedup": lay.stats(H), "info": ctx.info()}
            results.append(row)
            print(json.dumps(row), flush=True)
        torch.cuda.synchronize()
        dist.barrier()
        ctx.close_peers()
        dist.barrier()
        del ctx, ref
        dist.barrier()
    return results, any_failed


# ---------------------------------------------------------------------------
# Ring attention
# ---------------------------------------------------------------------------
def attn_inputs(r, S, off=0):
    s = D_HEAD ** -0.25
    shp = (BATCH, HEADS, S, D_HEAD)
    return (randn(shp, 42 + r + off) * s, randn(shp, 100 + r + off) * s,
            randn(shp, 200 + r + off) * s)


def attn_reference(q, S, W, off=0):
    ks, vs = zip(*[attn_inputs(r, S, off)[1:] for r in range(W)])
    return F.scaled_dot_product_attention(q.float(), torch.cat(ks, 2).float(),
                                          torch.cat(vs, 2).float())


def run_attn(args, rank, W, topo, peer_ip, shapes):
    L, R, n, g, local, rail_direct = topo
    results, any_failed = [], False
    BH = BATCH * HEADS
    for si, S in enumerate(shapes):
        ctx = mk.AttnCtx(BH, S, L, g, R, n, local, peer_ip, args.port + si * 16 + local,
                         args.num_qps, rail_direct)
        handles = [None] * W
        dist.all_gather_object(handles, ctx.ipc_handle())
        ctx.open_peers(handles[n * L:(n + 1) * L])
        if rail_direct:
            ctx.open_rail(handles[(1 - n) * L + g])
        q, k, v = attn_inputs(rank, S)
        o = torch.empty_like(q)
        stream = torch.cuda.current_stream()

        def step():
            ctx.prepare()
            dist.barrier()
            ctx.commit()
            st, en = torch.cuda.Event(True), torch.cuda.Event(True)
            st.record(stream)
            ctx.launch(q.data_ptr(), k.data_ptr(), v.data_ptr(), o.data_ptr(), stream.cuda_stream)
            en.record(stream)
            en.synchronize()
            return st.elapsed_time(en)

        step()
        err = tile = ref = None
        if args.check or args.stress or S <= 1536:
            ref = attn_reference(q, S, W)
            err, tile = errors(o, ref)
        for _ in range(args.warmup):
            step()
        times = [step() for _ in range(args.iters)]
        ms = sum(times) / len(times)

        def launch(x, out):
            ctx.launch(x[0].data_ptr(), x[1].data_ptr(), x[2].data_ptr(), out.data_ptr(),
                       stream.cuda_stream)

        loop_ms = loop_nb = None
        if args.loop:
            run1 = lambda: launch((q, k, v), o)  # noqa: E731
            loop_ms = time_loop(ctx, run1, stream, args.iters, True)
            if ctx.info()["rail"] != "rdma":
                loop_nb = time_loop(ctx, run1, stream, args.iters, False)
        if ref is not None:  # the last timed iteration as well as the first
            e2, t2 = errors(o, ref)
            err, tile = max(err, e2), max(tile, t2)
        rank_bad = ref is not None and bad(err, tile)

        st_res = burst_res = None
        if args.stress or args.burst:
            sets = [((q, k, v), ref)]
            for j in range(1, args.sets):
                qkv = attn_inputs(rank, S, 1000 * j)
                sets.append((qkv, attn_reference(qkv[0], S, W, 1000 * j)))
            if args.stress:
                st_res = stress(ctx, sets, lambda x: launch(x, o), o, args.stress,
                                args.jitter_us, rank)
                rank_bad |= st_res["bad_iters"] > 0
            if args.burst:
                outs = [torch.empty_like(o) for _ in range(args.burst)]
                burst_res = burst(ctx, sets, launch, outs, 10, args.jitter_us, rank)
                rank_bad |= burst_res["bad_iters"] > 0
                del outs
            del sets
        if rank_bad:
            print(f"[rank {rank}] FAILED S={S} rel_err={err:.3e} tile_err={tile:.3e} "
                  f"stress={st_res}", flush=True)

        allr = [None] * W
        dist.all_gather_object(allr, (ms, err, tile, rank_bad, st_res, loop_ms, loop_nb, burst_res))
        any_failed |= any(x[3] for x in allr)
        if rank == 0:
            errs = [x[1] for x in allr if x[1] is not None]
            tiles = [x[2] for x in allr if x[2] is not None]
            row = {"op": "ring_attn", "seq_per_dev": S, "batch": BATCH, "heads": HEADS,
                   "d": D_HEAD, "world": W, "nodes": R, "ms": max(x[0] for x in allr),
                   "loop_ms": max(x[5] for x in allr) if args.loop else None,
                   "loop_nobarrier_ms": max(x[6] for x in allr) if loop_nb is not None else None,
                   "iters": args.iters, "warmup": args.warmup,
                   "max_rel_err": max(errs) if errs else None,
                   "max_tile_err": max(tiles) if tiles else None,
                   "verified": bool(errs), "pass": (not any(x[3] for x in allr)) if errs else None,
                   "stress": merge_stress([x[4] for x in allr]),
                   "burst": merge_stress([x[7] for x in allr]), "info": ctx.info()}
            results.append(row)
            print(json.dumps(row), flush=True)
        torch.cuda.synchronize()
        dist.barrier()
        ctx.close_peers()
        dist.barrier()
        del ctx, ref
        dist.barrier()
    return results, any_failed


def main():
    args = parse()
    dist.init_process_group("gloo")
    rank, W = dist.get_rank(), dist.get_world_size()
    topo = topology(args, rank, W)
    L, R, n, g, local, rail_direct = topo
    torch.cuda.set_device(local)
    peer_ip = "" if rail_direct else node_peer_ip(rank, W, L, R, n, g)
    shapes = ([int(x) for x in args.shapes.split(",")] if args.shapes
              else (CHECK_SHAPES if args.check else DEFAULT_SHAPES)[args.op])
    if args.op == "ring_attn":
        results, any_failed = run_attn(args, rank, W, topo, peer_ip, shapes)
    else:
        results, any_failed = run_moe(args, rank, W, topo, peer_ip, shapes)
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
