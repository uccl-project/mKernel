"""Pass/fail criteria, stress loop and launch helpers shared by the SM120 runners."""
from __future__ import annotations

import os
import random
import socket
import time

import torch
import torch.distributed as dist
import torch.nn.functional as F

TOL = 2e-2       # whole output, relative Frobenius error
TOL_TILE = 5e-2  # worst 128x128 tile: one lost tile or partial must not hide in the mean


def _tile_sums(x, t):
    h, w = x.shape
    x = F.pad(x, (0, -w % t, 0, -h % t))
    return x.reshape(x.shape[0] // t, t, x.shape[1] // t, t).sum((1, 3))


def errors(res, ref, tile=128):
    """(relative error, worst-tile relative error); both inf if anything is not finite."""
    if ref.numel() == 0:
        return 0.0, 0.0
    r = ref.float()
    d = res.float() - r
    if not bool(torch.isfinite(d).all()):
        return float("inf"), float("inf")
    r2 = r.reshape(-1, r.shape[-1]).square()
    d2 = d.reshape(-1, d.shape[-1]).square()
    rel = float((d2.sum() / r2.sum().clamp_min(1e-30)).sqrt())
    rt, dt = _tile_sums(r2, tile), _tile_sums(d2, tile)
    floor = (rt.mean() * 1e-2).clamp_min(1e-30)
    return rel, float((dt / torch.maximum(rt, floor)).max().sqrt())


def bad(rel, worst_tile):
    return not (rel <= TOL and worst_tile <= TOL_TILE)  # NaN counts as bad


def stress(ctx, sets, launch, out, iters, jitter_us, rank):
    """Alternate between input sets and verify every iteration.

    sets: [(inputs, reference)]; launch(inputs) runs one kernel into `out`.
    `out` is filled with NaN before each iteration, so a tile that is not written,
    or was built from the previous input set, fails. Random per-rank start delays
    widen the ordering windows between GPUs.
    """
    rng = random.Random(1000 + rank)
    n_bad, first_bad, worst, worst_tile = 0, None, 0.0, 0.0
    for it in range(iters):
        inputs, ref = sets[it % len(sets)]
        ctx.prepare()
        out.fill_(float("nan"))
        torch.cuda.synchronize()
        dist.barrier()  # nobody launches before every output is poisoned
        ctx.commit()
        time.sleep(rng.random() * jitter_us * 1e-6)
        launch(inputs)
        torch.cuda.synchronize()
        rel, tile = errors(out, ref)
        if bad(rel, tile):
            n_bad += 1
            first_bad = it if first_bad is None else first_bad
        worst, worst_tile = max(worst, rel), max(worst_tile, tile)
    return {"iters": iters, "sets": len(sets), "jitter_us": jitter_us, "bad_iters": n_bad,
            "first_bad_iter": first_bad, "worst_rel_err": worst, "worst_tile_err": worst_tile}


def merge_stress(per_rank):
    """Combine the per-rank stress() dicts into one."""
    rows = [s for s in per_rank if s is not None]
    if not rows:
        return None
    firsts = [s["first_bad_iter"] for s in rows if s["first_bad_iter"] is not None]
    return dict(rows[0], bad_iters=sum(s["bad_iters"] for s in rows),
                bad_ranks=[r for r, s in enumerate(rows) if s["bad_iters"]],
                first_bad_iter=min(firsts) if firsts else None,
                worst_rel_err=max(s["worst_rel_err"] for s in rows),
                worst_tile_err=max(s["worst_tile_err"] for s in rows))


def add_stress_args(p):
    p.add_argument("--stress", type=int, default=0, help="verify N further iterations")
    p.add_argument("--sets", type=int, default=2, help="input sets alternated by --stress")
    p.add_argument("--jitter-us", type=float, default=2000.0, help="random start delay in --stress")


def add_vnode_args(p):
    p.add_argument("--vnode", type=int, default=int(os.environ.get("MKERNEL_SM120_VNODE", "0")),
                   help="one box, two CPU sockets: run 2N GPUs as two nodes of N joined by "
                        "direct GPU-GPU rails (N = GPUs per socket; 0 = off)")


def topology(args, rank, W):
    """(L, R, n, g, device, rail_direct). Ranks are node-major.

    Without --vnode the nodes are the real hosts. With --vnode N one host's 2N
    GPUs form two virtual nodes: GPUs [0, N) and [N, 2N), rail pairs (i, i + N).
    That only pays off if the two groups sit under different CPU sockets.
    """
    local = int(os.environ.get("LOCAL_RANK", "0"))
    L = int(os.environ.get("LOCAL_WORLD_SIZE", torch.cuda.device_count()))
    if args.vnode:
        if not (L == W == 2 * args.vnode):
            raise SystemExit(f"--vnode {args.vnode} needs one host with {2 * args.vnode} ranks")
        if rank == 0 and os.environ.get("CUDA_DEVICE_ORDER") != "PCI_BUS_ID":
            print("warning: set CUDA_DEVICE_ORDER=PCI_BUS_ID so that the groups follow the sockets",
                  flush=True)
        L = args.vnode
        return L, 2, rank // L, rank % L, local, True
    R, n = W // L, rank // L
    assert rank == n * L + local, "torchrun must place ranks node-major"
    return L, R, n, local, local, False


def node_peer_ip(rank, W, L, R, n, local):
    """Address of my rail peer on the other node ("" on a single node)."""
    if R != 2:
        return ""
    my_ip = os.environ.get("MKERNEL_NODE_IP") or socket.gethostbyname(socket.gethostname())
    ips = [None] * W
    dist.all_gather_object(ips, my_ip)
    peer_ip = ips[(1 - n) * L + local]
    if peer_ip.startswith("127.") or my_ip.startswith("127.") or peer_ip == my_ip:
        raise SystemExit(f"rank {rank}: unusable node addresses (loopback or identical); "
                         "set MKERNEL_NODE_IP on each node")
    return peer_ip
