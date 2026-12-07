#!/usr/bin/env python3
"""torch + NCCL baselines WITH per-destination-GPU dedup, for Dispatch+GEMM and
Dispatch+FFN(SwiGLU)+Combine (the same operators and routing as run_sm120_ep.py).

The repo's own baselines (bench/nccl_baseline_bench.py, bench/baseline_glu_combine.py) send one row
per (token, expert). When several of a token's top-k experts live on one GPU that wastes
bandwidth, and a fair comparison has to give the baseline the same trick. This file does:

  dispatch   every token goes to every destination GPU at most ONCE   (uneven all_to_all_single)
  expand     on the expert GPU the received rows are gathered to one row per (token, expert)
  GEMMs      cuBLAS on those rows. `--weights shared` (default): ONE weight for all experts, the
             best case for cuBLAS (no grouping, no 128-row padding, the weight stays in L2, like
             the repo baselines) and NOT a real MoE: it is an optimistic lower bound. Distinct
             weights per expert (what mKernel uses and what a real MoE needs):
               loop     one cuBLAS matmul per expert on its rows (no padding, 64 small GEMMs)
               bmm      one batched matmul [E, Rpad, K] x [E, K, N], rows padded to the busiest
                        expert (multiple of 128); cheap for uniform routing, wasteful otherwise
               grouped  torch._grouped_mm over the expert-sorted rows (skipped if this torch
                        build or GPU has no working version)
  combine    rows are weighted and summed per (token, GPU) pair, ONE row per pair goes back
             (all_to_all_single), the owner sums the pairs of every token

so the baseline moves exactly as many bytes as the deduplicated mKernel does. The table logic
is numpy and shared by the CPU self-test (`--selftest`, fake all_to_all over W simulated ranks)
and the GPU run, which only swaps the array ops for torch ones. Tables (expert sort, padded
slots) are built on the CPU outside the timed region, like mKernel's.

GPU run, one process per GPU, e.g.

    torchrun --nproc-per-node 8 bench/sm120/baseline_dedup.py ffn_combine --routing multinomial
    torchrun --nproc-per-node 8 bench/sm120/baseline_dedup.py dispatch_gemm --check --breakdown

Output: one JSON line per shape with `ms` (back-to-back, max over ranks, like the repo baselines)
and, with --breakdown, the per-phase times of the slowest rank; `floor_ms` = all_to_all + GEMM
phases only, i.e. what a glue-free NCCL+cuBLAS implementation could not beat.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from moe_tables import build_routing, routing_weights  # noqa: E402


# ---------------------------------------------------------------------------
# tables (numpy)
# ---------------------------------------------------------------------------
class DedupTables:
    """Send / receive lists of the per-destination-GPU dedup from the GLOBAL routing.

    pair (token, GPU): all experts of one token that live on one GPU.
    Sender r: its pairs sorted by (destination GPU, token) -> send_tok[r] (local token index),
              in_splits[r][d] = pairs for GPU d.
    Receiver r: the pairs it computes, sorted by (source GPU, token) = the order in which
              all_to_all_single delivers them -> out_splits[r][s].
    Rows: one per contribution (token, expert) on r, sorted so that the rows of one pair are
          consecutive; pidx[r][row] = position of the row's pair in the received buffer,
          row_c[r][row] = global contribution id (token * topk + k), row_tok[r][row] = global token.
    """

    def __init__(self, ex, W, T_loc, E):
        T_glob, topk = ex.shape
        assert T_glob == W * T_loc
        self.W, self.T_loc, self.E, self.topk = W, T_loc, E, topk
        tg = np.repeat(np.arange(T_glob, dtype=np.int64), topk)
        kk = np.tile(np.arange(topk, dtype=np.int64), T_glob)
        eg = ex.reshape(-1) // E
        assert eg.max() < W
        pkey, pid = np.unique(tg * W + eg, return_inverse=True)
        pid = pid.reshape(-1)
        ptg, peg = pkey // W, pkey % W
        pog = ptg // T_loc
        self.n_pairs, self.n_contrib = len(ptg), len(tg)
        self.send_tok, self.in_splits = [], []
        self.out_splits, self.pidx, self.row_c, self.row_tok = [], [], [], []
        for r in range(W):
            m = np.flatnonzero(pog == r)
            o = np.lexsort((ptg[m], peg[m]))
            self.send_tok.append((ptg[m][o] % T_loc).astype(np.int64))
            self.in_splits.append(np.bincount(peg[m], minlength=W).astype(np.int64))
            m = np.flatnonzero(peg == r)
            o = np.lexsort((ptg[m], pog[m]))
            recv_pos = np.full(len(ptg), -1, dtype=np.int64)
            recv_pos[m[o]] = np.arange(len(m))
            self.out_splits.append(np.bincount(pog[m], minlength=W).astype(np.int64))
            cm = np.flatnonzero(eg == r)
            p = recv_pos[pid[cm]]
            assert (p >= 0).all()
            oc = np.lexsort((kk[cm], p))
            self.pidx.append(p[oc])
            self.row_c.append((tg[cm] * topk + kk[cm])[oc])
            self.row_tok.append(tg[cm][oc])
        for r in range(W):   # what r sends to d is what d expects from r
            for d in range(W):
                assert self.in_splits[r][d] == self.out_splits[d][r]
        # rows grouped by local expert (stable sort), for the per-expert-weight variants
        exf = ex.reshape(-1)
        self.counts, self.pidx_s, self.row_c_s, self.row_tok_s, self.row_e_s = [], [], [], [], []
        for r in range(W):
            re = exf[self.row_c[r]] % E
            o = np.argsort(re, kind="stable")
            self.counts.append(np.bincount(re, minlength=E).astype(np.int64))
            self.pidx_s.append(self.pidx[r][o])
            self.row_c_s.append(self.row_c[r][o])
            self.row_tok_s.append(self.row_tok[r][o])
            self.row_e_s.append(re[o])

    def stats(self, H=7168):
        rb = H * 2
        cross_pairs = sum(int(self.in_splits[r].sum() - self.in_splits[r][r]) for r in range(self.W))
        return dict(pairs=self.n_pairs, contrib=self.n_contrib,
                    pairs_per_token=self.n_pairs / (self.W * self.T_loc),
                    cross_gb_per_gpu=cross_pairs * rb / self.W / 1e9,
                    rows_max=max(len(p) for p in self.pidx),
                    # rows of the busiest GPU if every expert is padded to 128 rows (as mKernel
                    # does at Q=1) and if all experts are padded to the busiest one (bmm)
                    rows_pad128=max(int(((c + 127) // 128 * 128).sum()) for c in self.counts),
                    rows_bmm=max(self.E * int((c.max() + 127) // 128 * 128) for c in self.counts),
                    pairs_recv_max=max(int(s.sum()) for s in self.out_splits))


def bmm_layout(counts, row_e_s, pidx_s, wrow_s, E, mult=128):
    """Padded [E, Rpad] layout of the expert-sorted rows of one rank (bmm variant).
    Returns Rpad, slot (position of every real row), idx (gather index into the received
    buffer, pad slots read row 0), wpad (row weights, 0 in pad slots)."""
    Rpad = max(mult, int((counts.max() + mult - 1) // mult * mult))
    offs = np.cumsum(counts) - counts
    slot = row_e_s * Rpad + (np.arange(len(row_e_s)) - offs[row_e_s])
    idx = np.zeros(E * Rpad, dtype=np.int64)
    idx[slot] = pidx_s
    wpad = np.zeros(E * Rpad, dtype=np.float32)
    wpad[slot] = wrow_s
    return Rpad, slot, idx, wpad


# ---------------------------------------------------------------------------
# per-rank data flow (array API shared by numpy and torch)
# ---------------------------------------------------------------------------
def silu_np(x):
    return x / (1.0 + np.exp(-x))


class NumpyOps:
    """Array ops of the CPU self-test (float32)."""
    silu = staticmethod(silu_np)

    @staticmethod
    def zeros(shape, like):
        return np.zeros(shape, dtype=np.float32)

    @staticmethod
    def index_add(dst, idx, src):
        np.add.at(dst, idx, src)
        return dst

    @staticmethod
    def col(w):
        return np.asarray(w, dtype=np.float32)[:, None]

    @staticmethod
    def idx(a):
        return a

    @staticmethod
    def make_mm(variant, counts, E):
        """mm(A [rows, K], w3 [E, K, N]) -> [rows, N] for expert-sorted (loop) or padded (bmm) rows."""
        if variant == "loop":
            def mm(A, w3):
                out = np.zeros((A.shape[0], w3.shape[2]), dtype=np.float32)
                o = 0
                for e, c in enumerate(counts):
                    out[o:o + c] = A[o:o + c] @ w3[e]
                    o += int(c)
                return out
            return mm
        assert variant == "bmm"
        return lambda A, w3: np.matmul(A.reshape(E, -1, A.shape[1]), w3).reshape(A.shape[0], -1)


def flow_send(ops, tab_r, tokens):
    """[n_send, H]: my tokens, each once per destination GPU, ordered by (destination, token)."""
    return tokens[tab_r["send_tok"]]


def flow_expand(ops, tab_r, recv):
    """[rows, H]: one row per (token, expert) on this GPU."""
    return recv[tab_r["pidx"]]


def flow_gemm(ops, A, w1):
    return A @ w1


def flow_ffn(ops, A, w1, w2, I):
    h = A @ w1
    act = ops.silu(h[:, :I]) * h[:, I:]
    return act @ w2


def flow_ffn_e(ops, A, w1s, w2s, I, mm):
    """FFN with one weight pair per expert; mm is the grouped matmul of the variant."""
    h = mm(A, w1s)
    act = ops.silu(h[:, :I]) * h[:, I:]
    return mm(act, w2s)


def flow_pair_sums(ops, tab_r, y, n_recv, wcol):
    """Weighted rows -> one row per received pair."""
    acc = ops.zeros((n_recv, y.shape[1]), y)
    return ops.index_add(acc, tab_r["pidx"], y * wcol)


def flow_combine(ops, tab_r, back, T_loc):
    """Owner: sum of the pairs of every token."""
    acc = ops.zeros((T_loc, back.shape[1]), back)
    return ops.index_add(acc, tab_r["send_tok"], back)


def fake_all_to_all(sends, in_splits):
    """CPU all_to_all_single over len(sends) simulated ranks (uneven splits)."""
    W = len(sends)
    recvs = []
    for d in range(W):
        parts = []
        for s in range(W):
            off = int(np.sum(in_splits[s][:d]))
            parts.append(sends[s][off:off + int(in_splits[s][d])])
        recvs.append(np.concatenate(parts, 0))
    return recvs


def selftest():
    cases = [(8, 64, 4, 8, "uniform"), (8, 64, 4, 8, "multinomial"), (4, 100, 3, 3, "multinomial"),
             (8, 33, 32, 8, "multinomial"), (2, 50, 2, 2, "uniform"), (1, 40, 2, 2, "multinomial")]
    for W, T_loc, E, topk, mode in cases:
        T_glob = W * T_loc
        ex = build_routing(T_glob, W * E, topk, mode, seed=T_glob)
        tab = DedupTables(ex, W, T_loc, E)
        H, I = 12, 6
        rng = np.random.default_rng(3)
        tokens = rng.standard_normal((W, T_loc, H)).astype(np.float32)
        w1 = rng.standard_normal((H, 2 * I)).astype(np.float32) / np.sqrt(H)
        w2 = rng.standard_normal((I, H)).astype(np.float32) / np.sqrt(I)
        wts = routing_weights(T_glob, topk, 7).astype(np.float32)
        tabs = [dict(send_tok=tab.send_tok[r], pidx=tab.pidx[r]) for r in range(W)]
        ops = NumpyOps
        sends = [flow_send(ops, tabs[r], tokens[r]) for r in range(W)]
        for r in range(W):
            assert sends[r].shape[0] == tab.in_splits[r].sum()
        recvs = fake_all_to_all(sends, tab.in_splits)
        flat = tokens.reshape(-1, H)
        ysend, A_all = [], []
        for r in range(W):
            assert recvs[r].shape[0] == tab.out_splits[r].sum()
            A = flow_expand(ops, tabs[r], recvs[r])
            assert np.array_equal(A, flat[tab.row_tok[r]]), "expanded rows are not the routed tokens"
            A_all.append(A)
            # dispatch + gemm: one weight -> row i of A @ w1 is flat[tok_i] @ w1
            assert np.allclose(flow_gemm(ops, A, w1), flat[tab.row_tok[r]] @ w1, atol=1e-5)
            y = flow_ffn(ops, A, w1, w2, I)
            wc = ops.col(wts.reshape(-1)[tab.row_c[r]])
            ysend.append(flow_pair_sums(ops, tabs[r], y, recvs[r].shape[0], wc))
        backs = fake_all_to_all(ysend, tab.out_splits)
        for r in range(W):
            assert backs[r].shape[0] == tab.in_splits[r].sum()
            out = flow_combine(ops, tabs[r], backs[r], T_loc)
            tg = r * T_loc + np.arange(T_loc)
            h = tokens[r] @ w1
            ffn = (silu_np(h[:, :I]) * h[:, I:]) @ w2
            ref = wts[tg].sum(1)[:, None] * ffn   # one weight for every expert
            assert np.allclose(out, ref, atol=1e-4, rtol=1e-4), f"combine mismatch on rank {r}"
        st = tab.stats(H)
        print(f"ok W={W} T_loc={T_loc} E={E} topk={topk} {mode}: pairs/token={st['pairs_per_token']:.2f} "
              f"contrib {st['contrib']} pairs {st['pairs']}")
    selftest_experts()
    selftest_torch()
    print("baseline_dedup selftest: all passed")


def selftest_experts():
    """Distinct weights per expert: the expert-sorted (loop) and the padded (bmm) data flow must give
    out[t] = sum_k w[t,k] * FFN_{e(t,k)}(x_t), and the plain GEMM rows must be x_tok @ W1[e(row)]."""
    cases = [(8, 64, 4, 8, "uniform"), (8, 64, 4, 8, "multinomial"), (4, 100, 3, 3, "multinomial"),
             (2, 50, 2, 2, "uniform"), (1, 40, 2, 2, "multinomial")]
    ops = NumpyOps
    for W, T_loc, E, topk, mode in cases:
        T_glob = W * T_loc
        ex = build_routing(T_glob, W * E, topk, mode, seed=T_glob)
        tab = DedupTables(ex, W, T_loc, E)
        H, I = 12, 6
        rng = np.random.default_rng(5)
        tokens = rng.standard_normal((W, T_loc, H)).astype(np.float32)
        flat = tokens.reshape(-1, H)
        w1e = rng.standard_normal((W * E, H, 2 * I)).astype(np.float32) / np.sqrt(H)
        w2e = rng.standard_normal((W * E, I, H)).astype(np.float32) / np.sqrt(I)
        wts = routing_weights(T_glob, topk, 7).astype(np.float32)
        ref = np.zeros((T_glob, H), dtype=np.float32)
        for t in range(T_glob):
            for k in range(topk):
                e = int(ex[t, k])
                h = flat[t] @ w1e[e]
                ref[t] += wts[t, k] * ((silu_np(h[:I]) * h[I:]) @ w2e[e])
        st = tab.stats(H)
        assert st["rows_max"] <= st["rows_pad128"] and st["rows_max"] <= st["rows_bmm"]
        for variant in ("loop", "bmm"):
            lay = []
            for r in range(W):
                wrow = wts.reshape(-1)[tab.row_c_s[r]]
                if variant == "loop":
                    lay.append(dict(idx=tab.pidx_s[r], wcol=wrow, slot=np.arange(len(wrow))))
                else:
                    Rpad, slot, idx, wcol = bmm_layout(tab.counts[r], tab.row_e_s[r], tab.pidx_s[r], wrow, E)
                    assert len(idx) == E * Rpad and Rpad % 128 == 0 and len(idx) >= len(wrow)
                    lay.append(dict(idx=idx, wcol=wcol, slot=slot))
            mms = [ops.make_mm(variant, tab.counts[r], E) for r in range(W)]
            sends = [flow_send(ops, dict(send_tok=tab.send_tok[r]), tokens[r]) for r in range(W)]
            recvs = fake_all_to_all(sends, tab.in_splits)
            ysend = []
            for r in range(W):
                A = flow_expand(ops, dict(pidx=lay[r]["idx"]), recvs[r])
                w1l, w2l = w1e[r * E:(r + 1) * E], w2e[r * E:(r + 1) * E]
                g = mms[r](A, w1l)[lay[r]["slot"]]          # dispatch+GEMM rows (real rows only)
                want = np.einsum("nh,nhk->nk", flat[tab.row_tok_s[r]], w1e[r * E + tab.row_e_s[r]])
                assert np.allclose(g, want, atol=1e-4, rtol=1e-4), f"{variant}: gemm rows differ on rank {r}"
                y = flow_ffn_e(ops, A, w1l, w2l, I, mms[r])
                ysend.append(flow_pair_sums(ops, dict(pidx=lay[r]["idx"]), y, recvs[r].shape[0],
                                            ops.col(lay[r]["wcol"])))
            backs = fake_all_to_all(ysend, tab.out_splits)
            for r in range(W):
                out = flow_combine(ops, dict(send_tok=tab.send_tok[r]), backs[r], T_loc)
                assert np.allclose(out, ref[r * T_loc:(r + 1) * T_loc], atol=1e-4, rtol=1e-4), \
                    f"{variant}: combine mismatch on rank {r}"
        print(f"ok per-expert weights (loop, bmm) W={W} T_loc={T_loc} E={E} topk={topk} {mode}: "
              f"rows {st['rows_max']} pad128 {st['rows_pad128']} bmm {st['rows_bmm']}")


def torch_gen_experts(torch, device, ge_list, K, N, seed):
    """[len(ge_list), K, N] bf16 (fp32 on CPU), expert ge seeded by `seed + ge` so that any rank can
    regenerate any expert."""
    dt = torch.bfloat16 if device != "cpu" else torch.float32
    out = torch.empty((len(ge_list), K, N), device=device, dtype=dt)
    g = torch.Generator(device=device)
    for i, ge in enumerate(ge_list):
        g.manual_seed(seed + int(ge))
        out[i] = torch.randn((K, N), generator=g, device=device, dtype=dt) * (K ** -0.5)
    return out


def torch_make_mm(torch, device, variant, cnt, E):
    """mm(A, w3) -> [rows, N] for the per-expert variants; rows are expert-sorted (loop, grouped)
    or padded to [E, Rpad] (bmm)."""
    starts = [int(x) for x in (np.cumsum(cnt) - cnt)]
    cl = [int(c) for c in cnt]
    if variant == "loop":
        def mm(A, w3):
            out = torch.empty((A.shape[0], w3.shape[2]), dtype=A.dtype, device=A.device)
            for e in range(E):
                if cl[e]:
                    torch.mm(A[starts[e]:starts[e] + cl[e]], w3[e], out=out[starts[e]:starts[e] + cl[e]])
            return out
    elif variant == "grouped":
        offs = torch.from_numpy(np.cumsum(cnt).astype(np.int32)).to(device)

        def mm(A, w3):
            return torch._grouped_mm(A, w3, offs=offs)
    else:
        def mm(A, w3):
            return torch.bmm(A.view(E, -1, A.shape[1]), w3).view(-1, w3.shape[2])
    return mm


def selftest_torch():
    """The torch matmul variants against the numpy ones on the CPU (skipped without torch)."""
    try:
        import torch
    except ImportError:
        print("selftest_torch: torch not installed, skipped")
        return
    for W, T_loc, E, topk, mode in [(4, 100, 3, 3, "multinomial"), (8, 64, 4, 8, "uniform"), (2, 50, 2, 2, "uniform")]:
        ex = build_routing(W * T_loc, W * E, topk, mode, seed=W * T_loc)
        tab = DedupTables(ex, W, T_loc, E)
        H, N = 12, 10
        w3 = torch_gen_experts(torch, "cpu", range(E), H, N, 17)
        assert torch.equal(w3[1:2], torch_gen_experts(torch, "cpu", [1], H, N, 17)), "expert seeds not reproducible"
        assert not torch.equal(w3[0], w3[1]), "experts must differ"
        rng = np.random.default_rng(1)
        for r in range(W):
            c = tab.counts[r]
            rows = int(c.sum())
            A = rng.standard_normal((rows, H)).astype(np.float32)
            want = NumpyOps.make_mm("loop", c, E)(A, w3.numpy())
            got = torch_make_mm(torch, "cpu", "loop", c, E)(torch.from_numpy(A), w3).numpy()
            assert np.allclose(got, want, atol=1e-4), "torch loop differs from numpy"
            wrow = np.ones(rows, dtype=np.float32)
            Rpad, slot, idx, _ = bmm_layout(c, tab.row_e_s[r], np.arange(rows), wrow, E)
            Ap = A[idx]
            got = torch_make_mm(torch, "cpu", "bmm", c, E)(torch.from_numpy(Ap), w3).numpy()[slot]
            assert np.allclose(got, want, atol=1e-4), "torch bmm differs from numpy"
    print("ok torch matmul variants (loop, bmm) on CPU")


# ---------------------------------------------------------------------------
# GPU run
# ---------------------------------------------------------------------------
def parse():
    p = argparse.ArgumentParser()
    p.add_argument("op", nargs="?", choices=["dispatch_gemm", "ffn_combine"])
    p.add_argument("--selftest", action="store_true", help="CPU only: table logic with a fake all_to_all")
    p.add_argument("--shapes", default="8192,16384,32768,65536,131072")
    p.add_argument("--H", type=int, default=7168)
    p.add_argument("--I", type=int, default=2048)
    p.add_argument("--experts", type=int, default=256)
    p.add_argument("--topk", type=int, default=8)
    p.add_argument("--routing", default="uniform", choices=["uniform", "multinomial"])
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--iters", type=int, default=20)
    p.add_argument("--weights", default="shared", choices=["shared", "loop", "bmm", "grouped"],
                   help="shared: one weight for all experts (optimistic bound, the default); "
                        "loop | bmm | grouped: a distinct weight per expert (see the module doc)")
    p.add_argument("--check", action="store_true", help="verify the output against a direct reference")
    p.add_argument("--breakdown", action="store_true", help="per-phase times (extra pass)")
    p.add_argument("--save", default=None, help="write all rows as JSON to this file")
    return p.parse_args()


def run_gpu(args):
    import torch
    import torch.distributed as dist
    import torch.nn.functional as F

    rank, W = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    local = int(os.environ.get("LOCAL_RANK", rank))
    torch.cuda.set_device(local)
    dist.init_process_group("nccl", device_id=torch.device(f"cuda:{local}"))
    E = args.experts // W
    assert args.experts % W == 0
    H, I, topk = args.H, args.I, args.topk
    ffn = args.op == "ffn_combine"

    class TorchOps:
        silu = staticmethod(F.silu)

        @staticmethod
        def zeros(shape, like):
            return torch.zeros(shape, dtype=like.dtype, device=like.device)

        @staticmethod
        def index_add(dst, idx, src):
            return dst.index_add_(0, idx, src)

        @staticmethod
        def col(w):
            return w.to(torch.bfloat16)[:, None]

        @staticmethod
        def idx(a):
            return a

    def randn(shape, seed):
        torch.manual_seed(seed)
        torch.cuda.manual_seed(seed)
        return torch.randn(shape, device="cuda", dtype=torch.bfloat16)

    def mx(v):
        t = torch.tensor([float(v)], dtype=torch.float64, device="cuda")
        dist.all_reduce(t, op=dist.ReduceOp.MAX)
        return float(t.item())

    variant = args.weights
    N1 = 2 * I if ffn else I
    gen_experts = lambda ge_list, K, N, seed: torch_gen_experts(torch, "cuda", ge_list, K, N, seed)  # noqa: E731

    if variant == "grouped":
        try:   # a missing op or a build without kernels for this GPU must not look like a result
            a_ = torch.zeros((16, 64), device="cuda", dtype=torch.bfloat16)
            b_ = torch.zeros((2, 64, 64), device="cuda", dtype=torch.bfloat16)
            torch._grouped_mm(a_, b_, offs=torch.tensor([8, 16], device="cuda", dtype=torch.int32))
            torch.cuda.synchronize()
        except Exception as exc:  # noqa: BLE001
            if rank == 0:
                print(json.dumps({"op": args.op, "weights": variant, "world": W, "torch": torch.__version__,
                                  "unavailable": repr(exc)[:300]}), flush=True)
            dist.barrier()
            dist.destroy_process_group()
            return

    # weights do not depend on the shape: shared = one pair for every expert (a direct reference exists,
    # the result does not depend on which GPU computes a pair); otherwise a distinct pair per global expert
    if variant == "shared":
        w1 = randn((H, N1), 100) * (H ** -0.5)
        w2 = randn((I, H), 200) * (I ** -0.5) if ffn else None
    else:
        mine = range(rank * E, (rank + 1) * E)
        w1 = gen_experts(mine, H, N1, 1_000_000)
        w2 = gen_experts(mine, I, H, 2_000_000) if ffn else None

    rows_out, ok = [], True
    for T_glob in [int(s) for s in args.shapes.split(",") if s]:
        assert T_glob % W == 0
        T_loc = T_glob // W
        ex = build_routing(T_glob, args.experts, topk, args.routing, seed=T_glob)
        tab = DedupTables(ex, W, T_loc, E)
        wts = routing_weights(T_glob, topk).reshape(-1)
        slot = None
        if variant == "shared":
            idx_np, wrow = tab.pidx[rank], wts[tab.row_c[rank]]
            mmf = lambda A, w: A @ w  # noqa: E731
        else:
            idx_np, wrow = tab.pidx_s[rank], wts[tab.row_c_s[rank]]
            if variant == "bmm":
                _, slot, idx_np, wrow = bmm_layout(tab.counts[rank], tab.row_e_s[rank], idx_np, wrow, E)
            mmf = torch_make_mm(torch, "cuda", variant, tab.counts[rank], E)
        rows_gemm = int(mx(len(idx_np)))
        t = {"send_tok": torch.from_numpy(tab.send_tok[rank]).cuda(),
             "pidx": torch.from_numpy(idx_np).cuda()}
        in_sp = [int(x) for x in tab.in_splits[rank]]
        out_sp = [int(x) for x in tab.out_splits[rank]]
        wcol = TorchOps.col(torch.from_numpy(wrow).cuda())
        tokens = randn((T_loc, H), 42 + rank) / (H ** 0.25)
        recv = torch.empty((sum(out_sp), H), device="cuda", dtype=torch.bfloat16)
        back = torch.empty((sum(in_sp), H), device="cuda", dtype=torch.bfloat16)
        keep = {}
        marks = []

        def mark(name, on):
            if on:
                e = torch.cuda.Event(enable_timing=True)
                e.record()
                marks.append((name, e))

        def run_once(prof=False):
            mark("start", prof)
            send = flow_send(TorchOps, t, tokens)
            mark("gather_send", prof)
            dist.all_to_all_single(recv, send, out_sp, in_sp)
            mark("a2a_dispatch", prof)
            A = flow_expand(TorchOps, t, recv)
            mark("expand", prof)
            if not ffn:
                keep["out"] = mmf(A, w1)
                mark("gemm", prof)
                return
            h = mmf(A, w1)
            mark("gemm1", prof)
            act = F.silu(h[:, :I]) * h[:, I:]
            mark("swiglu", prof)
            y = mmf(act, w2)
            mark("gemm2", prof)
            ys = flow_pair_sums(TorchOps, t, y, recv.shape[0], wcol)
            mark("pair_sum", prof)
            dist.all_to_all_single(back, ys, in_sp, out_sp)
            mark("a2a_combine", prof)
            keep["out"] = flow_combine(TorchOps, t, back, T_loc)
            mark("final_sum", prof)

        for _ in range(args.warmup):
            run_once()
        torch.cuda.synchronize()
        dist.barrier()
        st, en = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        st.record()
        for _ in range(args.iters):
            run_once()
        en.record()
        torch.cuda.synchronize()
        ms = mx(st.elapsed_time(en) / args.iters)

        phases = None
        if args.breakdown:
            tot = {}
            for _ in range(args.iters):
                marks.clear()
                run_once(True)
                torch.cuda.synchronize()
                for (_, a), (nm, b) in zip(marks, marks[1:]):
                    tot[nm] = tot.get(nm, 0.0) + a.elapsed_time(b)
            tot = {k: v / args.iters for k, v in tot.items()}
            phases = {k: mx(v) for k, v in tot.items()}
            phases["floor_ms"] = sum(v for k, v in phases.items()
                                     if k.startswith(("a2a", "gemm")))

        err = None
        if args.check:
            # one weight for every expert -> out[t] = (sum_k w[t,k]) * FFN(x_t), checked on my tokens
            flat = torch.cat([randn((T_loc, H), 42 + r) / (H ** 0.25) for r in range(W)]).float()
            if variant != "shared":
                # a distinct weight per expert: direct fp32 per-expert reference from the seeded weights
                if not ffn:
                    cnt, tok = tab.counts[rank], torch.from_numpy(tab.row_tok_s[rank]).cuda()
                    ref = torch.empty((len(tab.row_tok_s[rank]), N1), device="cuda")
                    o = 0
                    for e in range(E):
                        c = int(cnt[e])
                        if c:
                            ref[o:o + c] = flat[tok[o:o + c]] @ w1[e].float()
                        o += c
                    got = keep["out"].float()
                    if slot is not None:   # bmm: only the real rows
                        got = got[torch.from_numpy(slot).cuda()]
                else:
                    sl = slice(rank * T_loc, (rank + 1) * T_loc)
                    x = flat[sl]
                    exr = torch.from_numpy(ex[sl]).cuda()                        # global expert ids of my tokens
                    wr = torch.from_numpy(wts.reshape(T_glob, topk)[sl]).cuda()
                    ref = torch.zeros((T_loc, H), device="cuda")
                    for ge in range(args.experts):
                        m = exr == ge
                        ts = m.any(1).nonzero()[:, 0]
                        if ts.numel() == 0:
                            continue
                        w1g = gen_experts([ge], H, N1, 1_000_000)[0].float()
                        w2g = gen_experts([ge], I, H, 2_000_000)[0].float()
                        h = x[ts] @ w1g
                        ref[ts] += ((F.silu(h[:, :I]) * h[:, I:]) @ w2g) * (wr[ts] * m[ts]).sum(1)[:, None]
                    got = keep["out"].float()
            elif not ffn:
                ref = flat[torch.from_numpy(tab.row_tok[rank]).cuda()] @ w1.float()
                got = keep["out"].float()
            else:
                tg = torch.arange(rank * T_loc, (rank + 1) * T_loc, device="cuda")
                x = flat[tg]
                h = x @ w1.float()
                ref = (F.silu(h[:, :I]) * h[:, I:]) @ w2.float()
                ref = ref * torch.from_numpy(wts.reshape(T_glob, topk).sum(1)).cuda()[tg][:, None]
                got = keep["out"].float()
            err = float(((got - ref).square().sum() / ref.square().sum().clamp_min(1e-30)).sqrt())
            err = mx(err)
            ok &= err <= 2e-2
        row = {"op": args.op, "tokens": T_glob, "routing": args.routing, "H": H, "I": I,
               "world": W, "baseline": "torch+nccl dedup", "weights": variant, "ms": ms,
               "iters": args.iters, "warmup": args.warmup, "rel_err": err, "phases_ms": phases,
               "rows_gemm": rows_gemm, "tables": tab.stats(H)}
        if rank == 0:
            print(json.dumps(row), flush=True)
        rows_out.append(row)
        del recv, back, keep, marks, mmf
        torch.cuda.empty_cache()
    if rank == 0 and args.save:
        Path(args.save).parent.mkdir(parents=True, exist_ok=True)
        Path(args.save).write_text(json.dumps(rows_out, indent=2))
    dist.destroy_process_group()
    if not ok:
        sys.exit(1)


def main():
    args = parse()
    if args.selftest:
        selftest()
        return
    if args.op is None:
        raise SystemExit("give an op (dispatch_gemm | ffn_combine) or --selftest")
    run_gpu(args)


if __name__ == "__main__":
    main()
