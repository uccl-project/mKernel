#!/usr/bin/env python3
"""Routing + index tables for the SM120 MoE kernels (include/operators/sm120/moe_ops.cuh).

Everything is computed from the GLOBAL routing, identically on every rank, so
no table exchange is needed. Pure numpy.

Terms (W = R*L GPUs, global GPU id G = node*L + local, T_loc tokens per GPU,
global token id tg = G*T_loc + t, E = experts per GPU):

  contribution (tg, k)  token tg routed to its k-th expert ex[tg, k]
  pair (tg, eg)         all contributions of one token that live on expert GPU eg.
                        The pair is the unit that crosses PCIe, in both directions:
                        the token row travels to eg ONCE (not once per expert), and
                        eg returns ONE weighted sum per pair (not one row per
                        expert). Under the bench's "uniform" routing all topk
                        experts of a token sit on one GPU, so this is 8x less
                        traffic in each direction; under random routing it is
                        ~1.5x (5.3 distinct GPUs per token at 256 experts / 8 GPUs).
  wave                  the owner's token blocks (128 tokens) are cut into Q waves;
                        wave q is the same local token range on every GPU. Expert
                        rows, the unique-token buffer and the combine traffic are
                        ordered wave by wave so stages of different waves overlap.
                        Q = 1 is a plain phase-by-phase schedule.
  expert rows           on GPU eg every local expert owns a run of rows (one per
                        contribution), sorted by (wave, tg) and padded to a multiple
                        of 128. Rows are NOT stored: GEMM1 gathers its A rows from
                        the unique-token buffer ("ubuf") through row_src[row]
                        (-1 = padding -> zero row).
  item                  a pair, seen from the expert GPU. Items are sorted by
                        (wave, tg). ubuf slot order is (wave, source GPU, t), every
                        (wave, source) segment padded to a multiple of 128 slots so
                        that each 128-slot chunk has one server and one flag.
  server                GPU s of node n pushes the chunks whose source GPU is its
                        own (own tokens) or its rail peer's (mirror tokens) to the
                        expert GPU of its node that needs them.
  mirror                R = 2: tokens with a pair on the other node (mir_rows) are
                        copied into the rail peer's mirror buffer. With a direct
                        rail only these cross; RDMA sends the whole token block.
  combine slot          on the owner, local pairs (expert GPU on the owner's node)
                        get slot t*npl + a; remote pairs are staged on the GPU of
                        the expert's node that shares the owner's rail at
                        t*npr + b, summed per token there and written over the
                        rail into the owner's slot T_loc*npl + t (direct rail:
                        only for tokens that have remote pairs).

Run `python3 bench/sm120/moe_tables.py` for a CPU self-test that executes every
kernel task on the CPU, in the order that the persistent CTAs of the kernel would
take them (several random interleavings), waiting on exactly the flags the kernel
waits on.
"""
from __future__ import annotations

import sys

import numpy as np

ROW_BLOCK = 128
CH = 128  # tokens per push chunk (one flag each)

# task types of the kernel schedule (keep in sync with moe_ops.cuh)
T_MIRROR, T_PUSH, T_G1, T_G2, T_RED, T_FWD, T_OWN = range(7)
TYPE_NAMES = ["mirror", "push", "gemm1", "gemm2", "reduce", "fwd", "owner"]
COMM_TYPES = (T_MIRROR, T_PUSH, T_RED, T_FWD, T_OWN)


def build_routing(T_glob, n_experts, topk, mode="uniform", seed=0):
    """ex[T_glob, topk] expert ids. uniform matches the main-repo benches;
    multinomial draws topk distinct experts per token from one random
    categorical (seeded, identical on every rank)."""
    if mode == "uniform":
        t = np.arange(T_glob, dtype=np.int64)[:, None]
        k = np.arange(topk, dtype=np.int64)[None, :]
        return (t * topk + k) % n_experts
    if mode == "multinomial":
        # topk distinct experts per token, sampled without replacement from one
        # random categorical (Gumbel top-k), seeded and identical on every rank
        rng = np.random.default_rng(seed)
        logp = np.log(rng.random(n_experts) + 0.05)
        out = np.empty((T_glob, topk), dtype=np.int64)
        step = 1 << 15
        for s0 in range(0, T_glob, step):
            gum = -np.log(-np.log(rng.random((min(step, T_glob - s0), n_experts)) + 1e-20) + 1e-20)
            out[s0:s0 + step] = np.argpartition(-(logp + gum), topk - 1, axis=1)[:, :topk]
        return out
    raise ValueError(f"routing mode {mode}")


def routing_weights(T_glob, topk, seed=7):
    rng = np.random.default_rng(seed)
    return rng.random((T_glob, topk), dtype=np.float32)


def _rank_in_group(sorted_keys):
    """Position of every element inside its run of equal keys (input sorted)."""
    return np.arange(len(sorted_keys)) - np.searchsorted(sorted_keys, sorted_keys, side="left")


class MoeLayout:
    """Global tables; per-GPU views via .for_gpu(G), task lists via .schedule()."""

    def __init__(self, ex, W, L, R, T_loc, E, waves=1, wave_pad=True):
        assert W == L * R
        T_glob = ex.shape[0]
        assert T_glob == W * T_loc
        topk = ex.shape[1]
        self.W, self.L, self.R, self.T_loc, self.E, self.topk = W, L, R, T_loc, E, topk
        NTB = (T_loc + ROW_BLOCK - 1) // ROW_BLOCK
        Q = int(max(1, min(waves, NTB)))
        self.NTB, self.Q = NTB, Q
        self.tb_wave = (np.arange(NTB, dtype=np.int64) * Q) // NTB            # wave of a token block
        self.wave_tb = np.searchsorted(self.tb_wave, np.arange(Q + 1), side="left")  # blocks of wave q
        tok_wave = self.tb_wave[np.arange(T_loc) // ROW_BLOCK]                # wave of local token t
        self.tok_wave = tok_wave

        # ---- contributions ---------------------------------------------------
        tg = np.repeat(np.arange(T_glob, dtype=np.int64), topk)
        kk = np.tile(np.arange(topk, dtype=np.int64), T_glob)
        exf = ex.reshape(-1)
        eg, el = exf // E, exf % E
        assert eg.max() < W
        og = tg // T_loc
        wv = tok_wave[tg % T_loc]
        self.tg, self.kk, self.eg, self.el, self.og, self.wv = tg, kk, eg, el, og, wv

        # ---- expert rows (sorted by wave, tg; padded per expert) -------------------
        # An expert with fewer than 128 rows per wave on average would put rows of many waves
        # into one row block, and that block could only run after the LAST of those waves has
        # been dispatched, which delays the combine of the early ones. Such experts are padded
        # per wave instead (<= 128 rows of waste per wave, < 1% of the rows in total).
        grp = eg * E + el
        wcnt = np.bincount(grp * Q + wv, minlength=W * E * Q).reshape(W * E, Q)
        counts = wcnt.sum(1)
        pad_w = (wcnt + ROW_BLOCK - 1) // ROW_BLOCK * ROW_BLOCK
        per_wave = (counts < Q * ROW_BLOCK) if (wave_pad and Q > 1) else np.zeros(W * E, dtype=bool)
        padded = np.where(per_wave, pad_w.sum(1), (counts + ROW_BLOCK - 1) // ROW_BLOCK * ROW_BLOCK)
        padded = padded.reshape(W, E)
        base = np.zeros_like(padded)
        base[:, 1:] = np.cumsum(padded, axis=1)[:, :-1]
        wave_base = np.cumsum(pad_w, axis=1) - pad_w
        order = np.lexsort((kk, tg, wv, grp))
        sg, sw = grp[order], (grp * Q + wv)[order]
        off = np.where(per_wave[sg], wave_base[sg, wv[order]] + _rank_in_group(sw), _rank_in_group(sg))
        row = np.empty(len(order), dtype=np.int64)
        row[order] = base.reshape(-1)[sg] + off
        self.row = row                        # per contribution: row on its expert GPU
        self.per_wave = per_wave.reshape(W, E)
        self.rows = padded.sum(1)             # per GPU padded rows
        self.padded = padded
        self.cap_rows = int(max(ROW_BLOCK, self.rows.max()))

        # ---- pairs (token, expert GPU) -------------------------------------------
        pkey, pid = np.unique(tg * W + eg, return_inverse=True)
        self.pid = pid.reshape(-1)
        self.ptg, self.peg = pkey // W, pkey % W
        self.pog = self.ptg // T_loc
        self.prem = (self.peg // L) != (self.pog // L)   # expert GPU on the other node
        self.ptl = self.ptg % T_loc
        self.pwv = tok_wave[self.ptl]
        # rank of a pair among the token's pairs of the same side, by expert GPU
        o = np.lexsort((self.peg, self.prem, self.ptg))
        g2 = (self.ptg * 2 + self.prem)[o]
        prank = np.empty(len(o), dtype=np.int64)
        prank[o] = _rank_in_group(g2)
        self.prank = prank
        loc, rem = ~self.prem, self.prem
        self.npl = int(prank[loc].max()) + 1 if loc.any() else 1
        self.npr = int(prank[rem].max()) + 1 if rem.any() else 1
        self.pslot = np.where(rem, self.ptl * self.npr + prank, self.ptl * self.npl + prank)
        self.cap_comb = T_loc * (self.npl + (1 if R == 2 else 0))   # local pairs, plus one rail sum per token when R == 2
        self.cap_xs = T_loc * (self.npr + 1)     # staged remote pairs + my outgoing sum per token

        # ---- per expert GPU: items, ubuf chunks, row_src ... (cached) ---------------
        self._cores = {}
        for p in range(W):
            self._core(p)
        self.cap_chunks = max(1, max(c["n_chunks"] for c in self._cores.values()))
        # RED(q) of every GPU may start once all row blocks holding wave-q rows are done; the
        # schedule tau of those tasks is global so that cross-GPU waits always go to a lower tau
        RT = np.zeros(Q, dtype=np.int64)
        for c in self._cores.values():
            for q in range(Q):
                d = c["red_dep"][c["red_dep_ptr"][q]:c["red_dep_ptr"][q + 1]]
                if len(d):
                    RT[q] = max(RT[q], int(c["rb_pw"][d].max()))
        self.tau_red = np.maximum(np.arange(Q), RT) + 4

    # -------------------------------------------------------------------------
    def _core(self, p):
        c = self._cores.get(p)
        if c is not None:
            return c
        W, L, T_loc, topk, Q = self.W, self.L, self.T_loc, self.topk, self.Q
        sel = np.flatnonzero(self.peg == p)
        it_pair = sel[np.lexsort((self.ptg[sel], self.pwv[sel]))]           # items by (wave, tg)
        n_u = len(it_pair)
        it_tg = self.ptg[it_pair]
        it_og = it_tg // T_loc
        it_t = it_tg % T_loc
        it_wv = self.pwv[it_pair]
        seg = it_wv * W + it_og                                              # nondecreasing
        if n_u:
            useg, seg_first, seg_cnt = np.unique(seg, return_index=True, return_counts=True)
        else:
            useg = seg_first = seg_cnt = np.zeros(0, dtype=np.int64)
        seg_chunks = (seg_cnt + CH - 1) // CH
        seg_cbase = np.cumsum(seg_chunks) - seg_chunks
        n_chunks = int(seg_chunks.sum())
        item_slot = np.repeat(seg_cbase * CH - seg_first, seg_cnt) + np.arange(n_u)
        ch_seg = np.repeat(np.arange(len(useg)), seg_chunks)
        ch_k = np.arange(n_chunks) - np.repeat(seg_cbase, seg_chunks)
        ch_og = (useg % W)[ch_seg]
        ch_wave = (useg // W)[ch_seg]
        ch_first = seg_first[ch_seg] + ch_k * CH                             # first item of the chunk
        ch_nvalid = np.minimum(CH, seg_cnt[ch_seg] - ch_k * CH)

        # rows of this GPU
        cm = np.flatnonzero(self.eg == p)
        rows_c = self.row[cm]
        item_of_pair = np.full(len(self.ptg), -1, dtype=np.int64)
        item_of_pair[it_pair] = np.arange(n_u)
        item = item_of_pair[self.pid[cm]]
        assert (item >= 0).all()
        rows = int(self.rows[p])
        row_src = np.full(rows, -1, dtype=np.int64)
        row_src[rows_c] = item_slot[item]
        row_contrib = np.full(rows, -1, dtype=np.int64)       # global (tg*topk + k) or -1
        row_contrib[rows_c] = self.tg[cm] * topk + self.kk[cm]
        o2 = np.lexsort((rows_c, item))
        its, rs = item[o2], rows_c[o2]
        rk = _rank_in_group(its)
        u_rows = np.full((n_u, topk), -1, dtype=np.int64)
        u_rows[its, rk] = rs
        u_dest = np.stack([self.pslot[it_pair],
                           (self.pog[it_pair] % L) | (self.prem[it_pair].astype(np.int64) << 8)], 1)
        uw_ptr = np.searchsorted(it_wv, np.arange(Q + 1), side="left")
        dep_ptr, deps = [0], []
        for q in range(Q):
            blk = u_rows[uw_ptr[q]:uw_ptr[q + 1]].reshape(-1)
            blk = np.unique(blk[blk >= 0] // ROW_BLOCK)
            deps.append(blk)
            dep_ptr.append(dep_ptr[-1] + len(blk))
        red_dep = np.concatenate(deps) if deps else np.zeros(0, dtype=np.int64)
        RB = rows // ROW_BLOCK
        rs2 = row_src.reshape(RB, ROW_BLOCK)
        live = rs2 >= 0
        lo = np.where(live, rs2, np.iinfo(np.int64).max).min(1) // CH
        hi = np.where(live, rs2, -1).max(1) // CH
        assert RB == 0 or (hi >= 0).all(), "row block without a live row"
        rb_pw = ch_wave[hi] if RB else np.zeros(0, dtype=np.int64)           # wave of its last chunk
        c = dict(rows=rows, n_u=n_u, n_chunks=n_chunks, it_t=it_t, it_wv=it_wv, item_slot=item_slot,
                 ch_og=ch_og, ch_wave=ch_wave, ch_first=ch_first, ch_nvalid=ch_nvalid,
                 row_src=row_src, row_contrib=row_contrib, u_rows=u_rows, u_dest=u_dest,
                 uw_ptr=uw_ptr, red_dep_ptr=np.array(dep_ptr, dtype=np.int64), red_dep=red_dep,
                 rb_dep=np.stack([lo, hi], 1) if RB else np.zeros((0, 2), dtype=np.int64),
                 rb_pw=rb_pw)
        self._cores[p] = c
        return c

    # -------------------------------------------------------------------------
    def for_gpu(self, G):
        """Numpy tables for GPU G (see MoeParams in moe_ops.cuh)."""
        L, R, T_loc, topk, E = self.L, self.R, self.T_loc, self.topk, self.E
        n, g = divmod(G, L)
        c = self._core(G)
        i32 = lambda a: np.ascontiguousarray(a, dtype=np.int32)  # noqa: E731
        t = {"rows": c["rows"]}
        t["rb_expert"] = i32(np.repeat(np.arange(E), self.padded[G] // ROW_BLOCK))
        assert len(t["rb_expert"]) == c["rows"] // ROW_BLOCK
        t["rb_dep"] = i32(c["rb_dep"])
        t["rb_pw"] = c["rb_pw"]
        t["row_src"] = i32(c["row_src"])
        t["row_contrib"] = c["row_contrib"]
        t["u_rows"] = i32(c["u_rows"])
        t["u_dest"] = i32(c["u_dest"])
        t["uw_ptr"] = i32(c["uw_ptr"])
        t["red_dep_ptr"] = i32(c["red_dep_ptr"])
        t["red_dep"] = i32(c["red_dep"])
        t["wave_tb"] = i32(self.wave_tb)
        # push tasks of server G: every chunk of every expert GPU of my node whose source GPU
        # is my own (own tokens) or my rail peer (mirror tokens)
        ptask, psrc, pwave, ptr = [], [], [], 0
        for pl in range(L):
            d = self._core(n * L + pl)
            for ck in np.flatnonzero(d["ch_og"] % L == g):
                which = int(d["ch_og"][ck] // L != n)
                nv, f0 = int(d["ch_nvalid"][ck]), int(d["ch_first"][ck])
                ptask.append((pl, int(ck), nv | (which << 16), ptr))
                pwave.append(int(d["ch_wave"][ck]))
                psrc.append(d["it_t"][f0:f0 + nv])
                ptr += nv
        t["ptask"] = i32(np.array(ptask, dtype=np.int64).reshape(-1, 4))
        t["ptask_wave"] = np.array(pwave, dtype=np.int64)
        t["psrc"] = i32(np.concatenate(psrc)) if psrc else np.zeros(0, dtype=np.int32)
        # my tokens that have a pair on the other node: mirrored there, and (ffn) the rail peer
        # of the other node returns one sum for each of them
        away = np.unique(self.ptl[(self.pog == G) & self.prem])
        t["mir_rows"] = i32(away)
        t["mir_ptr"] = i32(np.searchsorted(away, np.arange(self.NTB + 1) * CH))
        # owner side: slots of my tokens' local pairs, then (R == 2) of the rail peer's sum
        ts = np.full((T_loc, self.npl + (1 if R == 2 else 0)), -1, dtype=np.int64)
        m = (self.pog == G) & ~self.prem
        ts[self.ptl[m], self.prank[m]] = self.pslot[m]
        if R == 2:
            ts[away, self.npl] = T_loc * self.npl + away
        t["tok_slots"] = i32(ts)
        # forwarder side: staging slots of my rail peer's tokens (pairs computed on my node)
        fs = np.full((T_loc, self.npr), -1, dtype=np.int64)
        if R == 2:
            pg = (1 - n) * L + g
            m = (self.pog == pg) & self.prem
            assert ((self.peg[m] // L) == n).all()
            fs[self.ptl[m], self.prank[m]] = self.pslot[m]
        t["fwd_slots"] = i32(fs)
        return t

    # -------------------------------------------------------------------------
    def stats(self, H=7168):
        """Rows and bytes that cross a GPU boundary (one direction each), per GPU on average."""
        W = self.W
        cross_c = int((self.og != self.eg).sum())
        cross_p = int((self.pog != self.peg).sum())
        rb = H * 2
        return dict(contrib=len(self.tg), pairs=len(self.ptg), contrib_cross=cross_c,
                    pairs_cross=cross_p, ratio=cross_p / max(cross_c, 1),
                    dispatch_gb_per_gpu_old=cross_c * rb / W / 1e9,
                    dispatch_gb_per_gpu_new=cross_p * rb / W / 1e9,
                    pairs_per_token=len(self.ptg) / (W * self.T_loc), npl=self.npl, npr=self.npr,
                    cap_chunks=self.cap_chunks, cap_rows=self.cap_rows, Q=self.Q,
                    # direct rail: tokens per GPU that cross it (dispatch; ffn also gets one sum back each)
                    rail_tokens_per_gpu=len(np.unique(self.ptg[self.prem])) / W)

    # -------------------------------------------------------------------------
    def schedule(self, tab, G, ffn, NJ1, NJ2, split):
        """Task list of GPU G: int32 [N, 4] = (type, a, b, tau) and nA.

        split=False: one list for all CTAs, tasks of a (tau, type) bucket spread evenly over
                     the bucket (task i of the list goes to CTA i % grid).
        split=True:  the first nA tasks are the data-movement tasks (mirror, push, reduce,
                     fwd, owner) for the `comm` CTAs, the rest the GEMM tiles for the others.
        Every task waits only for tasks of a lower tau (on any GPU) and every queue is
        non-decreasing in tau, so with all CTAs resident the kernel cannot deadlock."""
        R, Q, NTB = self.R, self.Q, self.NTB
        RB = tab["rows"] // ROW_BLOCK
        pw = tab["rb_pw"]
        parts = []

        def add(typ, tau, a, b):
            parts.append((typ, np.asarray(tau, dtype=np.int64), np.asarray(a, dtype=np.int64),
                          np.asarray(b, dtype=np.int64)))

        if R == 2:
            c = np.arange(NTB)
            add(T_MIRROR, self.tb_wave[c], c, np.zeros(NTB))
        npush = len(tab["ptask"])
        add(T_PUSH, tab["ptask_wave"] + 1, np.arange(npush), np.zeros(npush))
        rb, j1 = np.repeat(np.arange(RB), NJ1), np.tile(np.arange(NJ1), RB)
        add(T_G1, pw[rb] + 2, rb, j1)
        if ffn:
            rb, j2 = np.repeat(np.arange(RB), NJ2), np.tile(np.arange(NJ2), RB)
            add(T_G2, pw[rb] + 3, rb, j2)
            q, jq = np.repeat(np.arange(Q), NJ2), np.tile(np.arange(NJ2), Q)
            add(T_RED, self.tau_red[q], q, jq)
            if R == 2:
                add(T_FWD, self.tau_red[q] + 1, q, jq)
            tb, jt = np.repeat(np.arange(NTB), NJ2), np.tile(np.arange(NJ2), NTB)
            add(T_OWN, self.tau_red[self.tb_wave[tb]] + 1 + (1 if R == 2 else 0), tb, jt)
        typ = np.concatenate([np.full(len(a), t, dtype=np.int64) for t, _, a, _ in parts])
        tau = np.concatenate([x[1] for x in parts])
        a = np.concatenate([x[2] for x in parts])
        b = np.concatenate([x[3] for x in parts])
        n = len(typ)
        seq = np.arange(n)
        if not split:
            gk = tau * 8 + typ
            o = np.argsort(gk, kind="stable")
            gs = gk[o]
            first = np.searchsorted(gs, gs, side="left")
            cnt = np.searchsorted(gs, gs, side="right") - first
            pos = np.empty(n, dtype=np.int64)
            tot = np.empty(n, dtype=np.int64)
            pos[o], tot[o] = np.arange(n) - first, cnt
            order = np.lexsort((seq, typ, (pos + 0.5) / tot, tau))
            nA = 0
        else:
            comm = np.isin(typ, COMM_TYPES)
            ic, ik = np.flatnonzero(comm), np.flatnonzero(~comm)
            oc = ic[np.lexsort((seq[ic], typ[ic], tau[ic]))]
            # G2 (older row blocks) before G1 inside one tau
            ok = ik[np.lexsort((seq[ik], np.where(typ[ik] == T_G2, 0, 1), tau[ik]))]
            order = np.concatenate([oc, ok])
            nA = len(oc)
        sched = np.stack([typ, a, b, tau], 1)[order]
        return np.ascontiguousarray(sched, dtype=np.int32), int(nA)


# ---------------------------------------------------------------------------
# CPU execution of the kernel's tasks (self-test)
# ---------------------------------------------------------------------------
class Sim:
    """Executes the kernel's task lists on the CPU. Row payload = H floats, the "GEMMs" are
    stand-ins: gemm1 gathers the A rows (zero for padding), gemm2 computes y = a * (1 + G) and
    scales row r by its routing weight. Flags are modelled exactly like the kernel's."""

    def __init__(self, lay, ffn, H, NJ1, NJ2, seed=0, direct=True):
        self.lay, self.ffn, self.H, self.NJ1, self.NJ2 = lay, ffn, H, NJ1, NJ2
        self.direct = direct   # R == 2: direct rail (True) or RDMA data movement
        assert H % NJ2 == 0
        self.cw = H // NJ2
        W, T_loc, topk = lay.W, lay.T_loc, lay.topk
        rng = np.random.default_rng(seed + 1)
        self.tokens = rng.standard_normal((W, T_loc, H)).astype(np.float32)
        self.wts = routing_weights(W * T_loc, topk, seed + 2).reshape(-1)
        self.tabs = [lay.for_gpu(G) for G in range(W)]
        cap_rows = lay.cap_rows
        z = lambda *s: np.zeros(s, dtype=np.float32)  # noqa: E731
        nan = lambda *s: np.full(s, np.nan, dtype=np.float32)  # noqa: E731
        # buffers the rail writes partially start as NaN: reading a slot nobody wrote fails check()
        self.mirror = nan(W, T_loc, H)
        self.ubuf = z(W, lay.cap_chunks * CH, H)
        self.X = z(W, cap_rows, H)
        self.ybuf = z(W, cap_rows, H)
        self.comb = nan(W, lay.cap_comb, H)
        self.xs = nan(W, lay.cap_xs, H)
        self.out = np.full((W, T_loc, H), np.nan, dtype=np.float32)
        self.dwrites = np.zeros((W, lay.cap_chunks * CH), dtype=np.int64)
        self.cwrites = np.zeros((W, lay.cap_comb, NJ2), dtype=np.int64)
        self.xwrites = np.zeros((W, lay.cap_xs, NJ2), dtype=np.int64)
        self.flags = set()
        for G in range(W):
            rc = self.tabs[G]["row_contrib"]
            self.tabs[G]["row_w"] = np.where(rc >= 0, self.wts[np.maximum(rc, 0)], 0).astype(np.float32)

    # flags a task waits for / sets (the same index math as the kernel)
    def io(self, G, typ, a, b):
        lay = self.lay
        L, R, Q, T_loc = lay.L, lay.R, lay.Q, lay.T_loc
        n, g = divmod(G, L)
        tab = self.tabs[G]
        peer = (1 - n) * L + g
        node_gpus = [n * L + d for d in range(L)]
        if typ == T_MIRROR:
            return [], [("arr", peer, "m", a)]
        if typ == T_PUSH:
            pl, ck, z, ptr = (int(x) for x in tab["ptask"][a])
            which, nv = z >> 16, z & 0xffff
            req = []
            if which:
                req = [("arr", G, "m", int(x)) for x in np.unique(tab["psrc"][ptr:ptr + nv] // CH)]
            return req, [("d", n * L + pl, ck)]
        if typ == T_G1:
            lo, hi = tab["rb_dep"][a]
            return [("d", G, c) for c in range(lo, hi + 1)], [("a", G, a, b)]
        if typ == T_G2:
            return [("a", G, a, j1) for j1 in range(self.NJ1)], [("dn", G, a, b)]
        if typ == T_RED:
            d = tab["red_dep"][tab["red_dep_ptr"][a]:tab["red_dep_ptr"][a + 1]]
            prods = [("c", x, g, a, b) for x in node_gpus]
            if R == 2:
                prods += [("x", x, g, a, b) for x in node_gpus]
            return [("dn", G, int(rb), b) for rb in d], prods
        if typ == T_FWD:
            return [("x", G, s, a, b) for s in range(L)], [("arr", peer, "s", a, b)]
        req = [("c", G, s, lay.tb_wave[a], b) for s in range(L)]          # T_OWN
        if R == 2:
            req.append(("arr", G, "s", int(lay.tb_wave[a]), b))
        return req, []

    # data effects of one task
    def run(self, G, typ, a, b):
        lay, cw, H = self.lay, self.cw, self.H
        L, R, T_loc, topk = lay.L, lay.R, lay.T_loc, lay.topk
        n, g = divmod(G, L)
        tab = self.tabs[G]
        peer = (1 - n) * L + g
        cs = slice(b * cw, (b + 1) * cw)
        if typ == T_MIRROR:
            if self.direct:
                rows = tab["mir_rows"][tab["mir_ptr"][a]:tab["mir_ptr"][a + 1]]
                assert (rows // CH == a).all()
            else:
                rows = np.arange(a * CH, min(T_loc, (a + 1) * CH))
            self.mirror[peer, rows] = self.tokens[G, rows]
        elif typ == T_PUSH:
            pl, ck, z, ptr = (int(x) for x in tab["ptask"][a])
            which, nv = z >> 16, z & 0xffff
            src = self.mirror[G] if which else self.tokens[G]
            rows = tab["psrc"][ptr:ptr + nv]
            dst = n * L + pl
            self.ubuf[dst, ck * CH:ck * CH + nv] = src[rows]
            self.dwrites[dst, ck * CH:ck * CH + nv] += 1
        elif typ == T_G1:
            r0 = a * ROW_BLOCK
            rs = tab["row_src"][r0:r0 + ROW_BLOCK]
            g_rows = np.where((rs >= 0)[:, None], self.ubuf[G][np.maximum(rs, 0)], 0)
            self.X[G, r0:r0 + ROW_BLOCK] = g_rows
        elif typ == T_G2:
            r0 = a * ROW_BLOCK
            y = self.X[G, r0:r0 + ROW_BLOCK, cs] * (1 + G)
            self.ybuf[G, r0:r0 + ROW_BLOCK, cs] = y * tab["row_w"][r0:r0 + ROW_BLOCK, None]
        elif typ == T_RED:
            q, j = a, b
            u0, u1 = tab["uw_ptr"][q], tab["uw_ptr"][q + 1]
            for u in range(u0, u1):
                rr = tab["u_rows"][u]
                rr = rr[rr >= 0]
                s = self.ybuf[G][rr][:, cs].sum(0) if len(rr) else np.zeros(cw, np.float32)
                slot, code = tab["u_dest"][u]
                dev, kind = code & 0xff, code >> 8
                dg = n * L + dev
                if kind == 0:
                    self.comb[dg, slot, cs] = s
                    self.cwrites[dg, slot, j] += 1
                else:
                    self.xs[dg, slot, cs] = s
                    self.xwrites[dg, slot, j] += 1
        elif typ == T_FWD:
            q, j = a, b
            t0, t1 = lay.wave_tb[q] * CH, min(T_loc, lay.wave_tb[q + 1] * CH)
            fs = tab["fwd_slots"][t0:t1]
            acc = np.zeros((t1 - t0, cw), np.float32)
            for k in range(fs.shape[1]):
                m = fs[:, k] >= 0
                acc[m] += self.xs[G][fs[m, k]][:, cs]
            if self.direct:
                has = np.flatnonzero(fs[:, 0] >= 0)
                self.comb[peer, T_loc * lay.npl + t0 + has, cs] = acc[has]
            else:
                self.xs[G, T_loc * lay.npr + t0:T_loc * lay.npr + t1, cs] = acc
                self.comb[peer, T_loc * lay.npl + t0:T_loc * lay.npl + t1, cs] = acc
        else:  # T_OWN
            tb, j = a, b
            t0, t1 = tb * CH, min(T_loc, (tb + 1) * CH)
            ts = tab["tok_slots"][t0:t1]
            acc = np.zeros((t1 - t0, cw), np.float32)
            for k in range(ts.shape[1]):
                m = ts[:, k] >= 0
                acc[m] += self.comb[G][ts[m, k]][:, cs]
            self.out[G, t0:t1, cs] = acc

    # ------------------------------------------------------------------
    def execute(self, grid, cc, split, seed=0):
        """Run all GPUs' queues: CTA-level round robin in random order, a task starts once all of
        its flags are set. Raises on deadlock."""
        lay = self.lay
        W, rng = lay.W, np.random.default_rng(seed)
        ctas = []
        for G in range(W):
            sched, nA = lay.schedule(self.tabs[G], G, self.ffn, self.NJ1, self.NJ2, split)
            # an empty-queue GPU is fine; the list must obey the strictly-lower-tau rule
            if split:
                assert 0 < cc < grid
                qs = [sched[b:nA:cc] for b in range(cc)] + \
                     [sched[nA + b::grid - cc] for b in range(grid - cc)]
            else:
                qs = [sched[b::grid] for b in range(grid)]
            for q in qs:
                assert (np.diff(q[:, 3]) >= 0).all(), "queue not sorted by tau"
                ctas.append([G, q, 0])
        pending = sum(len(c[1]) for c in ctas)
        done = 0
        tau_of = {}
        while done < pending:
            progressed = False
            for ci in rng.permutation(len(ctas)):
                cta = ctas[ci]
                G, q, pos = cta
                while pos < len(q):
                    typ, a, b, tau = (int(x) for x in q[pos])
                    req, prods = self.io(G, typ, a, b)
                    if not all(r in self.flags for r in req):
                        break
                    for r in req:   # strictly lower tau than every waiter
                        assert tau_of.get(r, -1) < tau, f"wait on tau {tau_of.get(r)} >= {tau}"
                    self.run(G, typ, a, b)
                    for r in prods:
                        self.flags.add(r)
                        tau_of[r] = max(tau_of.get(r, -1), tau)
                    pos += 1
                    done += 1
                    progressed = True
                cta[2] = pos
            if not progressed:
                raise RuntimeError(f"deadlock: {done}/{pending} tasks done")

    # ------------------------------------------------------------------
    def check(self):
        lay, H = self.lay, self.H
        L, R, T_loc, topk, W = lay.L, lay.R, lay.T_loc, lay.topk, lay.W
        flat_tok = self.tokens.reshape(-1, H)
        for G in range(W):
            tab = self.tabs[G]
            rc, rs = tab["row_contrib"], tab["row_src"]
            live = rc >= 0
            assert ((rs >= 0) == live).all()
            # pushed exactly once per unique (token, GPU), nothing else written
            n_u = lay._core(G)["n_u"]
            wr = self.dwrites[G]
            slots = lay._core(G)["item_slot"]
            assert (wr[slots] == 1).all(), "unique token pushed != once"
            assert wr.sum() == n_u, "padding slot written"
            # gathered rows == the token of each contribution
            nrow = tab["rows"]
            ref = np.where(live[:, None], flat_tok[np.maximum(rc, 0) // topk], 0)
            assert np.array_equal(self.X[G, :nrow], ref), "gathered A rows differ"
        if not self.ffn:
            return
        assert (self.cwrites[:, :, :] <= 1).all() and (self.xwrites <= 1).all(), "slot written twice"
        y_all = {}
        for G in range(W):
            tab = self.tabs[G]
            rc = tab["row_contrib"]
            r = np.flatnonzero(rc >= 0)
            for rr in r:
                y_all[int(rc[rr])] = self.X[G, rr] * (1 + G)
        for G in range(W):
            ref = np.zeros((T_loc, H), np.float32)
            for t in range(T_loc):
                for k in range(topk):
                    c = (G * T_loc + t) * topk + k
                    ref[t] += self.wts[c] * y_all[c]
            assert np.allclose(self.out[G], ref, atol=1e-4, rtol=1e-4), \
                f"combine mismatch on GPU {G}: {np.abs(self.out[G] - ref).max()}"


def replay(L, R, T_loc, E, topk, mode, waves=1, ffn=True, H=8, NJ1=2, NJ2=2, grid=7, cc=0,
           seed=0, interleavings=3):
    W = L * R
    ex = build_routing(W * T_loc, W * E, topk, mode, seed)
    lay = MoeLayout(ex, W, L, R, T_loc, E, waves)
    for direct in ((True, False) if R == 2 else (True,)):
        for k in range(interleavings):
            sim = Sim(lay, ffn, H, NJ1, NJ2, seed, direct)
            sim.execute(grid, cc, cc > 0, seed=seed + k)
            sim.check()
    return lay


if __name__ == "__main__":
    # (L, R, T_loc, E, topk, mode, waves, ffn, grid, comm CTAs)
    cases = [(1, 1, 256, 2, 2, "uniform", 1, True, 5, 0),
             (8, 1, 128, 2, 8, "uniform", 1, True, 9, 0),
             (8, 1, 256, 2, 8, "multinomial", 2, True, 9, 2),
             (2, 2, 200, 4, 4, "multinomial", 1, True, 4, 0),
             (2, 2, 200, 4, 4, "multinomial", 2, True, 6, 2),
             (4, 2, 256, 2, 8, "uniform", 2, True, 7, 0),
             (4, 2, 512, 4, 8, "multinomial", 4, True, 11, 3),
             (4, 2, 512, 4, 8, "multinomial", 4, False, 11, 0),
             (3, 2, 100, 3, 3, "multinomial", 1, True, 5, 0),
             (3, 2, 300, 3, 3, "multinomial", 3, True, 8, 2),
             (4, 2, 384, 8, 8, "uniform", 3, False, 6, 2)]
    for L, R, T_loc, E, topk, mode, waves, ffn, grid, cc in cases:
        lay = replay(L, R, T_loc, E, topk, mode, waves, ffn, grid=grid, cc=cc)
        st = lay.stats()
        print(f"ok L={L} R={R} T_loc={T_loc} E={E} topk={topk} {mode} Q={lay.Q} "
              f"{'ffn' if ffn else 'gemm'} grid={grid} comm={cc}: pairs/token={st['pairs_per_token']:.2f} "
              f"cross rows {st['contrib_cross']}->{st['pairs_cross']} npl={lay.npl} npr={lay.npr}")
    print("moe_tables replay: all passed")
