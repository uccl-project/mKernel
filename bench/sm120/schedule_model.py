#!/usr/bin/env python3
"""CPU model of the task schedules in include/operators/sm120/{tp,attn}_ops.cuh.

Run: python3 bench/sm120/schedule_model.py  (no GPU needed). It replays the
kernels' task lists for several L / R / grid sizes with random interleaving and
checks that no schedule deadlocks and every rank ends with the right tiles.
Keep the index math in sync with the .cuh files when changing either. The
attention model checks the flag/arrival protocol only. The MoE kernels are not
modelled here: their schedule, flags, index tables and data movement are
replayed by bench/sm120/moe_tables.py (Sim).
"""
# Host-side model of the SM120 task schedules (index math copied from tp_ops.cuh).
# Verifies: no deadlock with G co-resident CTAs, every wait eventually satisfied,
# and the data each rank ends with equals the mathematical result.
import random

def decode(task, nb, items, cost):
    """mk120::Lanes::decode."""
    per = (items + nb - 1) // nb
    u = 0
    while True:
        for lane in range(3):
            b = u - lane
            if b < 0 or b >= nb:
                continue
            first = b * per
            count = min(per, items - first)
            if count <= 0:
                continue
            size = cost[lane] * count
            if task < size:
                return lane, first, count, task
            task -= size
        u += 1


def n_batches(R, batches, items):
    return max(1, min(batches, items)) if R == 2 else 1


def arrive(arrival, peer, idx):
    assert (peer, idx) not in arrival, ("arrival flag released twice", peer, idx)
    arrival.add((peer, idx))


def sim_rs(L, R, Ms_tiles, NT, AR, G, seed, batches):
    W = L*R; T = Ms_tiles*NT; two = R == 2
    slots = {}      # (node, reducer, blk, src, t) -> frozenset of contributions
    flags = set()
    recv = {}; arrival = set()   # keyed ((node, gpu), idx)
    C = {}; done = set(); out = {}
    nb = n_batches(R, batches, T)
    cost = [2*L+1 if two else L, 1, 1 if (AR and two) else 0]
    def step(n, g, task):
        """return True if executed, False if blocked"""
        me = n*L+g
        lane, first, count, i = decode(task, nb, T, cost)
        nrem = L*count if two else 0
        ncomp = nrem + L*count
        def reduce(blk, t, extra):
            if not all((n, g, blk, s, t) in flags for s in range(L)): return None
            v = frozenset().union(*[slots[(n, g, blk, s, t)] for s in range(L)])
            return v if extra is None else v | extra
        if lane == 0 and i < ncomp:
            pr = i < nrem
            if not pr: i -= nrem
            t = first + i // L; go = (i+g) % L; no = (1-n) if pr else n; o = no*L+go; blk = 1 if pr else 0
            slots[(n, go, blk, g, t)] = frozenset({(me, o, t)})
            flags.add((n, go, blk, g, t)); return True
        if lane == 0:
            t = first + (i - ncomp)
            v = reduce(1, t, None)
            if v is None: return False
            recv[((1-n, g), t)] = v; arrive(arrival, (1-n, g), t); return True
        t = first + i
        if lane == 1:
            extra = None
            if two:
                if ((n, g), t) not in arrival: return False
                extra = recv[((n, g), t)]
            v = reduce(0, t, extra)
            if v is None: return False
            if not AR:
                out[(me, t)] = v; return True
            if two:
                recv[((1-n, g), T+t)] = v; arrive(arrival, (1-n, g), T+t)
            for q in range(L):
                C[(n, q, me, t)] = v; done.add((n, q, me, t))
            return True
        if ((n, g), T+t) not in arrival: return False
        v = recv[((n, g), T+t)]; o = (1-n)*L+g
        for q in range(L):
            C[(n, q, o, t)] = v; done.add((n, q, o, t))
        return True
    r = run_tasks(R, L, G, seed, lambda n, g: sum(cost)*T, step)
    if r != "ok":
        return r
    for n in range(R):
        for g in range(L):
            me = n*L+g
            for t in range(T):
                if not AR:
                    assert out[(me, t)] == frozenset((q, me, t) for q in range(W)), (me, t)
            if AR:
                for o in range(W):
                    for t in range(T):
                        assert (n, g, o, t) in done
                        assert C[(n, g, o, t)] == frozenset((q, o, t) for q in range(W))
    return "ok"

def sim_ag(L, R, RT, NT, NS, G, seed, batches):
    W = L*R; two = R == 2
    afull = {}; flags = set(); arrival = set(); C = {}
    nb = n_batches(R, batches, RT)
    cost = [NS, (NS if two else 0) + L*NT, L*NT if two else 0]
    def step(n, g, task):
        me = n*L+g
        lane, first, count, i = decode(task, nb, RT, cost)
        if lane == 0:
            rt, s = first + i // NS, i % NS
            for q in range(L): afull[(n, q, me, rt, s)] = (me, rt, s); flags.add((n, q, me, rt, s))
            if two:
                afull[(1-n, g, me, rt, s)] = (me, rt, s); arrive(arrival, (1-n, g), rt*NS+s)
            return True
        if two and lane == 1:
            if i < NS*count:
                rt, s = first + i // NS, i % NS; src = (1-n)*L+g
                if ((n, g), rt*NS+s) not in arrival: return False
                v = afull[(n, g, src, rt, s)]
                for q in range(L):
                    if q != g: afull[(n, q, src, rt, s)] = v
                    flags.add((n, q, src, rt, s))
                return True
            i -= NS*count
        local = lane == 1
        ntile = count*NT
        t, bi = i % ntile, i // ntile
        q = (n if local else 1-n)*L + (g+bi) % L
        rt, tc = first + t // NT, t % NT
        if not all((n, g, q, rt, s) in flags for s in range(NS)): return False
        for s in range(NS): assert afull[(n, g, q, rt, s)] == (q, rt, s)
        assert (me, q, rt, tc) not in C
        C[(me, q, rt, tc)] = True
        return True
    r = run_tasks(R, L, G, seed, lambda n, g: sum(cost)*RT, step)
    if r != "ok":
        return r
    for me in range(W):
        for q in range(W):
            for rt in range(RT):
                for tc in range(NT): assert (me, q, rt, tc) in C
    return "ok"


def run_tasks(R, L, G, seed, counts_fn, step):
    """Persistent-CTA replay: CTA b of GPU (n, g) runs tasks b, b+G, ... in order."""
    rnd = random.Random(seed)
    tot = {(n, g): counts_fn(n, g) for n in range(R) for g in range(L)}
    cur = {(n, g, b): (b if b < tot[(n, g)] else None)
           for n in range(R) for g in range(L) for b in range(G)}
    while True:
        live = [k for k, v in cur.items() if v is not None]
        if not live: return "ok"
        rnd.shuffle(live); prog = False
        for k in live:
            if step(k[0], k[1], cur[k]):
                prog = True; nx = cur[k] + G
                cur[k] = nx if nx < tot[(k[0], k[1])] else None
        if not prog: return "DEADLOCK"

def sim_attn(L, R, BH, QB, NS, G, seed, batches):
    W = L*R; two = R == 2; flags = set(); arrival = set()
    nb = n_batches(R, batches, BH)
    cost = [NS, (NS if two else 0) + QB, 0]
    def order(n, g):
        return [n*L + (g+i) % L for i in range(L)] + \
               ([(1-n)*L + (g+j) % L for j in range(L)] if two else [])
    def step(n, g, task):
        me = n*L+g
        lane, first, count, i = decode(task, nb, BH, cost)
        if lane == 0:
            bh, sl = first + i // NS, i % NS
            for q in range(L): flags.add(("kv", n, q, me, bh, sl))
            if two: arrive(arrival, (1-n, g), bh*NS+sl)
            return True
        assert lane == 1
        if two:
            if i < NS*count:
                bh, sl = first + i // NS, i % NS
                if ((n, g), bh*NS+sl) not in arrival: return False
                for q in range(L): flags.add(("kv", n, q, (1-n)*L+g, bh, sl))
                return True
            i -= NS*count
        bh, qb = first + i // QB, i % QB
        srcs = order(n, g)
        assert sorted(srcs) == list(range(W))
        if not all(("kv", n, g, s_, bh, sl) in flags for s_ in srcs for sl in range(NS)):
            return False
        assert ("o", me, bh, qb) not in flags
        flags.add(("o", me, bh, qb)); return True
    r = run_tasks(R, L, G, seed, lambda n, g: sum(cost)*BH, step)
    if r == "ok":
        for me in range(W):
            for bh in range(BH):
                for qb in range(QB): assert ("o", me, bh, qb) in flags
    return r

for L, R in [(8, 2), (8, 1), (4, 2), (2, 2), (1, 2)]:
    for G in [1, 3, 7, 64]:
        for seed in range(3):
            for batches in ([1, 3, 8] if R == 2 else [8]):
                for AR in [0, 1]:
                    r = sim_rs(L, R, 2, 3, AR, G, seed, batches)
                    assert r == "ok", (L, R, G, AR, batches, r)
                for NS in [1, 3]:
                    r = sim_ag(L, R, 2 + seed * 3, 3, NS, G, seed, batches)
                    assert r == "ok", ("ag", L, R, G, NS, batches, r)
for L, R in [(8, 2), (8, 1), (4, 2), (2, 2), (1, 2)]:
    for G in [1, 3, 64]:
        for seed in range(2):
            for batches in ([1, 3, 8] if R == 2 else [8]):
                for NS in [1, 3]:
                    r = sim_attn(L, R, 3 + 7 * seed, 2, NS, G, seed, batches)
                    assert r == "ok", ("attn", L, R, G, NS, batches, r)
print("all schedules ok")
