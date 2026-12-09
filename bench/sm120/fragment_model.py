#!/usr/bin/env python3
"""CPU emulation of the mma.sync fragment / ldmatrix / swizzle index math.

No GPU needed: replays, lane by lane, what one warp does in
  - gemm_core.cuh   compute_stage (128x128x32 tile, 8 warps)
  - attn_ops.cuh    ring attention inner loop (16 query rows per warp)
using the PTX-documented fragment layouts of ldmatrix(.trans) and
mma.m16n8k16.row.col, and compares with numpy. This checks the addressing
and fragment bookkeeping, not the hardware itself.
"""
from __future__ import annotations

import numpy as np

# ---- PTX semantics --------------------------------------------------------


def b_off(row, ch):
    return row * 256 + ((ch ^ (row & 7)) << 4)


def a_off(row, ch):
    return row * 64 + ((ch ^ ((row >> 1) & 3)) << 4)


class Smem:
    """Byte-addressed smem holding float values per 2-byte element."""

    def __init__(self, nbytes):
        self.v = np.zeros(nbytes // 2, dtype=np.float64)

    def store16(self, addr, vals8):
        assert addr % 16 == 0
        self.v[addr // 2: addr // 2 + 8] = vals8

    def row8(self, addr):
        return self.v[addr // 2: addr // 2 + 8]


def ldmatrix_x4(sm, addrs, trans=False):
    """addrs[lane] = row address supplied by lane; returns regs[lane][4] (pairs)."""
    regs = [[None] * 4 for _ in range(32)]
    for i in range(4):
        M = np.stack([sm.row8(addrs[8 * i + r]) for r in range(8)])  # 8x8
        for lane in range(32):
            g, q = lane // 4, lane % 4
            if not trans:
                regs[lane][i] = (M[g, 2 * q], M[g, 2 * q + 1])
            else:
                regs[lane][i] = (M[2 * q, g], M[2 * q + 1, g])
    return regs


def mma(c, a, b0, b1):
    """c[lane][4] += A(16x16) B(16x8) with per-lane fragments."""
    A = np.zeros((16, 16)); B = np.zeros((16, 8))
    for lane in range(32):
        g, q = lane // 4, lane % 4
        for j in range(2):
            A[g, 2 * q + j] = a[lane][0][j]
            A[g + 8, 2 * q + j] = a[lane][1][j]
            A[g, 2 * q + 8 + j] = a[lane][2][j]
            A[g + 8, 2 * q + 8 + j] = a[lane][3][j]
            B[2 * q + j, g] = b0[lane][j]
            B[2 * q + 8 + j, g] = b1[lane][j]
    C = A @ B
    for lane in range(32):
        g, q = lane // 4, lane % 4
        c[lane][0] += C[g, 2 * q]; c[lane][1] += C[g, 2 * q + 1]
        c[lane][2] += C[g + 8, 2 * q]; c[lane][3] += C[g + 8, 2 * q + 1]


def bf16(x):
    x = np.asarray(x, dtype=np.float32)
    u = x.view(np.uint32).astype(np.uint64)
    u = ((u + 0x7FFF + ((u >> 16) & 1)) >> 16) << 16
    return u.astype(np.uint32).view(np.float32).astype(np.float64)


# ---- gemm_core compute_stage ---------------------------------------------


def check_gemm(seed=0):
    rng = np.random.default_rng(seed)
    A = rng.standard_normal((128, 32)); B = rng.standard_normal((32, 128))
    sm = Smem(16384)
    for row in range(128):
        for ch in range(4):
            sm.store16(a_off(row, ch), A[row, ch * 8:(ch + 1) * 8])
    for row in range(32):
        for ch in range(16):
            sm.store16(8192 + b_off(row, ch), B[row, ch * 8:(ch + 1) * 8])
    C = np.zeros((128, 128))
    for warp in range(8):
        wm, wn = warp & 3, warp >> 2
        acc = [[[[0.0] * 4 for _ in range(32)] for _ in range(8)] for _ in range(2)]
        for kk in range(2):
            a = []
            for mi in range(2):
                a.append(ldmatrix_x4(sm, [a_off(wm * 32 + mi * 16 + (l & 15), kk * 2 + (l >> 4))
                                          for l in range(32)]))
            b = [None] * 8
            for np_ in range(4):
                r = ldmatrix_x4(sm, [8192 + b_off(kk * 16 + (l & 7) + (((l >> 3) & 1) << 3),
                                                  (wn * 64 + np_ * 16) // 8 + (l >> 4))
                                     for l in range(32)], trans=True)
                b[2 * np_] = ([r[l][0] for l in range(32)], [r[l][1] for l in range(32)])
                b[2 * np_ + 1] = ([r[l][2] for l in range(32)], [r[l][3] for l in range(32)])
            for mi in range(2):
                for ni in range(8):
                    mma(acc[mi][ni], a[mi], b[ni][0], b[ni][1])
        for mi in range(2):
            for ni in range(8):
                for l in range(32):
                    r = wm * 32 + mi * 16 + (l >> 2); c = wn * 64 + ni * 8 + (l & 3) * 2
                    C[r, c], C[r, c + 1] = acc[mi][ni][l][0], acc[mi][ni][l][1]
                    C[r + 8, c], C[r + 8, c + 1] = acc[mi][ni][l][2], acc[mi][ni][l][3]
    err = np.abs(C - A @ B).max()
    assert err < 1e-9, err
    return err


# ---- attention warp ---------------------------------------------------------


def check_attn(nblocks=3, seed=0, warp=5):
    rng = np.random.default_rng(seed)
    D, BK = 128, 64
    Q = bf16(rng.standard_normal((128, D)) * D ** -0.25)
    K = bf16(rng.standard_normal((nblocks * BK, D)) * D ** -0.25)
    V = bf16(rng.standard_normal((nblocks * BK, D)) * D ** -0.25)
    scale_log2 = 1.4426950408889634 / np.sqrt(D)
    sQ = Smem(128 * 256)
    for r in range(128):
        for ch in range(16):
            sQ.store16(b_off(r, ch), Q[r, ch * 8:(ch + 1) * 8])
    qf = [ldmatrix_x4(sQ, [b_off(warp * 16 + (l & 15), kk * 2 + (l >> 4)) for l in range(32)])
          for kk in range(8)]
    o = [[[0.0] * 4 for _ in range(32)] for _ in range(16)]
    m = [[-np.inf, -np.inf] for _ in range(32)]
    lsum = [[0.0, 0.0] for _ in range(32)]
    for blk in range(nblocks):
        sK, sV = Smem(BK * 256), Smem(BK * 256)
        for r in range(BK):
            for ch in range(16):
                sK.store16(b_off(r, ch), K[blk * BK + r, ch * 8:(ch + 1) * 8])
                sV.store16(b_off(r, ch), V[blk * BK + r, ch * 8:(ch + 1) * 8])
        s = [[[0.0] * 4 for _ in range(32)] for _ in range(8)]
        for kk in range(8):
            for np_ in range(4):
                r = ldmatrix_x4(sK, [b_off(np_ * 16 + (l & 7) + ((l >> 4) << 3),
                                           kk * 2 + ((l >> 3) & 1)) for l in range(32)])
                mma(s[2 * np_], qf[kk], [r[l][0] for l in range(32)], [r[l][1] for l in range(32)])
                mma(s[2 * np_ + 1], qf[kk], [r[l][2] for l in range(32)], [r[l][3] for l in range(32)])
        for h in range(2):
            mx = [max(max(s[a][l][2 * h], s[a][l][2 * h + 1]) for a in range(8)) for l in range(32)]
            mx = [max(mx[l], mx[l ^ 1]) for l in range(32)]
            mx = [max(mx[l], mx[l ^ 2]) for l in range(32)]
            for l in range(32):
                m_new = max(m[l][h], mx[l] * scale_log2)
                alpha = 2.0 ** (m[l][h] - m_new) if np.isfinite(m[l][h]) else 0.0
                m[l][h] = m_new
                rs = 0.0
                for a in range(8):
                    for j in range(2):
                        s[a][l][2 * h + j] = 2.0 ** (s[a][l][2 * h + j] * scale_log2 - m_new)
                        rs += s[a][l][2 * h + j]
                lsum[l][h] = lsum[l][h] * alpha + rs
                for a in range(16):
                    o[a][l][2 * h] *= alpha; o[a][l][2 * h + 1] *= alpha
        for kk in range(4):
            a = [[tuple(bf16([s[2 * kk][l][0], s[2 * kk][l][1]])),
                  tuple(bf16([s[2 * kk][l][2], s[2 * kk][l][3]])),
                  tuple(bf16([s[2 * kk + 1][l][0], s[2 * kk + 1][l][1]])),
                  tuple(bf16([s[2 * kk + 1][l][2], s[2 * kk + 1][l][3]]))] for l in range(32)]
            for dp in range(8):
                r = ldmatrix_x4(sV, [b_off(kk * 16 + (l & 7) + (((l >> 3) & 1) << 3),
                                           dp * 2 + (l >> 4)) for l in range(32)], trans=True)
                mma(o[2 * dp], a, [r[l][0] for l in range(32)], [r[l][1] for l in range(32)])
                mma(o[2 * dp + 1], a, [r[l][2] for l in range(32)], [r[l][3] for l in range(32)])
    out = np.zeros((16, D))
    for h in range(2):
        tot = [lsum[l][h] for l in range(32)]
        tot = [tot[l] + tot[l ^ 1] for l in range(32)]
        tot = [tot[l] + tot[l ^ 2] for l in range(32)]
        for l in range(32):
            row = (l >> 2) + h * 8
            for a in range(16):
                col = a * 8 + (l & 3) * 2
                out[row, col] = o[a][l][2 * h] / tot[l]
                out[row, col + 1] = o[a][l][2 * h + 1] / tot[l]
    q = Q[warp * 16:(warp + 1) * 16]
    sc = q @ K.T / np.sqrt(D)
    p = np.exp(sc - sc.max(1, keepdims=True))
    ref = (p / p.sum(1, keepdims=True)) @ V
    err = np.linalg.norm(out - ref) / np.linalg.norm(ref)
    assert err < 1e-2, err
    return err


if __name__ == "__main__":
    print(f"gemm_core compute_stage: max abs err {check_gemm():.2e}")
    for w in (0, 5, 7):
        print(f"ring attention warp {w}: rel err {check_attn(warp=w):.2e} (P rounded to bf16)")
    print("fragment model: all passed")
