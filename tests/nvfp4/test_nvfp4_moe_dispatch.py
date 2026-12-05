"""Correctness of the NVFP4 MoE Dispatch+GEMM (8x B300, one NVLink domain).

    make GPU=blackwell nvfp4-all
    python3 -m torch.distributed.run --standalone --nproc-per-node=8 \\
        tests/nvfp4/test_nvfp4_moe_dispatch.py

Checks, per rank:
  1. post_fp4 / post_sf (unswizzled) / post_dec are exactly the routed source
     tokens' NVFP4 bytes (the dispatch moves bits, it must not change them);
  2. outputs vs the fp32 GEMM of the dequantized tokens and expert weights;
  3. outputs vs the BF16 path's reference (dispatched bf16 tokens @ W_e).
Only real (non-padded) rows are compared.
"""
from __future__ import annotations

import argparse
import sys

import torch
import torch.distributed as dist

from common_nvfp4 import ROOT, dequant, init_dist, load, report, unswizzle

sys.path.insert(0, str(ROOT / "bench"))
from dispatch_gemm_blackwell_bench import (  # noqa: E402
    H, I, NUM_EXPERTS, ROW_BLOCK, build_choices, build_local_routes)


def int_list(s: str) -> list[int]:
    return [int(v) for v in s.split(",") if v]


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--shapes", type=int_list, default=[8192, 32768])
    p.add_argument("--routing", choices=("uniform", "multinomial"), default="multinomial")
    p.add_argument("--dispatch-sms", type=int, default=24)
    p.add_argument("--gemm-sms", type=int, default=124)
    args = p.parse_args()

    rank, W = init_dist()
    mod = load("dispatch_gemm_blackwell_nvfp4")
    assert mod.moe_h == H and mod.moe_i == I
    ok = True
    for num_tokens in args.shapes:
        choices = build_choices(num_tokens, args.routing, rank)
        pull, padded, _, _ = build_local_routes(choices, rank, W)
        local_tokens = num_tokens // W
        local_experts = NUM_EXPERTS // W
        N = pull.size(0)

        torch.manual_seed(42 + rank)
        x = (torch.randn((local_tokens, H), device="cuda") / H ** 0.25).bfloat16()
        bufs = {}
        for name, shape, dt in (("fp4", (local_tokens, H // 2), torch.uint8),
                                ("sf", (local_tokens, H // 16), torch.uint8),
                                ("dec", (local_tokens,), torch.float32)):
            bufs[name] = mod.DistBuffer(shape, dtype=dt, local_rank=rank, local_world_size=W,
                                        multicast=False, backing="vmm")
        mod.moe_nvfp4_quantize_tokens(x, bufs["fp4"], bufs["sf"], bufs["dec"])

        torch.manual_seed(100 + rank)
        w = (torch.randn((local_experts, H, I), device="cuda") / H ** 0.25).bfloat16()
        wq, wsf, wdec = mod.moe_nvfp4_quantize_weights(w)

        s_fp4, s_sf, s_dec = mod.moe_nvfp4_post_shapes(N)
        post_fp4 = torch.zeros(tuple(s_fp4), device="cuda", dtype=torch.uint8)
        post_sf = torch.zeros(tuple(s_sf), device="cuda", dtype=torch.uint8)
        post_dec = torch.zeros(tuple(s_dec), device="cuda", dtype=torch.float32)
        row_ready = torch.zeros(-(-N // ROW_BLOCK), device="cuda", dtype=torch.int32)
        outputs = torch.zeros((N, I), device="cuda", dtype=torch.bfloat16)
        torch.cuda.synchronize()
        dist.barrier()
        mod.moe_dispatch_gemm_blackwell_nvfp4(
            bufs["fp4"], bufs["sf"], bufs["dec"], post_fp4, post_sf, post_dec, pull, row_ready,
            wq, wsf, wdec, outputs, padded,
            num_dispatch_sms=args.dispatch_sms, num_gemm_sms=args.gemm_sms)
        torch.cuda.synchronize()

        # Gather every rank's wire data and bf16 tokens to build the expected rows.
        def gather(t):
            out = torch.empty((W * t.shape[0],) + tuple(t.shape[1:]), device="cuda", dtype=t.dtype)
            dist.all_gather_into_tensor(out, t.contiguous())
            return out
        g_fp4, g_sf = gather(bufs["fp4"].data_), gather(bufs["sf"].data_)
        g_dec, g_x = gather(bufs["dec"].data_), gather(x)
        valid = pull[:, 0] >= 0
        src = pull[valid, 0].long() * local_tokens + pull[valid, 1].long()

        post_sf_lin = unswizzle(post_sf, N, H)
        exact = (torch.equal(post_fp4[valid], g_fp4[src]) and
                 torch.equal(post_sf_lin[valid], g_sf[src]) and
                 torch.equal(post_dec[valid], g_dec[src]))
        exact = bool(exact)
        v = torch.tensor([int(exact)], device="cuda")
        dist.all_reduce(v, op=dist.ReduceOp.MIN)
        if rank == 0:
            print(f"{'PASS' if v.item() else 'FAIL'}  dispatch moved NVFP4 bytes exactly "
                  f"(tokens={num_tokens})", flush=True)
        ok &= bool(v.item())

        deq_rows = torch.zeros((N, H), device="cuda")
        deq_rows[valid] = dequant(g_fp4[src], g_sf[src], g_dec[src])
        x_rows = torch.zeros((N, H), device="cuda")
        x_rows[valid] = g_x[src].float()
        ref_q = torch.zeros((N, I), device="cuda")
        ref_bf = torch.zeros((N, I), device="cuda")
        begin = 0
        for e, rows in enumerate(padded.cpu().tolist()):
            if rows:
                w_deq = dequant(wq[e], unswizzle(wsf[e], I, H), wdec[e:e + 1])  # [I, H]
                ref_q[begin:begin + rows] = deq_rows[begin:begin + rows] @ w_deq.T
                ref_bf[begin:begin + rows] = x_rows[begin:begin + rows] @ w[e].float()
                begin += rows
        ok &= report(rank, f"MoE Dispatch+GEMM nvfp4 tokens={num_tokens}",
                     outputs[valid], ref_q[valid], ref_bf[valid])
        del bufs, post_fp4, post_sf, post_dec, outputs, wq, wsf, w
        torch.cuda.empty_cache()
        dist.barrier()

    if rank == 0:
        print("ALL PASS" if ok else "SOME CHECKS FAILED", flush=True)
    dist.destroy_process_group()
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
