# SM120 (RTX 6000D) kernels, one host

SM120 PCIe nodes have no NVSwitch, no `wgmma` and no `tcgen05`, so the main
kernels do not run there. This is a separate set of BF16 kernels built on
`mma.sync`, for **one host with up to 8 GPUs and full PCIe peer access**.

Operators: GEMM+RS, GEMM+AR, AG+GEMM, Dispatch+GEMM, Dispatch+FFN+Combine and
non-causal ring attention (head dim 128).

**On a host with two CPU sockets, run all 8 GPUs with `--vnode 4`.** Each socket
then acts as one node, and the only traffic that crosses sockets is a direct
write between GPU `i` and GPU `i + 4`. Without it every GPU writes into every
peer, which collapses across the sockets (see [Why `--vnode`](#why---vnode)).

**Known issue:** one end-to-end case (MoE, 8 GPUs, 4096 tokens per GPU) fails the
output check. A follow-up run points at the torch + NCCL side of the comparison;
the case is still reported as failed. See [End to end](#end-to-end).

## What differs from the main kernels

| Main kernels rely on | On SM120 | Here |
|---|---|---|
| `wgmma` / `tcgen05` | not available | `mma.sync m16n8k16` + `ldmatrix` + `cp.async`, 128x128 tiles, 64 KB smem |
| large per-block shared memory | at most 101376 B | FFN mode uses 100352 B, ring attention 96 KB |
| NVLS multicast / reductions | no NVSwitch | peer writes into private slots plus flags; the owner GPU reduces |
| `atomicAdd` on a peer GPU | not relied on over PCIe | one slot per source on the owner, which sums them |
| warpgroup `wgmma` pipelines in ring attention | no `wgmma` | FlashAttention-2 style `mma.sync` |

All kernels are persistent CTAs that walk a fixed task order and only wait on
earlier stages. GPUs synchronise through monotonic epoch flags with system-scope
release/acquire. A device-side wait traps after `WAIT_TIMEOUT_S` seconds
(default 60, 0 disables) instead of spinning forever.

The two MoE operators send each token **once per destination GPU**, however many
of its top-k experts live there, and return one partial sum per (token, GPU).
Rows of each expert are padded to a multiple of 128.
With `--vnode`, only the tokens that have an expert on the other socket cross
it, and only their sums come back. That is about half the tokens with the
runner's uniform routing (one destination GPU per token) and nearly all of them
with multinomial top-8.

On one host no barrier is needed between calls: every kernel first waits until
all GPUs it writes to have started the same call. Every rank must make the same
sequence of launches, all launches of a context must go to one stream, and
whatever reads a result that lives in the context's arena (GEMM+AR) has to be
queued before the next launch.

## Layout

- `include/operators/sm120/`: `gemm_core` (tile GEMM), `sync` (flags, epochs),
  `tp_ops` (GEMM+RS, GEMM+AR, AG+GEMM), `moe_ops` (Dispatch+GEMM,
  Dispatch+FFN+Combine), `attn_ops` (ring attention)
- `src/sm120/`: pybind11 module (no libtorch link; takes `tensor.data_ptr()`)
- `bench/sm120/`: runners with correctness checks; `baseline_dedup.py` (torch +
  NCCL MoE baseline with the same per-GPU dedup); `run_local.sh` (single-host
  launcher without a TCP store); `env_check.py`; CPU models of the task
  schedules, routing tables and `mma` fragment layouts
- `Makefile.sm120`: standalone; the main `Makefile` is unchanged

## Build and run

Needs CUDA with `sm_120a` (tested: 13.4) and `pip install pybind11`; PyTorch is
only needed by the scripts.

```bash
make -f Makefile.sm120 CUDA_HOME=/usr/local/cuda PYTHON=python3
python3 bench/sm120/env_check.py      # the P2P matrix must be all ones
make -f Makefile.sm120 model          # CPU only, needs numpy
```

Correctness on 8 GPUs, two sockets (drop `MKERNEL_SM120_VNODE` if all 8 GPUs sit
under one socket):

```bash
MKERNEL_SM120_VNODE=4 make -f Makefile.sm120 check1 stress1 TORCHRUN=bench/sm120/run_local.sh
```

Single operator, or another GPU count:

```bash
NPROC=4 bench/sm120/run_local.sh bench/sm120/run_sm120.py gemm_rs --check
bench/sm120/run_local.sh bench/sm120/run_sm120_ep.py ffn_combine --vnode 4 --check --stress 50
```

Baselines with the same shapes:

```bash
NUM_NODES=1 bench/sm120/run_local.sh bench/nccl_baseline_bench.py gemm_rs --shapes 2048,4096,8192,16384
NPROC=4 bench/sm120/run_local.sh bench/sm120/baseline_dedup.py ffn_combine --weights bmm --shapes 8192,32768,65536
```

`baseline_dedup.py --weights` is `shared` (one weight matrix for all experts, an
optimistic lower bound), `loop`, `bmm` or `grouped` (one matrix per expert).

`--check` exits non-zero if the relative Frobenius error of the whole output
exceeds 2e-2, if the worst 128x128 tile exceeds 5e-2, or on NaN/Inf.
`--stress N` runs N more iterations, alternating two input sets, poisoning
outputs with NaN and delaying ranks randomly, and checks every one of them.
`--burst N` makes N launches with no barrier in between and then checks all N
outputs, 10 times over. `--loop` also times back-to-back calls, with and without
a barrier.

## Verification

One host, 8 x RTX 6000D (compute capability 12.0, PCIe only, two CPU sockets),
driver 615.78.08, CUDA 13.4, PyTorch 2.14.1, NCCL 2.30.7, BF16.

These runs, and all timings further down, used the first version of these
kernels. Sending only the needed rows across sockets and launching without a
barrier came later: that code compiles for `sm_120a` and passes the CPU models,
but **has not been run on GPUs**.

- All six operators pass `--check` and 50 `--stress` iterations on 8 GPUs with
  `--vnode 4`. The MoE operators were checked with uniform and multinomial
  routing, up to 131072 tokens at H=7168, I=2048.
- The MoE operators also pass on 2 and 4 GPUs of one socket, with and without
  `--vnode`.
- Relative error against an fp32 reference: 1.66e-3 to 4.56e-3.

## Performance

Speed-up = torch + NCCL time / time with these kernels; **above 1 means these
kernels are faster**. The baseline is eager PyTorch: `torch.matmul` and NCCL
collectives as separate steps, no CUDA graphs, no `torch.compile`.

### End to end

Whole-model prefill forward with real weights and random tokens; only the listed
operator is swapped. Time is the slowest GPU, 5 alternating pairs, and every
pair agreed on which side was faster. The output is checked against an fp32
reference; on 6 more inputs, with random device-side delays before each launch,
it is compared with the torch + NCCL output. The timed version needed a
one-element NCCL barrier before each call, which is included in the kernels'
time. The harness is not part of this change.

| Model | Operator swapped in | Tokens | 4 GPUs, one socket: kernels / baseline (ms) | Speed-up | 8 GPUs, `--vnode 4`: kernels / baseline (ms) | Speed-up |
|---|---|---|---|---|---|---|
| Qwen3-8B | GEMM+AR | 4096 total | 163.9 / 196.4 | 1.20 | 171.0 / 192.4 | 1.13 |
| Qwen3-8B | GEMM+AR | 8192 total | 356.2 / 431.1 | 1.21 | 361.0 / 396.5 | 1.10 |
| Qwen3-8B | AG+GEMM and GEMM+RS | 4096 total | 157.4 / 193.8 | 1.23 | 167.4 / 179.5 | 1.07 |
| Qwen3-8B | AG+GEMM and GEMM+RS | 8192 total | 302.1 / 385.4 | 1.28 | 297.2 / 336.8 | 1.13 |
| Qwen3-30B-A3B | Dispatch+FFN+Combine | 1024 per GPU | 98.6 / 123.3 | 1.25 | 190.3 / 184.8 | **0.97** |
| Qwen3-30B-A3B | Dispatch+FFN+Combine | 4096 per GPU | 365.3 / 412.8 | 1.13 | **failed the output check** | none |

The failed case matched the reference on its first input, but on the 6 delayed
inputs the worst relative difference from the torch + NCCL output was 7.7e-2,
over the limit of 3.5e-2 (the other cases: 1.3e-2 to 1.5e-2). Run again, it
failed again (4.4e-2).

A diagnostic run then compared **both** sides with the fp32 reference, on 7 inputs
and all 8 GPUs. Only one input on one GPU stands out: there the torch + NCCL
output is 8.3e-2 from the reference and these kernels are 1.4e-2 (2.7e-2 with the
8 GPUs run as one node). A layer-by-layer check with skewed launches and an A-B-A
rerun found no bad token in these kernels, and repeating an input reproduced
their output bit for bit. Why the baseline deviates was not isolated; its
unordered `index_add_` accumulation is a suspect. The check was defined before
the GPU runs and has not been changed, so **the case stays failed** and no timing
is reported for it.

For the MoE rows the routing is recorded once and replayed on both sides, and the
host-side routing-table build is not timed on either side. The baseline is the
fastest of `loop`, `bmm` and `grouped`.

### Operators, 8 GPUs with `--vnode 4`

Baseline: `bench/nccl_baseline_bench.py` (mean of 3 runs); the kernels are one run,
timed the same way, over back-to-back iterations. Ring attention is compared with
`all_gather` plus torch SDPA (no flash-attn).

| GEMM+RS | | GEMM+AR | | AG+GEMM | | Ring attention | |
|---|---|---|---|---|---|---|---|
| M | speed-up | M | speed-up | M | speed-up | S per GPU | speed-up |
| 2048 | 0.73 | 2048 | 0.81 | 4096 | 0.84 | 768 | 1.04 |
| 4096 | 0.99 | 4096 | 1.08 | 8192 | 1.00 | 1536 | 1.12 |
| 8192 | 1.14 | 8192 | 1.14 | 16384 | 1.40 | 3072 | 1.41 |
| 16384 | 1.29 | 16384 | 1.17 | 24576 | 1.37 | 6144 | 1.33 |
| | | | | | | 12288 | 1.19 |

Small problems are slower than the baseline.

### MoE operators, 4 GPUs of one socket

Against the fastest per-expert-weight baseline (`loop`, `bmm` or `grouped`, with
the same per-GPU dedup), H=7168, I=2048, 256 experts, top-8, one run per cell.

| Tokens | Dispatch+GEMM, uniform | Dispatch+GEMM, multinomial | Dispatch+FFN+Combine, uniform | Dispatch+FFN+Combine, multinomial |
|---|---|---|---|---|
| 8192 | 0.76 | 1.08 | 0.93 | 1.18 |
| 32768 | 1.11 | 1.16 | 1.07 | 1.18 |
| 65536 | 1.14 | 1.07 | 1.09 | 1.13 |

Against a baseline in which all experts share one weight matrix (not a real MoE)
the speed-up over two runs is 0.78 to 0.94 at 8192 tokens and 1.01 to 1.10 at
32768 and 65536. The deduplicated MoE operators have no 8-GPU microbenchmark yet.

### Why `--vnode`

Shader writes into peer memory on the test host, GB/s per GPU: 39 with 4 GPUs of
one socket all sending, 22.6 for one pair across sockets, 6.3 for four such pairs
at once, and 1.1 with all 8 GPUs sending to each other.

## Limitations

- **One host.** The sources also hold a two-host path (one RDMA rail per GPU)
  that has never been compiled or run; `Makefile.sm120` leaves the transport out,
  so `R == 2` without `--vnode` raises.
- BF16 only. TP operators need `M % (128 * world) == 0`, `N % 128 == 0`,
  `K % 32 == 0`; MoE needs `H % 128 == 0` and `I % 128 == 0`; ring attention is
  non-causal, head dim 128, per-GPU sequence length a multiple of 128.
- MoE routing is fixed when the context is built (tables are made on the host),
  so a serving loop with new routing every step is not covered.
- No host-memory fallback on hosts without PCIe P2P.
- The GEMM core is a plain `mma.sync` pipeline and has not been tuned much.
