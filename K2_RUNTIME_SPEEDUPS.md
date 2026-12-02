# Runtime speedups shipped on `k2-speed` (measured)

The numbers in `README.md` and `PR_DESCRIPTION.md` up to 2026-10-27 describe the runtime as it stood
when PR #2762 was opened (`k2-t16`, head `36a6fc18`). Since then a **12-commit speed branch,
`k2-speed`**, has been measured on the same RTX 3060 and the same released artifact
(`…k2-3.34bpw.gguf`, md5 `584a86cb105e9771e6b30d3c7f08f52d` — verified before benchmarking).

**None of this is in the PR yet.** The branch is local/unpushed, and it also carries unrelated
Spark-architecture work, so a PR update would have to be the kernel commits alone, rebased onto
`k2-t16`.

## The kernels

| commit | what changed | measured |
|---|---|---|
| `983279b2` | affine-integer trellis decode (no fp16 codebook step) | basis for the rest |
| `eb3f3785` | `inv_perm` staged in shared memory | +10 % |
| `6c16c9c2` | band-staged trellis words + precomputed index table | +32 % total |
| `3c3f8161` | fuse `su`/`sv` into the Hadamard rotations — 5 kernels → 3 per matmul | — |
| `82e19a4e` | CPU path: fused Hadamard scales | — |
| `fe862a56` | JIT materialisation — decode each tensor once into Q8_0, then stock MMQ | — |
| `36d53965` | stage the four decode tiles in shared memory (768 B) | — |
| `9786fa6c` | byte sum via `dp4a` instead of 3 shifts + 3 ands + 3 adds | **+2 %** |
| `925b5790` | one warp per 128-point Hadamard, no smem, no barriers | **+1.6 %** |
| `b4ca6dea` | GEMV: back to 2 output tiles per block | **decode +12.5 % on the 3B** |
| `a15902c4` | GEMV: activation pair via one `float2` instead of two scalars | — |
| `791c1711` | drop the dead clamp in the decode kernel (bit-exact) | **+2.4 % prefill** |

All are bit-exact for the same pack (PPL unchanged to 4 dp where re-measured).

## Arm-level result

Protocol: `llama-bench -p 512 -n 128 -r 5 -ngl 99 -t 6`, one warmup pass first (the card idles at
210 MHz, so a cold first rep swings prefill by 20-30 %), same session, same binary, artifact md5
verified.

**Qwen2.5-1.5B, 3.34 body bpw** (1.11 GiB in VRAM)

| arm | prefill pp512 | decode tg128 |
|---|---:|---:|
| **K2** | **5,660 ± 475** | **202.7 ± 0.9** |
| `IQ3_KS` 3.19 bpw | 8,700 ± 1,054 | 191.2 ± 0.5 |
| `IQ4_KS` 4.25 bpw | 8,614 ± 1,323 | 177.0 ± 0.1 |

**Qwen2.5-3B, 3.46 body bpw** (1.81 GiB)

| arm | prefill pp512 | decode tg128 |
|---|---:|---:|
| **K2** | **3,132 ± 156** | **113.7 ± 0.4** |
| `IQ3_KS` | 4,797 ± 364 | 123.9 ± 0.4 |
| `IQ4_KS` | 4,799 ± 477 | 122.6 ± 0.2 |

## Protocol warning — the two numbers in print are not comparable

The figures published before this note (decode **174–176 t/s**, prefill **3.18–3.25k**) were read
from **`llama-server`'s `/slots` counters** (`predicted_per_second` / `prompt_per_second`, via
`qat_tools/reliable_ab.py`). Everything in this document is **`llama-bench`**. The two paths differ
by sampling/tokenisation overhead, so a `llama-bench` figure and a `/slots` figure must never be
subtracted from one another — the earlier draft of this file did exactly that and its "+76 % prefill"
was an artefact of the tool swap, not of the kernels.

**What is solid** (one tool, one session, same artifact):

| | K2 | `IQ3_KS` | `IQ4_KS` | verdict |
|---|---:|---:|---:|---|
| 1.5B prefill pp512 | 5,660 | 8,700 | 8,614 | 34.9 % / 34.3 % behind |
| 1.5B decode tg128 | 202.7 | 191.2 | 177.0 | 6.0 % / 15.0 % ahead |
| 3B prefill pp512 | 3,132 | 4,797 | 4,799 | 34.7 % behind |
| 3B decode tg128 | 113.7 | 123.9 | 122.6 | 8.2 % behind |

**What is pending**: a like-for-like before/after. The pre-`k2-speed` binary is still on disk
(`ik_llama-k2/build-cuda/bin/llama-bench`, built 2026-10-26), so the A/B is one command per arm once
the GPU is free:

```bash
# old build vs new, same tool, same models, same session
build-cuda/bin/llama-bench -m <pack> -p 512 -n 128 -r 5 -ngl 99 -t 6
build-spark/bin/llama-bench -m <pack> -p 512 -n 128 -r 5 -ngl 99 -t 6
```

## Where the remaining prefill gap comes from

Unchanged from the PR analysis: prefill materialises the trellis once per chunk and then runs the
stock int8 MMQ path, so it pays a construction cost per chunk that the native int8 types do not have.
The 12 commits above cut that cost by ~40 %, not to zero. Removing the trellis decode entirely moves
pp512 by 16 %, which bounds what any further kernel work can recover.

## The 7B case — the deficit is the per-graph materialisation, not the matmul (2026-12-02)

One box, one binary (`build-spark`), 5 reps, `-p 2048 -n 0`, one model per run; the 7B artefact is
`k2_7b_kl3m1e5.gguf` (3.18 bpw body). The FFN fusion is OFF in every row (see point 3).

| arm | pp2048 ub512 | pp2048 ub2048 |
|---|---:|---:|
| shipped | 1,942 | 2,186 |
| `K2_SKIP_DEC=1` — weight decode stubbed out (TIMING ONLY, weights are garbage) | 2,333 | 2,378 |
| IK3_KS, same protocol | 2,410 | 2,405 |
| `K2_FFN_FUSE=1` — faster, numerically WRONG (point 3) | — | 2,296 |

1. **The decode is the whole gap.** Stubbing it takes the 7B to 2,378, i.e. parity with IK3_KS (2,405,
   −1.1 %). The MMQ path is not the deficit, so no further kernel work on the matmul can close it; only
   not paying the materialisation can.
2. **Materialising the output head is neutral here, and was not before.** `K2_DEC_MAX_MB=0` (545 MB as
   Q8_0_K2, over the 128 MB per-tensor cap) reads 2,185 vs 2,186 while costing 548 MB of compute buffer
   (1,244 → 1,792 MiB at ub 2048, load-only measurement, so not a `logits_all` artefact). It measured
   +3.1 % on the *fused* graph. Do not quote it as a standalone win.
3. **`K2_FFN_FUSE=1` is worth ~+5 % and is currently numerically wrong.** It is 2,296 vs 2,186 at
   ub 2048, but the deferred output rotation needs the `k2_fwht128` revision the swiglu kernel was
   written against, and that revision was lost on 2026-12-01 (this file was truncated by an editing
   accident and its tail restored from HEAD). With HEAD's fwht the fused path is garbage — 2-chunk
   perplexity 138,671 versus 5.2064 — so it is opt-in until the fwht is restored. Every other number in
   this file was measured with the fusion off.

