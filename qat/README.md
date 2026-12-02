# `qat/` — the SantanaQAT stage, verbatim from the run record

These files are copies of the scripts that produced the released SantanaQAT pack, taken from the
run record on 2026-11-14 and refreshed on 2026-12-02. They are here so that the README's headline
claim (*1.5B, +6.1 coding points, 10 min QAT*) can be reproduced from a cold clone instead of trusted.

**Provenance.** Copied byte-for-byte from `/home/titan/qat_tools/` (private run record). Nothing in
this directory has been edited for release except the comment at `k2_payload_linear.py:113` (see §5).
md5 of the copies:

```
c08035117efce51346461784b952fc6e  k2_qat_pilot.py
84775a58580a1ef42ba3da268f844733  k2_block_qat_v5.py
3ff541abb8286a5612c7b76640811d80  k2_payload_linear.py
3592789620d1f9429cccc79556bf1650  k2_fused_triton.py
f6fee1c0ee9fbe21fe04765df76b2f72  k2_codec.py
da498b563124931d4c074480372429d5  k2_mix_qat_corpus.py
55ad64d331162bbd1b6bc9058053f7d4  k2_teacher_cache_local.py
b786787835db7c13363adfac3df46cfb  k2_code_bench.py
a3b3a9fe1fb53ce7c3eb13b321b84a35  k2_task_bench.py
cf834d06284f5d29e49ded50efa1c0f3  k2_retention.py
2e88f50632a46aac5e574ae32ad9213c  k2_qat_diagnose.py
7e956f63000e45b8feb5e26fd64fa4bb  k2_plateau_watch.py
```

**What changed in the 2026-12-02 refresh** (three files; the rest are unchanged):

| file | change | why |
|---|---|---|
| `k2_block_qat_v5.py` | `--shuffle`, `--seed` | the corpus reader walks rows **from the front**, so a 1,500-step arm sees rows 0..1499 of 53,702. `--shuffle` draws from a seeded permutation of the whole pool; it is refused together with `--tgt-cache`, whose tensors are positional. |
| `k2_block_qat_v5.py`, `k2_qat_pilot.py` | `--ema`, `--ema-start` | iterate averaging of `su`/`sv` exported instead of the best-gate snapshot. **Closed: measured worse on both axes**, kept for the record. |
| `k2_task_bench.py` | `--arc-split {ARC-Easy,ARC-Challenge}` (default Easy), `--n 0` = whole set, per-block position breakdown | ARC-Easy is **saturated** for a 7B (97.5 %, 2.5 points of headroom) and the set is ordered by source, so a prefix slice is biased. The position breakdown makes that visible instead of hidden. |


## 1. Which trainer produced which artifact — get this right first

There are **two** trainers and they are not interchangeable:

| trainer | what it holds in memory | produced |
|---|---|---|
| **`k2_qat_pilot.py`** | the trellis decoded **once** to `w_rot` (f32 by default; `--wrot-f16` halves that operand) | the **published 1.5B numbers**: PPL 10.2886 / coding 79.7 % (general, `poolv3b65`), 10.1760 / 78.0 (cleared, wiki) |
| **`k2_block_qat_v5.py`** | the **trellis in VRAM**, weights decoded per forward (`--payload`) | the 7B arm and everything with a f16 master that does not fit 12 GB |

Quoting a `k2_block_qat_v5.py` run as if it were the 1.5B artifact (or vice versa) is the same class
of error as confusing the PTQ and SantanaQAT GGUF files.

**How to tell them apart from an artifact** (no log needed): the pilot writes **197 tensors whose
inner keys are exactly `su`/`sv`, in f32**; the block trainer writes **six keys (`su, sv, su0,
sv0, gate0, gate`) cast to f16**. The released 1.5B scales carry the pilot's signature.

**Memory, which is the real constraint on where it can run** (venue is not part of the recipe): the
pilot's default is f32 masters + f32 `w_rot`, which peaks ~11.6 GiB at 1.5B on 512-token steps and
does not fit a 12 GB card. A local 1.5B run therefore needs `--wrot-f16` (the released recipe uses
it) and/or `--hf-dtype f16`; the block trainer's payload path is the alternative (5.4 GiB at 1.5B).

## 2. Reproduce the 1.5B headline

Inputs: `Qwen/Qwen2.5-1.5B`, its K2 pack (`pipeline/qwen15_3.34bpw/` recipe → `convert.py`, ~19.4 min on
one 3060), the QAT corpus (§2.1), and a teacher cache (§2.2).

```bash
# 1.5B, general arm: CE + 10*KL, lr 5e-5, cosine, warmup 100, 1500 steps, head frozen
python qat/k2_qat_pilot.py --hf Qwen/Qwen2.5-1.5B --exl3 <pack> \
    --steps 1500 --lr 5e-5 --head-lr 0 --loss kl+ce --kl-weight 10 \
    --eval-chunks 4 --eval-every 250 --wrot-f16 --cosine --warmup 100 \
    --data-npz poolv3b65.npz --out scales_15b_general.pt
```
`k2_apply_scales.py` (in the run record) writes the scales into a pack copy; `k2_gguf_rewrite.py`
assembles the GGUF. Expect **10.2886 PPL (20 chunks, `-c 512`)** and **79.7 % coding (246 items)**.

### 2.1 The corpus (`poolv3b65.npz`) — and why it is duplicated
Built with `k2_mix_qat_corpus.py` from five sources at **63.6 % wiki / 19.3 % code / 8.8 % chat /
11.1 % math / 8.0 % ubergarm** = 53,702 blocks (27.5M tokens). The builder interleaves sources
round-robin and **wraps shorter ones** so the ratio survives random sampling; the result is
**27.5M presentations of 5.04M unique tokens (5.46x, 18.3 % unique rows)**.
**This duplication is deliberate. Do not deduplicate it for `--data-npz` or for the teacher cache.**
The *encode* trace is the opposite case (its Hessian wants diverse text, so it uses the unique rows).

### 2.2 The teacher cache
`k2_teacher_cache_local.py` builds the top-k teacher logits in exactly the format the trainer expects
(`{"lp", "ids", "n_tr", "N"}`). The cache's `n_tr` **must equal** the trainer's `--nblocks`; the trainer
now refuses to start otherwise, because a mismatch silently scores the gate on training rows.
With a 7B f16 teacher this needs `device_map="auto"`; at 1.5B the teacher fits on the card.

## 3. Evaluation — quote the protocol, not just the number

| axis | script | protocol |
|---|---|---|
| coding | `k2_code_bench.py` | 246 items (paper) / 424 (extended), **np=1**, greedy |
| capability | `k2_task_bench.py --tasks arc gsm8k probes hs` | `--n 200` (probes 98) |
| recovery/retention | `k2_retention.py` | recovery = of the F16-solved items, how many the arm solves (matched by id); Wilson 95 % CI; McNemar exact |

**np>1 changes the answers** (measured: 84.4 / 71.9 / 78.1 % on the same 32 items) — benchmark at np=1.
Perplexity: `llama-perplexity -c 512 --chunks 20` for the paper's numbers; **80 chunks** for anything
quoted as a comparison between arms (a 20-chunk window inflates every arm).

## 4. Before you train: the 2-second objective diagnostic

```bash
python qat/k2_qat_diagnose.py --cache <cache.pt> --npz <corpus.npz>
```
It prints the teacher's top-1 accuracy, the share of contested tokens, and the CE/KL leverage
asymmetry (`(1 + w*p_label)` per cohort). It costs ~2 s on the CPU and explains, in advance, whether
the composite gate can be trusted as a selector for this pack/teacher pair. See AGENTS.md §10.2.

## 5. Traps that cost real time (all measured)

1. **The default kernel path is model-size dependent.** At 1.5B the fused Triton kernel is **1.28x
   faster**; at 7B `--payload-no-fused` (f16 scratch + cuBLAS) is **1.68x faster** (2.48 vs 4.16 s/step)
   because the fused kernel launches 2,548 programs per step and is launch-bound.
2. **lr scales with the width of the scale vectors.** 1.5B (1536-wide) uses 5e-5; at 7B (3584-wide) 5e-5
   breaks (KL +40 % in 5 steps), 2e-5 drifts, 1e-5 trains, 5e-6 is the best measured.
3. **The composite gate (`ce + 10*kl`) is only a valid selector when the teacher is much more accurate
   than the pack.** The 7B F16 teacher is 59.5 % top-1 on this corpus; since `dKL/dCE = p_label`, CE
   progress on contested tokens buys the composite ~5x less. `--kl-mask auto` (default) handles this by
   measuring the teacher and applying the KL only where it agrees with the label.
4. **The gate is 38 blocks = 17 distinct texts** (block-bootstrap CI ±4.6 points). Widen it before
   quoting any delta below ~1 %.
5. **Batch vs updates**: displacement is bought in *updates* (lr x updates). Batch 4 is 2.3x faster per
   row but ~1.7x slower per update — it buys gradient quality, not distance.
6. **Runs stagnate long before they end, and the trainer says so by default.** Detection compares the
   objective and its two terms against their values `--plateau-patience` checkpoints ago (8 by default
   = 200 steps at `--eval-every 25`; 0 disables). It is two-tier:
   * **note** (CE flat, KL still falling): the objective is still improving, no action;
   * **recommendation** (objective *and* KL flat): stop, with the wall time saved. `--plateau-stop`
     makes it actually stop; the best-objective scales are still saved.
   A window comparison, not a "new best beyond eps" staircase: a term can improve continuously in
   steps smaller than the tolerance, and a staircase then never fires. Every run also ends with a
   `CONVERGENCE:` line naming the step where the objective was best — size the next run from that.
   Measured on the 7B run of 2026-11-14: CE converged at step ~750 of 1,000 while the KL kept
   improving to the end, so tier 1 fired and tier 2 correctly did not.
   `k2_plateau_watch.py` exists for logs produced by other tools or already finished.

## 6. What is not here

`k2_apply_scales.py`, `k2_gguf_rewrite.py`, the corpus source texts, the teacher caches, and the
benchmark item sets (MBPP/ARC/GSM8K/HellaSwag) live with the run record, not in this repository.
`exllamav3` (with the K2 patches) is required by both trainers — see AGENTS.md §6.
