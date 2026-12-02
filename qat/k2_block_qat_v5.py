#!/usr/bin/env python
"""K2 block-wise QAT v5 — model loss through the STUDENT's own quantized downstream.

Measured chain that leads here:
  v3 (per-block output MSE)   : +1.15% vs raw PTQ  — local proxy, wrong metric
  v4 (teacher-bridged CE+KL)  : +0.19%             — the F16 downstream washes the block error
                                                     out (CE frozen at 3.0772 for 48 steps)
The deployed model's error compounds through 24 *quantized* blocks; a bridge through F16 blocks
removes exactly that compounding. v5 puts it in the loss: every block is a ScaleOnly (frozen
LDLQ codes + GGUF scales), and block L is trained against the teacher with the logits produced
by the **student's** downstream blocks L+1..N and the quantized head — the deployed graph.

Forward sweep with sequential refresh (each block sees the updated student's inputs), optional
Gauss-Seidel repeat. Emission = the direct GGUF scale patch (no re-encode).

Memory at 1.5B: student 1.2 GB + teacher 3 GB + cached teacher logits (fp16) 1.2 GB + graph.
Usage:
  python k2_block_qat_v5.py --hf <HF> --exl3 <pack> --gguf <deployed.gguf> --out <scales.pt> \
      --blocks 0-27 --steps 32 --sweeps 1
"""
import argparse
import copy
import math
import os
import sys
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open

sys.path.insert(0, "/home/titan/qat_tools")
from k2_gguf_rewrite import hf_to_gguf, read_gguf  # noqa: E402
from k2_block_qat_v2 import HAD, WIKI_TRAIN, K2Linear, k2_from_sf, sylvester  # noqa: E402
from k2_block_qat_v3 import ScaleOnly, replace_linears_scaleonly  # noqa: E402
try:                                                          # optional (needs k2_fused_triton)
    from k2_payload_linear import replace_linears_payload  # noqa: E402
except ImportError:                                           # noqa: BLE001
    replace_linears_payload = None


def k2_jaccard_topk(log_q, log_p_topk, ids_topk):
    """1 - sum min(p,q)/sum max(p,q) over the teacher's top-k support plus one tail bucket.

    NVIDIA's QAD objective (their ablation: Jaccard > KL > reverse-KL > JSD > logit-MSE at low bit).
    The tail bucket carries all remaining probability mass, so the approximation is exact whenever
    either distribution has no mass outside the top-k set.
      log_q      : [B, T, V] student log-probs
      log_p_topk : [B, T, k] teacher log-probs on the same token axis
      ids_topk   : [B, T, k] those token ids
    """
    q_k = log_q.gather(-1, ids_topk.long())
    p = log_p_topk.exp()
    q = q_k.exp()
    p = torch.cat([p, (1.0 - p.sum(-1)).clamp_min(0.0).unsqueeze(-1)], -1)
    q = torch.cat([q, (1.0 - q.sum(-1)).clamp_min(0.0).unsqueeze(-1)], -1)
    inter = torch.minimum(p, q).sum(-1)
    union = torch.maximum(p, q).sum(-1).clamp_min(1e-8)
    return 1.0 - inter / union


def k2_dynkl_topk(log_q, log_p_topk, ids_topk):
    """Candidate-wise Dynamic KL (OnQ, Jung et al. 2025), top-K approximation.

        D(h) = sum_v [ a_v * p_v log(p_v/q_v) + (1-a_v) * q_v log(q_v/p_v) ]
        a_v  = sg[ p_v / (p_v + q_v) ]

    The mixing weight is the teacher/student probability ratio with stop-gradient: candidates the
    student UNDERpredicts (p>q) are pulled by forward KL, OVERpredicted ones (q>p) by reverse KL.
    Tail bucket carries the remaining mass on both sides, as in k2_jaccard_topk.
    """
    q_k = log_q.gather(-1, ids_topk.long())
    p = log_p_topk.exp()
    q = q_k.exp()
    p = torch.cat([p, (1.0 - p.sum(-1)).clamp_min(0.0).unsqueeze(-1)], -1)
    q = torch.cat([q, (1.0 - q.sum(-1)).clamp_min(0.0).unsqueeze(-1)], -1)
    a = (p / (p + q).clamp_min(1e-8)).detach()
    lp = torch.log(p.clamp_min(1e-12))
    lq = torch.log(q.clamp_min(1e-12))
    fkl = p * (lp - lq)
    rkl = q * (lq - lp)
    return (a * fkl + (1.0 - a) * rkl).sum(-1)


def _sc(so):
    """The trainable scale pair for either parameterisation: (dsu,dsv) deltas or raw (su,sv).

    --payload swaps ScaleOnly for PayloadLinear, which has no dsu/dsv; that mismatch is why the
    low-memory mode could never run (it died on the first `.dsu` touch).
    """
    a, b = getattr(so, "dsu", None), getattr(so, "dsv", None)
    if isinstance(a, torch.nn.Parameter) and isinstance(b, torch.nn.Parameter):
        return a, b
    return getattr(so, "su"), getattr(so, "sv")


def make_layer_ctx(cfg, rot, rope_crs=None, layer_types=None):
    """Per-layer (position_embeddings, attention_mask) for a manually driven decoder loop.

    Qwen2/3 - every arch whose rotary is model-wide and whose attention is sdpa - keep the
    historical `(rot(x, pos), None)` for every layer, bit for bit.
    spark2_5 needs three different things (modeling_spark.py:31-57, 350-390):
      * the rotary is PER LAYER TYPE: full_attention theta 5e6 with partial_rotary_factor 0.25
        (64 of the 256 head dims), sliding_attention theta 1e4 over the whole head;
      * it is a bare [T, rope_dim] (cos, sin) pair - its apply_rotary_pos_emb unsqueezes the
        batch/head dims itself, so the Qwen [1,T,rope_dim] layout makes repeat_kv see 5-D;
      * attention is EAGER, so attention_mask=None is NOT causal: the layer would look ahead.
    All three are taken from the model's own helpers, in its own order.
    """
    ltypes = list(layer_types or [])
    if rope_crs is None or not ltypes:
        def pe_am(x, pos, i, n=None):
            return rot(x, pos), None
        return pe_am

    from transformers.masking_utils import (create_causal_mask,
                                            create_sliding_window_causal_mask)
    # create_causal_mask returns None ("the backend does it") unless the config names an attention
    # implementation, and AutoConfig.from_pretrained leaves that unset. spark2_5's attention is
    # eager, so an explicit mask is the only thing that makes it causal - without this line both
    # the teacher cache and the student would silently run without any mask.
    if getattr(cfg, "_attn_implementation", None) in (None, "sdpa", "flex_attention"):
        cfg._attn_implementation = "eager"
    cache = {}

    def build(x, pos):
        kw = dict(config=cfg, input_embeds=x, attention_mask=None, cache_position=pos[0],
                  past_key_values=None, position_ids=pos)
        masks = {"full_attention": create_causal_mask(**kw)}
        if "sliding_attention" in set(ltypes):
            masks["sliding_attention"] = create_sliding_window_causal_mask(**kw)
        rope = {}
        for lt in set(ltypes):
            rope[lt] = rope_crs(pos[0], cfg.head_dim, cfg.get_rope_theta(lt),
                                partial_rotary_factor=cfg.get_partial_rotary_factor(lt),
                                device=x.device)
        return ltypes, rope, masks

    def pe_am(x, pos, i, n=None):
        # the mask/rope tensors are shape- and dtype-only dependent, so one build per (dtype, T)
        key = (x.dtype, str(x.device), int(pos.shape[-1]))
        if key not in cache:
            cache[key] = build(x, pos)
        lts, rope, masks = cache[key]
        lt = lts[i] if i < len(lts) else "full_attention"
        return rope.get(lt, rope["full_attention"]), masks.get(lt, masks["full_attention"])

    return pe_am


def _train_params(so):
    """trainable scale tensors for either parameterization (log-delta or raw)."""
    ps = []
    for nm in ("dsu", "dsv", "su", "sv"):
        p = getattr(so, nm, None)
        if isinstance(p, torch.nn.Parameter):
            p.requires_grad_(True)
            ps.append(p)
    w = getattr(so, "w", None)
    if isinstance(w, torch.nn.Parameter) and w.requires_grad:
        ps.append(w)
    return ps


def _clamp(so, max_log):
    if hasattr(so, "clamp_scales"):
        so.clamp_scales(max_log)


def _scales_out(so):
    if hasattr(so, "scales"):
        return so.scales()
    return so.su, so.sv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hf", required=True)
    ap.add_argument("--exl3", required=True)
    ap.add_argument("--gguf", default=None)
    ap.add_argument("--student-emb", default="",
                    help="safetensors with 'embed' [vocab, hidden] f16: the DEQUANTIZED "
                         "embedding table the pack will actually ship (e.g. IQ4_K). Frozen and "
                         "used for the student's input AND its tied output head; the teacher "
                         "keeps the clean f16 embedding so its targets stay the reference.")
    ap.add_argument("--out", required=True)
    ap.add_argument("--blocks", default="0-27")
    ap.add_argument("--steps", type=int, default=32)
    ap.add_argument("--sweeps", type=int, default=1)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--warmup", type=int, default=0,
                    help="block mode: linear warmup steps then cosine (0 = 10%% of --steps)")
    ap.add_argument("--kl-weight", type=float, default=10.0)
    ap.add_argument("--length", type=int, default=512)
    ap.add_argument("--nblocks", type=int, default=8)
    ap.add_argument("--gate-blocks", type=int, default=2)
    ap.add_argument("--data", default=WIKI_TRAIN)
    ap.add_argument("--data-npz", default="", help="input_ids [blocks, length] instead of raw text")
    ap.add_argument("--max-log", type=float, default=0.10)
    ap.add_argument("--eval-every", type=int, default=8)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--joint", action="store_true",
                    help="optimise ALL blocks' scales together (full model loss)")
    ap.add_argument("--w-f16", action="store_true", help="f16 masters (1.5B memory)")
    ap.add_argument("--checkpoint", action="store_true",
                    help="checkpoint EVERY block (2.4x time; use --checkpoint-every instead)")
    ap.add_argument("--checkpoint-every", type=int, default=0,
                    help="checkpoint every N-th block (1=every, 2=every 2nd, 0=off)")
    ap.add_argument("--payload-no-fused", action="store_true",
                    help="payload mode with decode+matmul instead of the fused kernel")
    ap.add_argument("--payload", action="store_true",
                    help="Path 1: keep the compressed trellis in VRAM, decode per forward")
    ap.add_argument("--checkpoint-head", action="store_true",
                    help="recompute the 152k head+loss in the backward (cheap, saves the logits)")
    ap.add_argument("--tgt-topk", type=int, default=0,
                    help="store teacher top-k log-probs (k>0) -> teacher model not resident")
    ap.add_argument("--tgt-cache", default="", help="path for the top-k teacher cache (.pt)")
    ap.add_argument("--loss", default="ce_kl", choices=["ce_kl", "jaccard", "dynkl"],
                    help="ce_kl = ours; jaccard = NVIDIA's QAD objective (their ablation: Jaccard > KL "
                         "> RKL > JSD > logit-MSE at low bit). Needs --tgt-topk; returns Jaccard in the "
                         "ce slot so the existing plumbing and kl_weight=0 work unchanged.")
    ap.add_argument("--save-final", action="store_true",
                    help="save the LAST scales instead of the best-gate snapshot. The gate is a "
                         "held-out KL diagnostic; on a pack already at a good optimum it can reject "
                         "a run whose CE (and coding) improved. Compare both before shipping.")
    ap.add_argument("--ema", type=float, default=0.0,
                    help="iterate averaging: keep an exponential moving average of the scales with "
                         "this decay and EXPORT it instead of the best-gate snapshot. Target: the "
                         "measured 'KL cost per unit CE gain falls 4x when lr drops 5x' signature "
                         "(K2_TRACKS.md:3516) is SGD noise at the optimum, which averaging removes "
                         "without touching lr, steps, data or bits. 0.999 over the last ~500 steps "
                         "is the classic setting; 0 disables.")
    ap.add_argument("--ema-start", type=float, default=0.5,
                    help="fraction of --steps before the average starts (the early iterates are "
                         "still travelling toward the optimum and would bias it)")
    ap.add_argument("--shuffle", action="store_true",
                    help="draw training rows from a seeded permutation of the WHOLE pool instead of "
                         "walking it from the front (the reader is rs = (step-1)*batch + j, so a "
                         "1,500-step arm otherwise sees only rows 0..1499 of 53,702). Refused with "
                         "--tgt-cache, whose tensors are positional.")
    ap.add_argument("--seed", type=int, default=0, help="seed for --shuffle")
    ap.add_argument("--kl-mask", choices=["auto", "on", "off"], default="auto",
                    help="where to apply the KL term. auto (default) measures the teacher on the\n                    gate and masks the KL to tokens where its top-1 equals the label whenever the\n                    teacher is under 95 pct accurate - on the other tokens CE and KL point opposite\n                    ways (dKL/dCE = p_label), so the composite gate tips whatever the lr. A perfect\n                    teacher makes the mask a no-op. The measurement is logged either way.")
    ap.add_argument("--kl-agree-only", action="store_true", help="alias for --kl-mask on")
    ap.add_argument("--plateau-patience", type=int, default=8,
                    help="CHECKPOINTS (x --eval-every) without an improvement before the run notes "
                         "stagnation. ON BY DEFAULT (8 checkpoints = 200 steps at eval-every 25) so no "
                         "run has to be watched by hand; 0 disables it.")
    ap.add_argument("--plateau-on", choices=["ce", "gate"], default="ce",
                    help="which term the EARLY note watches: ce (default) or the full objective. The "
                         "stop recommendation always requires both terms flat.")
    ap.add_argument("--plateau-eps", type=float, default=5e-4,
                    help="relative gate improvement that still counts as progress")
    ap.add_argument("--plateau-stop", action="store_true",
                    help="with --plateau-patience: stop the run instead of only warning. The "
                         "best-gate scales are still restored and saved.")
    ap.add_argument("--profile", action="store_true",
                    help="profile the LAST step with torch.profiler and print the top CUDA "
                         "kernels by time. Use --steps 3 so load and warm-up stay out of it.")
    ap.add_argument("--gate-batch", type=int, default=4,
                    help="gate rows per forward at an evaluation. The gate is a diagnostic run every "
                         "--eval-every steps; one row at a time costs len(gate_blocks) full forwards "
                         "(38 at 7B = ~34 s), which dominated the measured step time. Batching only "
                         "changes the reduction order, not what is measured.")
    ap.add_argument("--batch", type=int, default=1,
                    help="rows per training step (the block forward is row-wise today; batching is "
                         "the main throughput lever for large token budgets)")
    ap.add_argument("--hard-frac", type=float, default=1.0,
                    help="train only on the top fraction of tokens by CE+kl_weight*KL (G1: 21%% of "
                         "tokens carry 80%% of the divergence); 1.0 = all tokens")
    ap.add_argument("--train-w", action="store_true",
                    help="train the continuous masters with STE and re-solve the trellis every "
                         "--refresh-every steps (block-wise only)")
    ap.add_argument("--refresh-every", type=int, default=50)
    ap.add_argument("--tgt-online", action="store_true",
                    help="teacher logits per step instead of the (memory-hungry) cache")
    args = ap.parse_args()
    try:
        from k2_gpulock import acquire as _gpu_acquire
        _gpu_lock = _gpu_acquire("k2_block_qat_v5")   # held until the process exits
    except Exception as _e:
        _gpu_lock = None
        print(f"  [gpu] lock unavailable: {_e}", flush=True)

    dev = "cuda"
    # TF32 for the f32 matmuls: our measured 0.78 s/step (L4) = 5.9 TFLOPS is the f32 path. TF32 on
    # Ampere+ typically gives 3-8x on these shapes; bf16 STE + a batched step are the next tiers.
    try:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
        print("TF32 enabled for f32 matmuls", flush=True)
    except Exception as _e:
        print(f"TF32 not enabled: {_e}", flush=True)
    torch.manual_seed(0)
    lo, hi = [int(x) for x in args.blocks.split("-")]

    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
    from transformers.models.qwen2.modeling_qwen2 import Qwen2RotaryEmbedding
    from hf_compat import patch_tied_weights_keys  # list-style _tied_weights_keys (Spark2_5)
    patch_tied_weights_keys()
    cfg = AutoConfig.from_pretrained(args.hf, trust_remote_code=True)
    tok = AutoTokenizer.from_pretrained(args.hf, trust_remote_code=True)

    # With a top-k teacher cache the transformer blocks are never used (get_tgt returns None and
    # loss_of reads the cache), so loading them is pure VRAM: at 7B they are 12 of the 14 GB and
    # the 3060 cannot hold them (K2_QATV2_PLAN.md sec.3: "the teacher never has to be resident").
    # So: build the cache from the full teacher if it is missing, otherwise load on CPU and move
    # only embedding/norm/head (~2.2 GB at 7B, untied) to the device.
    _cache_path = args.tgt_cache or (args.out.rsplit(".", 1)[0] + f"_top{args.tgt_topk}.pt")
    _blocks_needed = not (args.tgt_topk > 0 and os.path.exists(_cache_path))
    print("loading teacher (f16)...", flush=True, end="")
    print(f" [{'full: blocks needed for the cache' if _blocks_needed else 'embed/norm/head only: cache present'}]",
          flush=True)
    import gc as _gc
    if _blocks_needed:
        teacher = AutoModelForCausalLM.from_pretrained(args.hf, torch_dtype=torch.float16,
                                                  trust_remote_code=True).to(dev).eval()
        for p in teacher.parameters():
            p.requires_grad_(False)
        tlayers, tnorm, thead = teacher.model.layers, teacher.model.norm, teacher.lm_head
    else:
        teacher = AutoModelForCausalLM.from_pretrained(args.hf, torch_dtype=torch.float16,
                                                  trust_remote_code=True,
                                                  low_cpu_mem_usage=True).eval()
        for p in teacher.parameters():
            p.requires_grad_(False)
        tnorm = teacher.model.norm.to(dev)
        thead = (teacher.lm_head if teacher.lm_head is not None else None)
        thead = thead.to(dev) if thead is not None else None
        # Keep the blocks on HOST RAM: the student is built FROM them (--payload consumes a
        # block in place, the ScaleOnly path deepcopies it).  They used to be freed here, which
        # made every cache run die at `b = tlayers[li].float()` with tlayers = None.  For the 7B
        # that is 14 GB of host RAM during the build, freed block by block as it goes.
        tlayers = teacher.model.layers
        _gc.collect()
        print(f"  teacher blocks kept on {next(tlayers[0].parameters()).device} for the student build; "
              f"embed/norm/head on {dev}", flush=True)
    # Spark2_5 names its input embedding `model.embedding`, Qwen2/3 `model.embed_tokens`; ask the
    # model instead of guessing (the hard-coded attribute crashed every spark2_5 run at load).
    temb = teacher.get_input_embeddings()
    # With a top-k cache the teacher is loaded low_cpu_mem_usage, so only norm/head were moved:
    # the embedding stayed on CPU and every cached run then died in `embed(ids)` with
    # "index is on cuda:0 ... other tensors on cpu".  It is used every step, so pin it to the device.
    if temb is not None and next(temb.parameters(), torch.empty(0)).device != dev:
        temb = temb.to(dev)
        print(f"  teacher embedding moved to {dev}", flush=True)
    # --- the embedding the PACK ships -----------------------------------------------------
    # Train with the table you deploy: the student's input AND its tied output head then see
    # exactly the values the runtime produces. The teacher keeps the clean f16 table, so the
    # KL targets are still the undamaged model (that is the whole point of the refit).
    semb = None
    if args.student_emb:
        from safetensors.torch import load_file as _load_sf
        _w = _load_sf(args.student_emb)["embed"].to(torch.float16)
        _v, _h = _w.shape
        assert _v == temb.weight.shape[0] and _h == temb.weight.shape[1], \
            f"student embed shape {tuple(_w.shape)} != teacher {tuple(temb.weight.shape)}"
        semb = torch.nn.Embedding(_v, _h, device=dev, dtype=torch.float16)
        semb.weight = torch.nn.Parameter(_w.to(dev), requires_grad=False)
        print(f"student embedding: {args.student_emb} [{_v}, {_h}] frozen, tied to the head",
              flush=True)
    try:
        rot = Qwen2RotaryEmbedding(cfg).to(dev)
    except TypeError:
        rot = Qwen2RotaryEmbedding(config=cfg).to(dev)
    n_layer = len(tlayers) if tlayers is not None else cfg.num_hidden_layers

    g = read_gguf(args.gguf) if args.gguf else None
    inf = {i["name"]: i for i in g["infos"]} if g is not None else {}

    def gvec(name, n):
        i = inf[name]
        v = torch.frombuffer(bytearray(g["data"][i["offset"]:i["offset"] + 2 * n]), dtype=torch.float16)
        assert v.numel() == n, (name, v.numel(), n)
        return v.float().to(dev)

    hmat = sylvester(HAD).to(dev)
    if os.environ.get("K2_MEMDBG"):
        import torch as _t
        def _m(tag):
            _t.cuda.synchronize()
            print(f"[mem] {tag:24s} alloc {_t.cuda.memory_allocated()/2**30:6.2f} GiB  "
                  f"peak {_t.cuda.max_memory_allocated()/2**30:6.2f} GiB  "
                  f"reserved {_t.cuda.memory_reserved()/2**30:6.2f} GiB", flush=True)
        _m("after teacher load")
    # (student blocks are built after the teacher cache is generated)
    sblocks = []
    sf = safe_open(args.exl3 + "/model.safetensors", framework="pt")


    # quantized head (the deployed one), frozen
    head_k2 = None
    if "output.weight.su" in inf and "lm_head.trellis" in sf.keys():
        base = k2_from_sf(sf, "lm_head", hmat, dev)
        base.su = torch.nn.Parameter(gvec("output.weight.su", base.in_f), requires_grad=False)
        base.sv = torch.nn.Parameter(gvec("output.weight.sv", base.out_f), requires_grad=False)
        head_k2 = ScaleOnly(base, hmat, w_f16=args.w_f16).to(dev)
        for p in head_k2.parameters():
            p.requires_grad_(False)
        print("quantized head in the graph", flush=True)

    def out_head(x):
        """Student output projection: the pack's own head if it has one, else the tied
        (possibly quantized-then-dequantized) embedding, else the teacher's f16 head."""
        if head_k2 is not None:
            return head_k2(x.float()).float()
        if semb is not None:
            return (x.float() @ semb.weight.float().t()).float()
        return thead(x.to(next(thead.parameters()).dtype)).float()

    if os.environ.get("K2_MEMDBG"):
        _m("after sblocks built")
    need = (args.nblocks + args.gate_blocks) * args.length
    if args.data_npz:
        import numpy as _np
        ids = torch.from_numpy(_np.load(args.data_npz)["input_ids"][: args.nblocks + args.gate_blocks]).long().to(dev)
        print(f"data: {args.data_npz} {tuple(ids.shape)}", flush=True)
    else:
        text = open(args.data).read()
        ids_all = tok(text, return_tensors="pt").input_ids[0]
        ids = ids_all[:need].reshape(-1, args.length).to(dev)
    ids_tr, ids_gt = ids[: args.nblocks], ids[args.nblocks:]
    # The step loop takes rows SEQUENTIALLY (rs = (step-1)*batch + j), so a block only ever sees
    # the first steps*batch rows.  Holding the whole cache corpus therefore costs memory nobody
    # reads: 9800 rows x 512 x 3584 f32 = 72 GB for the 7B.  Cap it to what training touches.
    # --shuffle deliberately does NOT cap: the defect being fixed IS the corner.
    _perm = None
    if args.shuffle:
        _g = torch.Generator().manual_seed(int(args.seed))
        _perm = torch.randperm(ids_tr.shape[0], generator=_g).to(ids_tr.device)
        print(f"  --shuffle: seeded permutation of all {ids_tr.shape[0]} rows (seed {args.seed})", flush=True)
    _n_use = min(ids_tr.shape[0], max(1, args.steps * max(1, args.batch)))
    if _n_use < ids_tr.shape[0]:
        if args.shuffle:
            # a seeded permutation is the whole point: it must see the whole pool, not a corner
            print(f"  corpus kept whole ({ids_tr.shape[0]} rows) for --shuffle", flush=True)
        else:
            print(f"  corpus capped to the {_n_use} rows training touches "
                  f"(steps {args.steps} x batch {args.batch}); {ids_tr.shape[0]-_n_use} rows unused", flush=True)
            ids_tr = ids_tr[:_n_use]
    if ids_gt.shape[0] == 0:
        raise SystemExit(
            f"--nblocks {args.nblocks} + --gate-blocks {args.gate_blocks} = "
            f"{args.nblocks + args.gate_blocks} blocks, but the corpus only has {ids.shape[0]}: "
            f"the gate set would be EMPTY (this used to surface as a ZeroDivisionError deep in the "
            f"joint loop). Leave headroom, e.g. --nblocks 9800 --gate-blocks 38 for 9838.")
    pos_tr = torch.arange(args.length, device=dev).unsqueeze(0).expand(ids_tr.shape[0], -1)
    pos_gt = torch.arange(args.length, device=dev).unsqueeze(0).expand(ids_gt.shape[0], -1)
    pos1 = torch.arange(args.length, device=dev).unsqueeze(0)

    # positional embeddings + attention mask per decoder layer, in the MODEL's own convention
    # (identity for Qwen2/3; per layer type + an explicit causal/SWA mask for spark2_5).
    _tmod = sys.modules.get(type(teacher.model).__module__)
    pe_am = make_layer_ctx(cfg, rot, rope_crs=getattr(_tmod, "compute_rope_cos_sin", None),
                           layer_types=getattr(cfg, "layer_types", None))
    if getattr(cfg, "layer_types", None) and getattr(_tmod, "compute_rope_cos_sin", None):
        print(f"  per-layer attention context: rope per layer type "
              f"{sorted(set(cfg.layer_types))}, explicit causal + sliding-window masks",
              flush=True)

    @torch.no_grad()
    def embed(x):
        return (semb if semb is not None else temb)(x).float()

    @torch.no_grad()
    def teacher_logits(xids):
        x = temb(xids).half()
        p = torch.arange(xids.shape[1], device=dev).unsqueeze(0).expand(xids.shape[0], -1)
        for li, l in enumerate(tlayers):
            pe, am = pe_am(x, p, li)
            o = l(x, attention_mask=am, position_embeddings=pe, use_cache=False)
            x = o[0] if isinstance(o, tuple) else o
        return thead(tnorm(x)).float().half()      # fp16 cache: 8*512*152k*2 ~ 1.2 GB

    if args.tgt_online or args.tgt_topk > 0:
        tgt_tr = tgt_gt = None
        print("teacher targets ONLINE (full logits, no top-k cache)", flush=True)
    else:
        tgt_tr = [teacher_logits(ids_tr[r:r + 1]) for r in range(ids_tr.shape[0])]
        tgt_gt = [teacher_logits(ids_gt[r:r + 1]) for r in range(ids_gt.shape[0])]
        print("teacher targets cached (full-logits path)", flush=True)
        if getattr(args, "kl_mask", "auto") == "auto":
            args._kl_mask_on = False
            print("KL MASK OFF: no top-k teacher cache, so the teacher's accuracy cannot be measured; "
                  "the KL is applied to all tokens", flush=True)

    topk_cache = None
    if args.tgt_topk > 0:
        import os as _os
        cpath = args.tgt_cache or (args.out.rsplit(".", 1)[0] + f"_top{args.tgt_topk}.pt")
        n_tr, n_gt = ids_tr.shape[0], ids_gt.shape[0]
        if _os.path.exists(cpath):
            topk_cache = torch.load(cpath, map_location="cpu")
            print(f"top-k teacher cache loaded: {cpath}", flush=True)
            # HARD GUARD: the trainer reads gate targets at topk_cache["n_tr"] + r, so a cache
            # built for a different --nblocks silently evaluates the gate on TRAINING rows.
            if int(topk_cache["n_tr"]) != int(args.nblocks):
                raise SystemExit(
                    f"cache/npz mismatch: cache n_tr={topk_cache['n_tr']} but --nblocks={args.nblocks}. "
                    f"The gate would be scored on the wrong rows. Build a matching view with "
                    f"k2_make_cache_view.py --nblocks {args.nblocks}.")
            # Decide the KL mask from the TEACHER'S OWN measured accuracy - nobody should have to
            # know whether this pack needs it. Since dKL/dCE = p_label, on the tokens where the
            # teacher's top-1 is not the label the two terms of the loss point opposite ways.
            if args.kl_agree_only:
                args.kl_mask = "on"
            _ok = _n = 0
            for _j in range(ids_gt.shape[0]):
                _ik = topk_cache["ids"][topk_cache["n_tr"] + _j][:-1, 0].long().cpu()
                _lb = ids_gt[_j][1:].long().cpu()          # the cache is on the host, ids_gt on dev
                _ok += int((_ik == _lb).sum()); _n += _lb.numel()
            _tacc = _ok / max(1, _n)
            args._kl_mask_on = (args.kl_mask == "on") or (args.kl_mask == "auto" and _tacc < 0.95)
            print(f"teacher top-1 accuracy on the gate: {_tacc*100:.2f}%", flush=True)
            if args._kl_mask_on:
                print(f"KL MASK ON ({args.kl_mask}): KL applied to the {_tacc*100:.2f}% of tokens "
                      f"where the teacher agrees with the label", flush=True)
            else:
                print(f"KL MASK OFF ({args.kl_mask}): teacher is {_tacc*100:.2f}% accurate; expect "
                      f"the composite gate to tip as contested tokens dominate", flush=True)
        else:
            print(f"generating top-{args.tgt_topk} teacher cache -> {cpath}", flush=True)
            lp, idx = [], []
            with torch.no_grad():
                for x in list(ids_tr) + list(ids_gt):
                    lg = teacher_logits(x.unsqueeze(0))[0].float()      # [T, V]
                    l = torch.log_softmax(lg, -1)
                    v, i = l.topk(args.tgt_topk, -1)
                    lp.append(v.half().cpu()); idx.append(i.to(torch.int32).cpu())
            topk_cache = {"lp": lp, "ids": idx, "n_tr": n_tr, "N": args.tgt_topk}
            torch.save(topk_cache, cpath)
            print(f"cache saved ({len(lp)} chunks)", flush=True)
        # drop the teacher BLOCKS (the bulk); keep temb/tnorm/thead: the student's embed
        # and the head fallback still use them
        import gc
        del teacher
        tgt_tr = tgt_gt = None
        if semb is not None and topk_cache is not None:
            # student input comes from its own (dequantized) table and the KL targets come from
            # the top-k cache, so the teacher's 466 MB f16 embedding is dead weight from here on
            temb = None
            print("teacher embedding freed (student has its own; targets cached)", flush=True)
        if head_k2 is not None:
            try:
                del thead
            except NameError:
                pass
        gc.collect()
        torch.cuda.empty_cache()
        print(f"teacher blocks freed (head {'quantized' if head_k2 is not None else 'f16'})",
              flush=True)
        if os.environ.get("K2_MEMDBG"):
            _m("after teacher free")

    print("building student blocks (frozen codes + GGUF scales)...", flush=True)
    sblocks = []
    sf = safe_open(args.exl3 + "/model.safetensors", framework="pt")
    for li in range(n_layer):
        if args.payload:
            if replace_linears_payload is None:
                raise SystemExit('--payload needs k2_payload_linear + k2_fused_triton (not shipped)')
            # Path 1: consume the teacher's layer IN PLACE (no f32 deepcopy); the linear
            # weights are replaced by the trellis and freed immediately
            from exllamav3.ext import exllamav3_ext as _ext
            b = tlayers[li].float()
            sos = replace_linears_payload(
                b, sf, f"model.layers.{li}", hmat, dev, _ext,
                su_of=(lambda k, n: gvec(hf_to_gguf(k + ".weight") + ".su", n)) if args.gguf else None,
                sv_of=(lambda k, n: gvec(hf_to_gguf(k + ".weight") + ".sv", n)) if args.gguf else None,
                fused=(not args.payload_no_fused))
            tlayers[li] = None
        else:
            # Keep ALL blocks in f16 at startup so a full 28-block sweep (--blocks 0-27) fits in
            # one process on 12 GB (~2.6 GB total instead of 5.3 GB f32).  In block-wise mode, the
            # single active block `li` is upcast to f32 on entry and downcast back to f16 on exit.
            _init_f32 = (not args.w_f16) and args.joint
            b = copy.deepcopy(tlayers[li])
            b = b.float() if _init_f32 else b.half()
            sos = replace_linears_scaleonly(b, sf, f"model.layers.{li}", hmat, dev,
                                           w_f16=(not _init_f32))
            for k, so in sos.items():
                if args.gguf:      # else keep the pack's own suh/svh (identical for the PTQ pack)
                    so.su0 = gvec(hf_to_gguf(k + ".weight") + ".su", so.in_f)
                    so.sv0 = gvec(hf_to_gguf(k + ".weight") + ".sv", so.out_f)
                with torch.no_grad():
                    so.dsu.zero_()
                    so.dsv.zero_()
            # With a top-k cache the teacher blocks (the build source) are on the HOST, so the
            # module shell - norms, rotary, attention - is on CPU while its payload linears hold
            # their trellis on `dev`.  Move the shell across: in payload mode this only moves the
            # norms (the trellis is already resident), in ScaleOnly mode it is the block itself.
        if os.environ.get("K2_MEMDBG"):
            _m(f"built block {li}")
        # With a top-k cache the teacher blocks (the build source) are on the HOST, so the module
        # shell - norms, rotary, attention - arrives on CPU.  Move it to `dev` HERE, after either
        # branch: in payload mode this moves only the norms (the trellis is already resident), in
        # ScaleOnly mode it is the block itself.  `.to()` is a no-op for tensors already there.
        b = b.to(dev)
        for p in b.parameters():
            p.requires_grad_(False)
        sblocks.append((b, sos))
    if not args.tgt_online:
        # the student blocks are built FROM the teacher's layers (in place for --payload), so the
        # teacher can only be freed AFTER the loop (an ONLINE teacher still needs it every step).
        import gc as _gc
        try:
            del tlayers
        except NameError:
            pass
        _gc.collect()
        _gc.collect()
        torch.cuda.empty_cache()
        if os.environ.get("K2_MEMDBG"):
            _m("after tlayers free")
    if os.environ.get("K2_MEMDBG"):
        _m("after sblocks built")

    def get_tgt(r, gate=False):
        if topk_cache is not None:
            return None                      # loss_of uses the cache, not full logits
        if tgt_tr is not None:
            return (tgt_gt if gate else tgt_tr)[r]
        return teacher_logits((ids_gt if gate else ids_tr)[r:r + 1])

    # PACK IDENTITY - print it, because training the wrong pack is silent otherwise.
    # 2026-11-14: 1,500 steps (63 min) went into `exl3_gen_local` (the superseded 3.354 transfer)
    # while the arm under test was `exl3_317` (real 7B SC, 3.180). The two log identical gates at
    # step 0, so nothing looked wrong until the assembled GGUF came out 136 MB too large.
    try:
        import json as _json, struct as _struct, os as _os
        _sf = _os.path.join(args.exl3, "model.safetensors")
        with open(_sf, "rb") as _f:
            _hdr = _json.loads(_f.read(_struct.unpack("<Q", _f.read(8))[0]))
        _K = {}
        for _k, _v in _hdr.items():
            if _k == "__metadata__" or len(_v.get("shape", [])) != 3:
                continue
            _kk = int(_v["shape"][-1]) // 16          # trellis is [in/16, out/16, 16K]
            _K[_kk] = _K.get(_kk, 0) + 1
        print(f"PACK {args.exl3}  tensors {sum(_K.values())}  K histogram "
              f"{dict(sorted(_K.items()))}  ({_os.path.getsize(_sf)/1e9:.2f} GB)", flush=True)
    except Exception as _e:
        print(f"PACK {args.exl3}  (identity unavailable: {_e})", flush=True)

    scales = {}
    if args.resume and os.path.exists(args.out):
        scales = torch.load(args.out, map_location="cpu")
        print(f"resume: {len(scales)} tensors", flush=True)

    def _jaccard_topk(ls2, r, n_pos):
        lq = torch.log_softmax(ls2, -1)
        ids_k = topk_cache["ids"][r].to(ls2.device)[:n_pos].unsqueeze(0)
        lp_k = topk_cache["lp"][r].float().to(ls2.device)[:n_pos].unsqueeze(0)
        return k2_jaccard_topk(lq, lp_k, ids_k)

    def _dynkl(ls2, r, n_pos):
        lq = torch.log_softmax(ls2, -1)
        ids_k = topk_cache["ids"][r].to(ls2.device)[:n_pos].unsqueeze(0)
        lp_k = topk_cache["lp"][r].float().to(ls2.device)[:n_pos].unsqueeze(0)
        return k2_dynkl_topk(lq, lp_k, ids_k)

    def loss_of(ls, lt, lbl, r=None):
        ls2 = ls[:, :-1].float()
        if args.loss == "dynkl" and topk_cache is not None:
            # no CE term: OnQ minimises the divergence alone (kl_weight is ignored)
            return _dynkl(ls2, r, ls2.shape[1]).mean(), torch.zeros((), device=ls2.device)
        if args.loss == "jaccard" and topk_cache is not None:
            return _jaccard_topk(ls2, r, ls2.shape[1]).mean(), torch.zeros((), device=ls2.device)
        ce = F.cross_entropy(ls2.reshape(-1, ls2.shape[-1]), lbl[:, 1:].reshape(-1))
        if topk_cache is not None:
            lq = torch.log_softmax(ls2, -1)                       # [B,T-1,V]
            n_pos = ls2.shape[1]                                  # T-1 (logits predict the next)
            ids_k = topk_cache["ids"][r].to(ls2.device)[:n_pos].unsqueeze(0)   # [1,T-1,N]
            lp_k = topk_cache["lp"][r].float().to(ls2.device)[:n_pos].unsqueeze(0)
            q_k = lq.gather(-1, ids_k.long())                     # [1,T-1,N]
            q_tail = (1.0 - q_k.exp().sum(-1)).clamp_min(1e-8).log()
            p_tail = (1.0 - lp_k.exp().sum(-1)).clamp_min(1e-8).log()
            kl_tok = ((lp_k.exp() * (lp_k - q_k)).sum(-1)
                      + (p_tail.exp() * (p_tail - q_tail)))
            if getattr(args, "_kl_mask_on", False):
                # keep the teacher only where it is RIGHT (top1 == label); elsewhere train CE alone
                agree = (ids_k[..., 0].long() == lbl[:, 1:]).float()
                kl = (kl_tok * agree).sum() / agree.sum().clamp_min(1.0)
            else:
                kl = kl_tok.mean()
            return ce, kl
        lt2 = lt[:, :-1].float()
        kl = F.kl_div(F.log_softmax(ls2, -1), F.log_softmax(lt2, -1), log_target=True,
                      reduction="sum") / (ls2.shape[0] * ls2.shape[1])
        return ce, kl

    def per_token_losses(ls, lt, lbl, r=None):
        """same CE + top-k KL as loss_of, but per token (for hard-token selection, G1)"""
        ls2 = ls[:, :-1].float()
        if args.loss == "dynkl" and topk_cache is not None:
            d = _dynkl(ls2, r, ls2.shape[1])
            return d, torch.zeros_like(d)
        if args.loss == "jaccard" and topk_cache is not None:
            j = _jaccard_topk(ls2, r, ls2.shape[1])
            return j, torch.zeros_like(j)
        ce_t = F.cross_entropy(ls2.reshape(-1, ls2.shape[-1]), lbl[:, 1:].reshape(-1),
                               reduction="none").view(ls2.shape[0], ls2.shape[1])
        if topk_cache is not None:
            lq = torch.log_softmax(ls2, -1)
            n_pos = ls2.shape[1]
            ids_k = topk_cache["ids"][r].to(ls2.device)[:n_pos].unsqueeze(0)
            lp_k = topk_cache["lp"][r].float().to(ls2.device)[:n_pos].unsqueeze(0)
            q_k = lq.gather(-1, ids_k.long())
            q_tail = (1.0 - q_k.exp().sum(-1)).clamp_min(1e-8).log()
            p_tail = (1.0 - lp_k.exp().sum(-1)).clamp_min(1e-8).log()
            kl_t = ((lp_k.exp() * (lp_k - q_k)).sum(-1)
                    + (p_tail.exp() * (p_tail - q_tail)))
            return ce_t, kl_t
        lt2 = lt[:, :-1].float()
        kl_t = F.kl_div(F.log_softmax(ls2, -1), F.log_softmax(lt2, -1), log_target=True,
                        reduction="none").sum(-1)
        return ce_t, kl_t

    def tail_logits(li, xs):
        x = xs.half()
        for j in range(li + 1, n_layer):
            pe, am = pe_am(x, pos1, j)
            o = sblocks[j][0](x, attention_mask=am,
                              position_embeddings=pe, use_cache=False)
            x = o[0] if isinstance(o, tuple) else o
        x = tnorm(x)
        # the rotary path promotes attention to f32, so the last hidden state can arrive as f32
        # while the head is f16 (invisible in the old f32 block path, fatal in payload mode)
        return out_head(x)

    if args.payload:
        # one-shot dtype audit: any PLAIN nn.Linear left in the graph is a candidate for the
        # f32-vs-f16 mismatch that kills the payload path
        for _li, (_b, _s) in enumerate(sblocks):
            _pl = [(n, str(m.weight.dtype)) for n, m in _b.named_modules()
                   if isinstance(m, torch.nn.Linear)]
            if _pl:
                print(f"  [dtype] block {_li}: {len(_pl)} plain Linear(s) {_pl[:3]}", flush=True)
        # `thead` is deleted with the teacher when the head is quantized (head_k2), so it may not
        # exist here - the old line crashed every --payload --tgt-topk run with a quantized head.
        _hd = ("head_k2" if head_k2 is not None else
               (str(next(thead.parameters()).dtype) if "thead" in locals() else "?"))
        print(f"  [dtype] head={_hd} tnorm={next(tnorm.parameters()).dtype}", flush=True)
    if args.payload and not (args.checkpoint or args.checkpoint_every or args.joint):
        args.checkpoint_every = 1
        print("payload mode: per-block checkpointing forced (transient decode)", flush=True)
    if args.payload and args.joint:
        args.checkpoint = True
    t0 = time.time()
    if args.joint and args.train_w:
        raise SystemExit("--train-w is block-wise only (f32 latents + Adam for the whole model "
                         "would need ~18 GB)")
    if args.joint:
        # ---- joint mode: every block's scales in one optimizer, full deployed graph ----
        n_par = 0
        for b, sos in sblocks:
            for so in sos.values():
                n_par += len(_train_params(so))
        params = [p for ps in (_train_params(so) for _, sos in sblocks for so in sos.values())
                  for p in ps]
        opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps)

        from torch.utils.checkpoint import checkpoint as _ckpt

        def full_logits(hs):
            x = hs
            for bi, (b, _) in enumerate(sblocks):
                ck = args.checkpoint or (args.checkpoint_every > 0 and bi % args.checkpoint_every == 0)
                if ck:
                    # bind b by default arg: the recompute runs after the loop advanced
                    def _seg(inp, bb=b, bi=bi):
                        pe, am = pe_am(inp, pos1, bi)
                        return bb(inp, attention_mask=am, position_embeddings=pe, use_cache=False)
                    x = _ckpt(_seg, x, use_reentrant=False)
                else:
                    pe, am = pe_am(x, pos1, bi)
                    o = b(x, attention_mask=am, position_embeddings=pe, use_cache=False)
                    x = o[0] if isinstance(o, tuple) else o
            x = tnorm(x)
            return out_head(x)

        with torch.no_grad():
            gce0 = gkl0 = 0.0
            for r in range(ids_gt.shape[0]):
                a, k_ = loss_of(full_logits(embed(ids_gt[r:r + 1])), get_tgt(r, True),
                                ids_gt[r:r + 1], topk_cache["n_tr"] + r if topk_cache is not None else None)
                gce0 += a.item(); gkl0 += k_.item()
            gce0 /= ids_gt.shape[0]; gkl0 /= ids_gt.shape[0]
        def _snap():
            return {id(so): [p.detach().clone() for p in _train_params(so)]
                    for _, sos in sblocks for so in sos.values()}
        # AUDIT FIX (2026-10-28): joint mode used to start with NO snapshot, so a run whose gate
        # never improved saved the LAST-STEP scales while recording gate == gate0 (block mode was
        # always correct). Seeding with the initial scales makes a failed gate restore the PTQ
        # scales, which is what the drivers' warning text has always claimed.
        best = (gce0 + args.kl_weight * gkl0, _snap())
        print(f"JOINT {n_par} tensors: PTQ gate ce {gce0:.4f} kl {gkl0:.6f} "
              f"loss {best[0]:.4f}", flush=True)
        _last_improve, _warned, _best_step = 0, False, 0
        _ema = None
        _ema_from = max(1, int(args.ema_start * args.steps)) if args.ema > 0 else 0
        _hist = []                    # [(step, ce, kl, objective)] for the plateau windows
        _warned_ce = False
        _t_prev, _s_prev = None, 0
        _pat_steps = int(args.plateau_patience) * max(1, args.eval_every) if args.plateau_patience else 0
        for step in range(1, args.steps + 1):
            _pf = None
            if args.profile and step == args.steps:
                try:
                    _pf = torch.profiler.profile(
                        activities=[torch.profiler.ProfilerActivity.CPU,
                                    torch.profiler.ProfilerActivity.CUDA])
                    _pf.__enter__()
                except Exception as _e:                     # never lose a run to the profiler
                    print(f"  --profile unavailable ({_e}); continuing unprofiled", flush=True)
                    _pf = None
            r = int(_perm[(step - 1) % _perm.numel()]) if _perm is not None else (step - 1) % ids_tr.shape[0]
            h_in = embed(ids_tr[r:r + 1])
            if args.hard_frac < 1.0:
                # hard-token focus in JOINT mode (G1: the top 21% of tokens carry 80% of the
                # divergence). Without this branch --joint silently ignored --hard-frac.
                if args.checkpoint_head:
                    def _seg2(x, r_=r, ids_=ids_tr[r:r + 1]):
                        return per_token_losses(full_logits(x), get_tgt(r_), ids_, r_)
                    _ce_t, _kl_t = _ckpt(_seg2, h_in, use_reentrant=False)
                else:
                    _ce_t, _kl_t = per_token_losses(full_logits(h_in), get_tgt(r),
                                                    ids_tr[r:r + 1], r)
                _score = _ce_t + args.kl_weight * _kl_t
                _k = max(1, int(_score.numel() * args.hard_frac))
                _thr = torch.topk(_score.reshape(-1), _k, largest=True).values[-1]
                _sel = _score >= _thr
                loss = _score[_sel].mean()
                ce, kl = _ce_t.mean(), _kl_t.mean()
                del _ce_t, _kl_t, _score, _sel
            else:
                if args.checkpoint_head:
                    def _seg(x, r_=r, ids_=ids_tr[r:r + 1]):
                        return loss_of(full_logits(x), get_tgt(r_), ids_, r_)
                    ce, kl = _ckpt(_seg, h_in, use_reentrant=False)
                else:
                    ce, kl = loss_of(full_logits(h_in), get_tgt(r), ids_tr[r:r + 1], r)
                loss = ce + args.kl_weight * kl
            if os.environ.get("K2_MEMDBG") and step == 1:
                _m("after forward (step1)")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step(); sched.step()
            if args.ema > 0 and step >= _ema_from:
                with torch.no_grad():
                    if _ema is None:
                        _ema = {id(so): [q.detach().clone() for q in _train_params(so)]
                                for _, sos in sblocks for so in sos.values()}
                    else:
                        _b = float(args.ema)
                        for _, sos in sblocks:
                            for so in sos.values():
                                for q, e in zip(_train_params(so), _ema[id(so)]):
                                    e.mul_(_b).add_(q.detach(), alpha=1.0 - _b)
            for _, sos in sblocks:
                for so in sos.values():
                    _clamp(so, args.max_log)
            if step % args.eval_every == 0 or step == args.steps:
                with torch.no_grad():
                    gce = gkl = 0.0
                    _gb = max(1, args.gate_batch)
                    for _s0 in range(0, ids_gt.shape[0], _gb):
                        _ids = ids_gt[_s0:_s0 + _gb]
                        _lg = full_logits(embed(_ids))          # one forward for up to _gb rows
                        for _j in range(_ids.shape[0]):
                            a, k_ = loss_of(_lg[_j:_j + 1], get_tgt(_s0 + _j, True), _ids[_j:_j + 1],
                                            (topk_cache["n_tr"] + _s0 + _j)
                                            if topk_cache is not None else None)
                            gce += a.item(); gkl += k_.item()
                        del _lg
                    gce /= ids_gt.shape[0]; gkl /= ids_gt.shape[0]
                gl = gce + args.kl_weight * gkl
                if gl < best[0]:
                    best = (gl, _snap()); _last_improve = step; _best_step = step
                _now = time.time()
                _rate = ((_now - _t_prev) / (step - _s_prev)
                         if _t_prev is not None and step > _s_prev
                         else (_now - t0) / max(1, step))
                _t_prev, _s_prev = _now, step
                # Plateau detection by WINDOW, not by staircase: compare the objective and its
                # terms now against their values --plateau-patience checkpoints ago. A staircase
                # ("no new best beyond eps") systematically fails to fire, because a term can
                # improve continuously in steps smaller than the tolerance.
                _hist.append((step, gce, gkl, gl))
                _win = [h for h in _hist if h[0] <= step - _pat_steps]
                if _pat_steps and _win:
                    _ref = _win[-1]
                    d_ce = 100.0 * (_ref[1] - gce) / max(abs(_ref[1]), 1e-9)
                    d_kl = 100.0 * (_ref[2] - gkl) / max(abs(_ref[2]), 1e-9)
                    d_ob = 100.0 * (_ref[3] - gl) / max(abs(_ref[3]), 1e-9)
                    # TIER 1: CE flat, KL still falling -> the objective is still improving.
                    if not _warned_ce and d_ce < 100 * args.plateau_eps:
                        _warned_ce = True
                        print(f"  note: the CE term has not improved over the last {_pat_steps} steps "
                              f"({d_ce:+.3f}%, CE {gce:.4f}). "
                              + (f"The KL term is still falling ({d_kl:+.3f}%), so the objective is "
                                 f"still improving. No action needed - the stop check needs BOTH flat."
                                 if d_kl > -100 * args.plateau_eps else
                                 f"The KL term is also flat ({d_kl:+.3f}%)."), flush=True)
                    # TIER 2: neither the objective nor its terms moved -> recommend stopping.
                    if not _warned and d_ob < 100 * args.plateau_eps and d_kl < 100 * args.plateau_eps:
                        _left = args.steps - step
                        print(f"  !! objective has converged: over the last {_pat_steps} steps it "
                              f"moved {d_ob:+.3f}% (CE {d_ce:+.3f}%, KL {d_kl:+.3f}%).\n"
                              f"     Recommendation: stop here. Further training is unlikely to change "
                              f"quality and costs ~{_left * _rate / 60:.0f} min ({_left} of "
                              f"{args.steps} steps at {_rate:.2f} s/step)."
                              f"{' Stopping now (--plateau-stop).' if args.plateau_stop else ''}",
                              flush=True)
                        _warned = True
                        if args.plateau_stop:
                            break
                print(f"  joint step {step:4d} ce {ce.item():.4f} kl {kl.item():.6f} | "
                      f"gate ce {gce:.4f} kl {gkl:.6f} best {best[0]:.4f} "
                      f"({time.time()-t0:.0f}s)", flush=True)
            if _pf is not None:
                try:
                    _pf.__exit__(None, None, None)
                    print(_pf.key_averages().table(sort_by="cuda_time_total", row_limit=22),
                          flush=True)
                except Exception as _e:
                    print(f"  --profile table unavailable ({_e})", flush=True)
        _tail = args.steps - _best_step
        _sps_all = (time.time() - t0) / max(1, args.steps)
        print(f"  CONVERGENCE: best objective {best[0]:.4f} (initial {gce0 + args.kl_weight * gkl0:.4f}) "
              f"reached at step {_best_step} of {args.steps}; the remaining {_tail} steps changed "
              f"nothing measurable (~{_tail * _sps_all / 60:.0f} min at {_sps_all:.2f} s/step). "
              f"Use {_best_step} to size the next run.", flush=True)
        if args.ema > 0 and _ema is not None:
            # iterate averaging takes precedence: it is the arm being measured, and the point is
            # that the AVERAGE is exported, not a single step selected by a 17-document gate.
            with torch.no_grad():
                for _, sos in sblocks:
                    for so in sos.values():
                        for q, e in zip(_train_params(so), _ema[id(so)]):
                            q.copy_(e)
            print(f"  --ema {args.ema}: exported the running average started at step {_ema_from} "
                  f"(best-gate snapshot was {best[0]:.4f} at step {_best_step})", flush=True)
        elif best[1] is not None and not args.save_final:
            with torch.no_grad():
                for _, sos in sblocks:
                    for so in sos.values():
                        for p, q in zip(_train_params(so), best[1][id(so)]):
                            p.copy_(q)
        elif args.save_final:
            print(f"  --save-final: keeping the last-step scales (best gate was {best[0]:.4f})", flush=True)
        with torch.no_grad():
            for li, (b, sos) in enumerate(sblocks):
                for k, so in sos.items():
                    su, sv = _scales_out(so)
                    scales[k] = {"su": su.half().cpu(), "sv": sv.half().cpu(),
                                 "su0": getattr(so, "su0", su).half().cpu(),
                                 "sv0": getattr(so, "sv0", sv).half().cpu(),
                                 "gate0": gce0 + args.kl_weight * gkl0, "gate": best[0]}
        torch.save(scales, args.out)
        print(f"JOINT done: gate {gce0 + args.kl_weight * gkl0:.4f} -> {best[0]:.4f} "
              f"({time.time()-t0:.0f}s) -> {args.out}", flush=True)
        return

    for sweep in range(args.sweeps):
        h_tr, h_gt = embed(ids_tr), embed(ids_gt)
        if args.payload:
            # --payload blocks are f16 (int16 trellis + f16 tail), so f32 hidden states are pure
            # storage: every consumer casts to half anyway.  Halves the corpus term again.
            h_tr, h_gt = h_tr.half(), h_gt.half()
        if lo > 0:
            # CRITICAL FIX: when lo > 0 (e.g. single-block invocation or second half 14-27),
            # propagate h_tr and h_gt through blocks 0..lo-1 first! Without this, block `lo`
            # was fed raw token embeddings (giving PTQ gate ~100 and corrupting the weights).
            with torch.no_grad():
                for pre_li in range(0, lo):
                    pre_b = sblocks[pre_li][0]
                    pe, am = pe_am(h_tr.half(), pos_tr, pre_li)
                    h_tr = pre_b(h_tr.half(), attention_mask=am,
                                 position_embeddings=pe, use_cache=False)
                    h_tr = (h_tr[0] if isinstance(h_tr, tuple) else h_tr)
                    if not args.payload:
                        h_tr = h_tr.float()   # payload blocks are f16; f32 breaks the tail boundary
                    pe, am = pe_am(h_gt.half(), pos_gt, pre_li)
                    h_gt = pre_b(h_gt.half(), attention_mask=am,
                                 position_embeddings=pe, use_cache=False)
                    h_gt = (h_gt[0] if isinstance(h_gt, tuple) else h_gt)
                    if not args.payload:
                        h_gt = h_gt.float()
        for li in range(lo, hi + 1):
            b, sos = sblocks[li]
            # payload blocks keep f16: their trellis is int16 and the tail is f16, so an f32 upcast
            # here makes the block output f32 and the next tail layer dies on a dtype mismatch.
            if not args.payload:
                b.float()
            for so in sos.values():
                _sa, _sb = _sc(so)
                _sa.requires_grad_(True)
                _sb.requires_grad_(True)
                if args.train_w:
                    so.w_f16 = False
                    so.w = nn.Parameter(so.w.detach().float().contiguous(), requires_grad=True)
                    so.ste = True
                    so.refresh_q()
            params = [p for so in sos.values() for p in _train_params(so)]
            param_groups = [{"params": list(_sc(so)), "lr": args.lr} for so in sos.values()]
            if args.train_w:
                # Voronoi cell width scales as 2^(-K): at uniform lr=5e-4, K=3 FFN tensors moved
                # 4.9% L1 and crossed 0.00% of Voronoi boundaries (0/71 tensors changed), while K=5
                # crossed 59.5%.  Scale latent LR by 2^(5-K) so K=3 tensors cross cell boundaries.
                for so in sos.values():
                    k_mult = float(2 ** max(0, 5 - int(so.K or 3)))
                    param_groups.append({"params": [so.w], "lr": args.lr * k_mult})

            def block_logits(hs):
                pe, am = pe_am(hs, pos1, li)
                xs = b(hs, attention_mask=am, position_embeddings=pe, use_cache=False)
                # transformers >= 4.5x returns a tuple from the decoder layer; 4.4x returned a tensor
                if isinstance(xs, tuple):
                    xs = xs[0]
                return tail_logits(li, xs)

            _n_tr = int(topk_cache["n_tr"]) if topk_cache is not None else 0
            with torch.no_grad():
                gce0 = gkl0 = 0.0
                for r in range(h_gt.shape[0]):
                    a, k_ = loss_of(block_logits(h_gt[r:r + 1]),
                                    None if tgt_gt is None else tgt_gt[r], ids_gt[r:r + 1],
                                    r=_n_tr + r if topk_cache is not None else None)
                    gce0 += a.item()
                    gkl0 += k_.item()
                gce0 /= h_gt.shape[0]
                gkl0 /= h_gt.shape[0]
            def _snap():
                d = {}
                for k, so in sos.items():
                    _sa, _sb = _sc(so)
                    d[k] = (_sa.detach().clone(), _sb.detach().clone(),
                            so.w.detach().clone() if args.train_w else None)
                return d
            best = (gce0 + args.kl_weight * gkl0, _snap())
            print(f"s{sweep} block {li:2d} PTQ gate: ce {gce0:.4f} kl {gkl0:.6f} "
                  f"loss {best[0]:.4f}", flush=True)

            opt = torch.optim.AdamW(param_groups, lr=args.lr, weight_decay=0.0)
            # block mode had a CONSTANT lr while joint hardcoded cosine; standard warmup+cosine here
            _wu = args.warmup or max(1, args.steps // 10)
            _block_sched = torch.optim.lr_scheduler.LambdaLR(
                opt, lambda st: min(1.0, (st + 1) / _wu)
                * 0.5 * (1.0 + math.cos(math.pi * min(1.0, st / max(1, args.steps)))))
            for step in range(1, args.steps + 1):
                nb_rows = max(1, args.batch)
                rs = [int(_perm[((step - 1) * nb_rows + j) % _perm.numel()]) if _perm is not None
                      else ((step - 1) * nb_rows + j) % ids_tr.shape[0] for j in range(nb_rows)]
                _cache_rs = [x if topk_cache is not None else None for x in rs]
                # v5b: ONE batched forward for the whole row set.  v5 ran block+tail once per
                # row (serial), so --batch bought nothing; at B=4 the tail's 24 blocks run as
                # real batched GEMMs.  Logits stay [B,T,V] f32 (~311 MB/row at 512 tokens), so
                # the per-row loss below slices instead of concatenating.
                _h_batch = torch.cat([h_tr[r:r + 1] for r in rs], dim=0)
                _ls_batch = block_logits(_h_batch)
                if args.hard_frac < 1.0:
                    _ce_t, _kl_t = zip(*[per_token_losses(_ls_batch[j:j + 1],
                                                          None if tgt_tr is None else tgt_tr[r],
                                                          ids_tr[r:r + 1], _cache_rs[j])
                                         for j, r in enumerate(rs)])
                    _ce_t = torch.cat(_ce_t, 0); _kl_t = torch.cat(_kl_t, 0)
                    _score = _ce_t + args.kl_weight * _kl_t
                    _k = max(1, int(_score.numel() * args.hard_frac))
                    _thr = torch.topk(_score.reshape(-1), _k, largest=True).values[-1]
                    _sel = _score >= _thr
                    loss = _score[_sel].mean()
                    ce, kl = _ce_t.mean(), _kl_t.mean()
                    del _ce_t, _kl_t, _score, _sel
                else:
                    _parts = [loss_of(_ls_batch[j:j + 1], None if tgt_tr is None else tgt_tr[r],
                                      ids_tr[r:r + 1], r=_cache_rs[j]) for j, r in enumerate(rs)]
                    ce = sum(x[0] for x in _parts) / len(_parts)
                    kl = sum(x[1] for x in _parts) / len(_parts)
                    loss = ce + args.kl_weight * kl
                del _ls_batch, _h_batch
                opt.zero_grad(set_to_none=True)
                loss.backward()
                if os.environ.get("K2_MEMDBG") and step == 1:
                    _m("after backward (step1)")
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                _block_sched.step()
                for so in sos.values():
                    so.clamp_scales(args.max_log)
                if args.train_w and args.refresh_every and step % args.refresh_every == 0:
                    with torch.no_grad():
                        for so in sos.values():
                            so.refresh_q()
                if step % args.eval_every == 0 or step == args.steps:
                    with torch.no_grad():
                        gce = gkl = 0.0
                        for r2 in range(h_gt.shape[0]):
                            a, k_ = loss_of(block_logits(h_gt[r2:r2 + 1]),
                                        None if tgt_gt is None else tgt_gt[r2], ids_gt[r2:r2 + 1],
                                        r=(_n_tr + r2) if topk_cache is not None else None)
                            gce += a.item()
                            gkl += k_.item()
                        gce /= h_gt.shape[0]
                        gkl /= h_gt.shape[0]
                    gl = gce + args.kl_weight * gkl
                    if gl < best[0]:
                        best = (gl, _snap())
                    print(f"  s{sweep} b{li:2d} step {step:3d} ce {ce.item():.4f} kl {kl.item():.6f} "
                          f"| gate ce {gce:.4f} kl {gkl:.6f} best {best[0]:.4f} "
                          f"({time.time()-t0:.0f}s)", flush=True)

            with torch.no_grad():
                for k, so in sos.items():
                    _sa, _sb = _sc(so)
                    _sa.copy_(best[1][k][0])
                    _sb.copy_(best[1][k][1])
                    if args.train_w and best[1][k][2] is not None:
                        so.w.data.copy_(best[1][k][2])
                        so.refresh_q()
                    _sb.copy_(best[1][k][1])
                for so in sos.values():
                    _sa, _sb = _sc(so)
                    _sa.requires_grad_(False)
                    _sb.requires_grad_(False)
                for k, so in sos.items():
                    su, sv = so.scales()
                    scales[k] = {"su": su.half().cpu(), "sv": sv.half().cpu(),
                                 "su0": (so.su0 if hasattr(so, "su0") else so.su).half().cpu(),
                                 "sv0": (so.sv0 if hasattr(so, "sv0") else so.sv).half().cpu(),
                                 "gate0": gce0 + args.kl_weight * gkl0, "gate": best[0],
                                 "K": so.K}
                    if args.train_w:
                        # the trained continuous master: needed to write a deployable pack
                        scales[k]["w"] = so.w.detach().half().cpu()
                # sequential refresh: the next block sees the trained student's outputs
                pe, am = pe_am(h_tr, pos_tr, li)
                h_tr = b(h_tr, attention_mask=am, position_embeddings=pe, use_cache=False)
                h_tr = (h_tr[0] if isinstance(h_tr, tuple) else h_tr).float()
                pe, am = pe_am(h_gt, pos_gt, li)
                h_gt = b(h_gt, attention_mask=am, position_embeddings=pe, use_cache=False)
                h_gt = (h_gt[0] if isinstance(h_gt, tuple) else h_gt).float()
                # downcast finished block back to f16 (deployed quantized weights) to free VRAM
                for so in sos.values():
                    if args.train_w and so.w_q is not None:
                        so.w = nn.Parameter(so.w_q.detach().half().contiguous(), requires_grad=False)
                        so.w_q = None
                        so.ste = False
                    else:
                        so.w = nn.Parameter(so.w.detach().half().contiguous(), requires_grad=False)
                    so.w_f16 = True
                b.half()
                del opt, param_groups, params   # keep `best` for the end-of-block report
            torch.save(scales, args.out)
            print(f"s{sweep} block {li:2d} done: gate {gce0 + args.kl_weight * gkl0:.4f} -> "
                  f"{best[0]:.4f} ({time.time()-t0:.0f}s)", flush=True)
            torch.cuda.empty_cache()

    print(f"done in {time.time()-t0:.0f}s -> {args.out} ({len(scales)} tensors)")


if __name__ == "__main__":
    main()
