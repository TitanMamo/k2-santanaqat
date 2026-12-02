#!/usr/bin/env python
"""K2 scale-only QAT pilot.

Freeze the trellis codes (decoded once to f32 w_rot) and train ONLY the su/sv scales,
using the exact deployed forward:

    y = sv * H( w_rot^T ( H(x * su) ) )        H = Sylvester 128 / sqrt(128)

The model is the HF Qwen2 with every EXL3-quantized Linear replaced by a K2Linear
holding the frozen w_rot and the trainable scales. Everything else (embedding, norms,
biases) stays frozen at f16/f32. Loss: plain next-token CE on wiki.train (a pilot;
the full K1 self-distillation can follow if the scales learn).

Usage:
  python k2_qat_pilot.py --exl3 /mnt/Data/qat_k2/qwen05_3.0bpw_wikisc_wikitrace \
      --steps 300 --lr 5e-4 --eval-chunks 4 --out /mnt/Data/qat_k2/k2_scales_pilot.pt
"""
import argparse
import json
import math
import sys
import time

import torch
import torch.nn as nn

from safetensors import safe_open

sys.path.insert(0, "/home/titan/exllamav3")
from exllamav3.ext import exllamav3_ext as ext  # noqa: E402

HF = "/home/titan/.cache/huggingface/hub/models--unsloth--Qwen2.5-0.5B/snapshots/c96fd10340df5cf3780725aceb6f123e0987eea2"
WIKI_TRAIN = "/mnt/Data/qat_k2/wikitext-2-raw/wiki.train.raw"
WIKI_TEST = "/mnt/Data/qat_k2/wikitext-2-raw/wiki.test.raw"


def sylvester(n: int) -> torch.Tensor:
    h = torch.ones(1, 1)
    while h.shape[0] < n:
        h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
    return h / math.sqrt(n)


class K2Linear(nn.Module):
    def __init__(self, w_rot: torch.Tensor, su: torch.Tensor, sv: torch.Tensor, h: torch.Tensor,
                 bias: torch.Tensor | None = None, wrot_f16: bool = False):
        super().__init__()
        self.in_f = w_rot.shape[0]
        self.out_f = w_rot.shape[1]
        # f16 base = the deployed values bit-for-bit; the per-matmul f32 cast is exact
        self.register_buffer("w_rot", (w_rot.half() if wrot_f16 else w_rot.float()).contiguous())
        self.register_buffer("h", h.float().contiguous())
        self.register_buffer("bias", None if bias is None else bias.float().contiguous())
        self.su = nn.Parameter(su.float().contiguous())
        self.sv = nn.Parameter(sv.float().contiguous())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        sh = x.shape
        x = x.reshape(-1, self.in_f).float()
        nb_in = self.in_f // self.h.shape[0]
        x = (x * self.su).reshape(-1, nb_in, self.h.shape[0]) @ self.h
        x = x.reshape(-1, self.in_f)
        w = self.w_rot if self.w_rot.dtype == torch.float32 else self.w_rot.float()
        z = x @ w
        nb_out = self.out_f // self.h.shape[0]
        z = (z.reshape(-1, nb_out, self.h.shape[0]) @ self.h).reshape(-1, self.out_f)
        z = z * self.sv
        if self.bias is not None:
            z = z + self.bias
        return z.reshape(*sh[:-1], self.out_f)


def replace_linears(model, exl3: str, h: torch.Tensor, dev: str, wrot_f16: bool = False):
    replaced = 0
    with safe_open(exl3 + "/model.safetensors", framework="pt") as sf:
        keys = [k for k in sf.keys() if k.endswith(".trellis")]
        for k in keys:
            name = k[:-len(".trellis")]
            # resolve the module first: the -eb embed also stores a .trellis key, but it is
            # an nn.Embedding, not a K2 linear (its w_rot would be 18.8 GiB)
            parent_name, _, leaf = name.rpartition(".")
            try:
                parent = model.get_submodule(parent_name) if parent_name else model
            except AttributeError:
                print("  skip (no module):", name)
                continue
            old = getattr(parent, leaf, None)
            if old is None:
                print("  skip (no attr):", name)
                continue
            if not isinstance(old, nn.Linear):
                print("  skip (not a Linear):", name)
                continue
            tr = sf.get_tensor(k).to(dev)
            K = int(tr.shape[-1] // 16)
            w = torch.empty((tr.shape[0] * 16, tr.shape[1] * 16), dtype=torch.float16, device=dev)
            ext.reconstruct(w, tr, K, False, True)
            torch.cuda.synchronize()
            su = sf.get_tensor(name + ".suh").to(dev)
            sv = sf.get_tensor(name + ".svh").to(dev)
            bias = getattr(old, "bias", None)
            setattr(parent, leaf, K2Linear(w, su, sv, h, bias=bias, wrot_f16=wrot_f16))
            del old, w, tr
            torch.cuda.empty_cache()
            replaced += 1
    return replaced


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exl3", required=True)
    ap.add_argument("--hf", default=HF)
    ap.add_argument("--hf-dtype", choices=["f32", "f16"], default="f32",
                    help="dtype of the HF scaffold (embed/norms); f16 saves ~1 GB on 1.5B+")
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--head-lr", type=float, default=None)
    ap.add_argument("--loss", choices=["ce", "kl", "kl+ce"], default="ce")
    ap.add_argument("--kl-weight", type=float, default=10.0)
    ap.add_argument("--wrot-f16", action="store_true",
                    help="store w_rot as f16 (deployed values), cast per matmul")
    ap.add_argument("--embed-override", default=None,
                    help="safetensors with `embed` [vocab, hidden] to use as the student embedding")
    ap.add_argument("--init-scales", default=None,
                    help="scale file from k2_recon_scales.py (ALS init)")
    ap.add_argument("--data-npz", default=None,
                    help="K1-format dataset npz with input_ids [blocks, length] (25.5M tokens)")
    ap.add_argument("--train-data", default=None,
                    help="raw text file for QAT training (default wiki.train)")
    ap.add_argument("--teacher-exl3", default=None,
                    help="EXL3 dir for a quantized teacher (default: the f16 model)")
    ap.add_argument("--warmup", type=int, default=0, help="linear warmup steps")
    ap.add_argument("--cosine", action="store_true", help="cosine LR decay to 0 over --steps")
    ap.add_argument("--length", type=int, default=512)
    ap.add_argument("--eval-chunks", type=int, default=4)
    ap.add_argument("--eval-every", type=int, default=100)
    ap.add_argument("--gate-npz", default=None,
                    help="DPQ validation-gate blocks (held-out target npz)")
    ap.add_argument("--gate-every", type=int, default=100)
    ap.add_argument("--gate-patience", type=int, default=3)
    ap.add_argument("--gate-blocks", type=int, default=64)
    ap.add_argument("--ema", type=float, default=0.0,
                    help="iterate averaging: export an EMA of su/sv instead of the best-gate "
                         "snapshot. Target: the measured KL-cost-per-unity-CE-gain that falls 4x "
                         "when lr drops 5x (K2_TRACKS.md:3516) is SGD noise at the optimum, and "
                         "averaging removes it without touching lr, steps, data or bits.")
    ap.add_argument("--ema-start", type=float, default=0.5,
                    help="fraction of --steps before the average starts")
    ap.add_argument("--out", default="/mnt/Data/qat_k2/k2_scales_pilot.pt")
    args = ap.parse_args()

    dev = "cuda"
    torch.manual_seed(0)
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.hf)
    teacher = None
    print(f"loading HF model ({args.hf_dtype})...")
    hf_dtype = torch.float16 if args.hf_dtype == "f16" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(args.hf, torch_dtype=hf_dtype).to(dev)
    if args.embed_override:
        from safetensors.torch import load_file
        emb = load_file(args.embed_override)["embed"].to(torch.float32)
        with torch.no_grad():
            model.get_input_embeddings().weight.copy_(
                emb.to(model.get_input_embeddings().weight.dtype))
        print("embed override:", tuple(emb.shape))
        del emb
        torch.cuda.empty_cache()
    h = sylvester(128).to(dev)
    print("replacing K2 linears...")
    n = replace_linears(model, args.exl3, h, dev, wrot_f16=args.wrot_f16)
    print("replaced", n, "linears")
    if args.init_scales:
        sd = torch.load(args.init_scales, map_location="cpu")
        loaded = 0
        with torch.no_grad():
            for name, m in model.named_modules():
                if isinstance(m, K2Linear) and name in sd:
                    m.su.copy_(sd[name]["su"].to(m.su.device).float())
                    m.sv.copy_(sd[name]["sv"].to(m.sv.device).float())
                    loaded += 1
        print(f"init scales: {loaded}/{len(sd)} tensors from {args.init_scales}")
    if args.loss in ("kl", "kl+ce"):
        print("loading teacher (f16)...")
        teacher = AutoModelForCausalLM.from_pretrained(args.hf, torch_dtype=torch.float16).to(dev).eval()
        for p in teacher.parameters():
            p.requires_grad_(False)
        if args.teacher_exl3:
            # fidelity test for the 7B+ path: the teacher is the same model at a higher
            # trellis rate (its w_rot is decoded f16 here; the *distribution* is quantized)
            n_t = replace_linears(teacher, args.teacher_exl3, h, dev, wrot_f16=True)
            for p in teacher.parameters():
                p.requires_grad_(False)
            print(f"teacher: quantized linears {n_t} from {args.teacher_exl3}")

    for p in model.parameters():
        p.requires_grad_(False)
    body_scales, head_scales = [], []
    for name, m in model.named_modules():
        if isinstance(m, K2Linear):
            m.su.requires_grad_(True)
            m.sv.requires_grad_(True)
            (head_scales if name == "lm_head" else body_scales).extend([m.su, m.sv])
    scales = body_scales + head_scales
    n_par = sum(p.numel() for p in scales)
    print(f"trainable scale values: {n_par} (head {sum(p.numel() for p in head_scales)})")

    train_src = args.train_data or WIKI_TRAIN
    with open(train_src) as f:
        train_text = f.read()
    with open(WIKI_TEST) as f:
        test_text = f.read()
    if args.data_npz:
        import numpy as np
        arr = np.load(args.data_npz)["input_ids"].astype("int64")
        train_ids = torch.from_numpy(arr.reshape(-1))
        print("train tokens (npz)", len(train_ids), "blocks", arr.shape)
    else:
        train_ids = tok(train_text, return_tensors="pt").input_ids[0]
    test_ids = tok(test_text, return_tensors="pt").input_ids[0]
    print("train tokens", len(train_ids), "test tokens", len(test_ids))

    gate_ids = None
    if args.gate_npz:
        import numpy as np
        g = np.load(args.gate_npz)["input_ids"][: args.gate_blocks].astype("int64")
        gate_ids = torch.from_numpy(g).to(dev)
        print("gate blocks", tuple(gate_ids.shape))

    def batch(bs=1):
        starts = torch.randint(0, len(train_ids) - args.length - 1, (bs,))
        return torch.stack([train_ids[s:s + args.length] for s in starts]).to(dev)

    @torch.no_grad()
    def eval_ppl():
        model.eval()
        losses = []
        for c in range(args.eval_chunks):
            a = c * args.length
            ids = test_ids[a:a + args.length].unsqueeze(0).to(dev)
            if ids.shape[1] < 2:
                break
            out = model(input_ids=ids, labels=ids)
            losses.append(out.loss.item())
        model.train()
        return math.exp(sum(losses) / max(1, len(losses))), losses

    @torch.no_grad()
    def gate_nll():
        model.eval()
        tot, n = 0.0, 0
        for i in range(0, gate_ids.shape[0], 8):
            ids = gate_ids[i:i + 8]
            loss = model(input_ids=ids, labels=ids).loss.item()
            tot += loss * ids.numel(); n += ids.numel()
        model.train()
        return tot / max(1, n)

    ppl0, l0 = eval_ppl()
    print(f"step 0: PPL {ppl0:.4f} (chunk CEs {['%.4f' % x for x in l0]})", flush=True)

    head_lr = args.head_lr if args.head_lr is not None else args.lr
    opt = torch.optim.AdamW([
        {"params": body_scales, "lr": args.lr},
        {"params": head_scales, "lr": head_lr},
    ], lr=args.lr, weight_decay=0.0)

    def _lr_factor(step):
        base = 1.0
        if args.warmup and step < args.warmup:
            base = (step + 1) / args.warmup
        if args.cosine:
            prog = min(1.0, (step + 1) / args.steps)
            base *= 0.5 * (1.0 + math.cos(math.pi * prog))
        return base

    sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_factor)
    print(f"lr body {args.lr} head {head_lr} loss {args.loss} "
          f"warmup {args.warmup} cosine {args.cosine}")
    model.train()
    t0 = time.time()
    best_gate, best_step, best_state, stale = float("inf"), 0, None, 0
    _ema = None
    _ema_from = max(1, int(args.ema_start * args.steps)) if args.ema > 0 else 0
    for step in range(1, args.steps + 1):
        ids = batch()
        logits = model(input_ids=ids).logits
        ce = None
        if args.loss in ("ce", "kl+ce"):
            ce = torch.nn.functional.cross_entropy(
                logits[:, :-1].reshape(-1, logits.shape[-1]), ids[:, 1:].reshape(-1))
        kl = None
        if teacher is not None:
            with torch.no_grad():
                tlog = teacher(input_ids=ids).logits
            lq = torch.nn.functional.log_softmax(logits[:, :-1].float(), dim=-1)
            lp = torch.nn.functional.log_softmax(tlog[:, :-1].float(), dim=-1)
            kl = torch.nn.functional.kl_div(lq, lp, log_target=True,
                                            reduction="none").sum(-1).mean()
        if args.loss == "ce":
            loss = ce
        elif args.loss == "kl":
            loss = kl
        else:
            loss = ce + args.kl_weight * kl
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(scales, 1.0)
        opt.step()
        sched.step()
        if args.ema > 0 and step >= _ema_from:
            with torch.no_grad():
                if _ema is None:
                    _ema = {n: {"su": m.su.detach().clone(), "sv": m.sv.detach().clone()}
                            for n, m in model.named_modules() if isinstance(m, K2Linear)}
                else:
                    _b = float(args.ema)
                    for n, m in model.named_modules():
                        if isinstance(m, K2Linear):
                            _ema[n]["su"].mul_(_b).add_(m.su.detach(), alpha=1.0 - _b)
                            _ema[n]["sv"].mul_(_b).add_(m.sv.detach(), alpha=1.0 - _b)
        if step % 25 == 0:
            msg = f"  step {step:4d}  loss {loss.item():.4f}"
            if ce is not None:
                msg += f"  ce {ce.item():.4f}"
            if kl is not None:
                msg += f"  kl {kl.item():.5f}"
            print(msg + f"  ({(time.time()-t0)/step:.2f}s/step)", flush=True)
        if step % args.eval_every == 0 or step == args.steps:
            ppl, ls = eval_ppl()
            print(f"step {step:4d}: PPL {ppl:.4f}  delta {100*(ppl/ppl0-1):+.2f}%", flush=True)
            model.train()
        if gate_ids is not None and (step % args.gate_every == 0 or step == args.steps):
            g = gate_nll()
            if g < best_gate - 1e-4:
                best_gate, best_step = g, step
                best_state = {name: {"su": m.su.detach().clone(), "sv": m.sv.detach().clone()}
                              for name, m in model.named_modules() if isinstance(m, K2Linear)}
                stale = 0
            else:
                stale += 1
            print(f"  gate {step:4d}: nll {g:.4f}  best {best_gate:.4f}@{best_step}", flush=True)
            if stale >= args.gate_patience:
                print("gate: early stop (no improvement)", flush=True)
                break

    if args.ema > 0 and _ema is not None:
        with torch.no_grad():
            for name, m in model.named_modules():
                if isinstance(m, K2Linear) and name in _ema:
                    m.su.copy_(_ema[name]["su"])
                    m.sv.copy_(_ema[name]["sv"])
        print(f"ema {args.ema}: exported the running average started at step {_ema_from} "
              f"(best-gate snapshot was {best_gate:.4f} at step {best_step})", flush=True)
    elif best_state is not None:
        with torch.no_grad():
            for name, m in model.named_modules():
                if isinstance(m, K2Linear) and name in best_state:
                    m.su.copy_(best_state[name]["su"])
                    m.sv.copy_(best_state[name]["sv"])
        print(f"gate: restored best snapshot @ step {best_step} (nll {best_gate:.4f})", flush=True)

    ppl1, _ = eval_ppl()
    print(f"FINAL: PPL {ppl0:.4f} -> {ppl1:.4f} ({100*(ppl1/ppl0-1):+.2f}%)")

    out = {}
    for name, m in model.named_modules():
        if isinstance(m, K2Linear):
            out[name] = {"su": m.su.detach().cpu(), "sv": m.sv.detach().cpu()}
    torch.save(out, args.out)
    print("saved scales ->", args.out)


if __name__ == "__main__":
    main()
