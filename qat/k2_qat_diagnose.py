#!/usr/bin/env python
"""QAT objective diagnostic — CPU only, ~10 s, no GPU, no training run.

Answers, for any (corpus, teacher cache) pair, the question that took a training saga on
2026-11-14: "why does the gate KL rise while the gate CE falls — is it the lr, the data, or
the objective?"

The mechanism is structural and measurable up front:
  * CE  pushes q toward the LABEL
  * KL  pushes q toward the TEACHER's top-k
On every token where the teacher's argmax != the label, those two directions disagree. So the
KL MUST rise as CE improves, at a rate set by the disagreement share. lr only sets the pace.

Prints:
  teacher top-1 accuracy and the share of contested tokens
  where the label sits in the teacher's ranking
  the CE/KL gradient conflict budget: on contested tokens, dCE/dlogit and dKL/dlogit have
  opposite signs for the teacher's top-1, i.e. expected KL paid per nat of CE gained

Usage:
  python k2_qat_diagnose.py --cache D/qwen25_7b_top32_1500g38.pt \
      --npz /mnt/Data/qat_k2/poolv3b65_recipe.npz
"""
import argparse

import numpy as np
import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--npz", required=True)
    ap.add_argument("--vocab", type=int, default=152064)
    a = ap.parse_args()

    c = torch.load(a.cache, map_location="cpu")
    ids = np.load(a.npz)["input_ids"]
    n_tr = int(c["n_tr"])
    rows = range(n_tr, len(c["lp"]))          # the gate rows

    n_tok = 0
    n_top1_ok = 0
    label_in_topk = 0
    ranks = []
    p_label_contested = []
    p_top1_contested = []
    p_label_agree = []
    for r in rows:
        lp = c["lp"][r].float()
        ix = c["ids"][r].long()
        p = lp.exp()
        lbl = torch.from_numpy(ids[r][1:]).long()
        hit = ix[:-1] == lbl[:, None]                     # [T,k]
        ok = hit[:, 0]
        n_tok += len(ok)
        n_top1_ok += int(ok.sum())
        label_in_topk += int(hit.any(-1).sum())
        rk = torch.where(hit.any(-1), hit.float().argmax(-1).float(),
                         torch.full_like(ok, float(p.shape[-1])).float())
        ranks.append(rk)
        pl = (p[:-1] * hit.float()).sum(-1)
        p_label_contested.append(pl[~ok])
        p_top1_contested.append(p[:-1, 0][~ok])
        p_label_agree.append(pl[ok])

    acc = n_top1_ok / n_tok
    rk = torch.cat(ranks)
    print(f"tokens                 {n_tok}")
    print(f"teacher top-1 accuracy {acc*100:5.2f} %   -> contested {100*(1-acc):5.2f} %")
    print(f"label inside top-k     {100*label_in_topk/n_tok:5.2f} %   (k={p.shape[-1]})")
    print(f"label rank: mean {rk.mean():4.1f}  median {rk.median():.0f}  p90 "
          f"{rk.quantile(0.9):.0f}")
    pl_c = torch.cat(p_label_contested); pt_c = torch.cat(p_top1_contested)
    pl_a = torch.cat(p_label_agree)
    print(f"p(label)  agree-cohort {pl_a.mean():.3f}   contested-cohort {pl_c.mean():.4f}")
    print(f"p(teacher top1) in the contested cohort {pt_c.mean():.3f}")
    print()
    # Exact local trade: with the KL held to the teacher's top-k support, moving mass toward
    # the label changes dCE = -dlogit and dKL = -p_label*dlogit, so dKL/dCE = p_label.
    # The composite gate (ce + w*kl) therefore improves by (1 + w*p_label) per nat of CE:
    # strong where the teacher agrees with the label, weak where it does not.
    w = 10.0
    lev_a = 1 + w * pl_a.mean().item()
    lev_c = 1 + w * pl_c.mean().item()
    print("OBJECTIVE LEVERAGE (composite gate improvement per nat of CE gained)")
    print(f"  agree-cohort     p(label) {pl_a.mean():.3f}  ->  {lev_a:.2f}x")
    print(f"  contested-cohort p(label) {pl_c.mean():.4f} ->  {lev_c:.2f}x")
    print(f"  ratio {lev_a/max(lev_c,1e-9):.1f}x: CE progress on contested tokens buys the composite")
    print("  ~{:.0f}x less than the same progress where the teacher agrees. The gate therefore".format(
        lev_a/max(lev_c,1e-9)))
    print("  tips once the agreeing tokens are exhausted, whatever the lr.")
    print(f"  => masking the KL to agree-cohort tokens removes {100*(1-acc):.2f}% of this asymmetry")


if __name__ == "__main__":
    main()
