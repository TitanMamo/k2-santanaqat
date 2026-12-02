#!/usr/bin/env python3
"""k2_retention.py — capability, recovery and retention with the paper's statistics.

Definitions follow the PR #2762 comment:
  capability  raw accuracy on the neutral set
  recovery    of the items the F16 reference solves, the fraction the arm still solves
              (matched by task_id) — the binding metric
  retention   mean over the five axes of (arm / f16), reported next to every per-axis ratio
  p           McNemar exact, two-sided, on the paired pass/fail counts (broke vs fixed)
  CI          Wilson 95 % on recovery

    python k2_retention.py --f16 f16.json --arm K2_3.180=k2.json [--arm ...] --task code
    python k2_retention.py --f16 f16.json --arm K2=k2.json --axes   # five-axis table

Inputs are the JSONs written by k2_code_bench.py / k2_task_bench.py (per-item `ok` + `task_id`,
or the aggregate `acc` for the task bench).
"""
import argparse
import json
import math


def wilson(k, n, z=1.96):
    if not n:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def mcnemar_exact(b, c):
    """Two-sided exact McNemar: b = broke (F16 ok, arm fail), c = fixed (F16 fail, arm ok)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def load(path, task="code"):
    d = json.load(open(path))
    if task not in d.get("tasks", {}):
        return None
    t = d["tasks"][task]
    items = t.get("items") or []
    ok = {it["task_id"]: bool(it.get("ok")) for it in items} if items else None
    return t.get("acc"), t.get("n"), ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--f16", required=True)
    ap.add_argument("--arm", action="append", default=[], help="label=path")
    ap.add_argument("--task", default="code")
    ap.add_argument("--axes", action="store_true", help="five-axis retention table")
    ap.add_argument("--md", action="store_true")
    a = ap.parse_args()

    if a.axes:
        f = {k: v for k, v in ((t, load(a.f16, t)) for t in ("code", "hs", "arc", "gsm8k", "probes")) if v}
        print(f"{'arm':14s} " + " ".join(f"{t:>10s}" for t in f) + "   retention (mean of arm/f16)")
        for spec in a.arm:
            label, path = spec.split("=", 1)
            vals, ratios = [], []
            for t in f:
                v = load(path, t)
                acc = v[0] if v else None
                vals.append(f"{acc*100:9.2f}" if acc is not None else f"{'-':>9s}")
                if acc is not None and f[t][0]:
                    ratios.append(acc / f[t][0])
            mean = 100.0 * sum(ratios) / len(ratios) if ratios else float("nan")
            print(f"{label:14s} " + " ".join(vals) + f"   {mean:6.1f}%  ({len(ratios)} axes)")
        print(f"{'F16':14s} " + " ".join(f"{f[t][0]*100:9.2f}" for t in f) + "   100.0%")
        return

    f_acc, f_n, f_ok = load(a.f16, a.task)
    solved = {k for k, v in f_ok.items() if v}
    n_ref = len(solved)
    print(f"F16 reference: {a.task} {f_acc*100:.1f}% on {f_n} items, solves {n_ref}\n")
    hdr = (f"{'arm':12s} {'raw':>7s} {'kept':>11s} {'recovery':>9s} {'95% CI':>13s} "
           f"{'fixed':>5s} {'broke':>5s} {'p':>7s} {'F16-failed solved':>18s}")
    print(hdr)
    for spec in a.arm:
        label, path = spec.split("=", 1)
        acc, n, ok = load(path, a.task)
        kept = sum(1 for i in solved if ok.get(i))
        broke = n_ref - kept
        fixed = sum(1 for i, v in ok.items() if v and not f_ok.get(i))
        pfail = sum(1 for i, v in f_ok.items() if not v)
        lo, hi = wilson(kept, n_ref)
        print(f"{label:12s} {acc*100:6.1f}% {kept:5d}/{n_ref:<5d} {100.0*kept/n_ref:8.1f}% "
              f"{lo*100:5.1f}-{hi*100:5.1f}% {fixed:5d} {broke:5d} {mcnemar_exact(broke, fixed):7.4f} "
              f"{fixed:6d}/{pfail:<4d} ({100.0*fixed/max(1,pfail):.1f}%)")


if __name__ == "__main__":
    main()
