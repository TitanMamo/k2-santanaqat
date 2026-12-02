#!/usr/bin/env python
"""Watch a QAT log and say out loud when the run has stopped learning.

The 7B run of 2026-11-14 spent 725 of its 1,500 steps adding 0.0002 to the gate - half the
wall time bought nothing. This turns that observation into a message instead of a post-mortem.

    python qat_tools/k2_plateau_watch.py /tmp/opencode/qat_318_scratch.log --every 5

Prints one line per new checkpoint (grep-style stats) and, when the gate's best has moved less
than --eps over the last --window steps, a recommendation to stop early with the time saved.

Exit status: 0 always (it is a monitor). Follow a live log with `tail -f | ...` or point it at
the file and let it poll.
"""
import argparse
import os
import re
import time

LINE = re.compile(
    r"joint step\s+(\d+) ce ([\d.]+) kl ([\d.]+) \| gate ce ([\d.]+) kl ([\d.]+) best ([\d.]+)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("log")
    ap.add_argument("--window", type=int, default=8, help="checkpoints in the plateau window")
    ap.add_argument("--eps", type=float, default=5e-4,
                    help="relative gate improvement below which the run counts as flat")
    ap.add_argument("--total-steps", type=int, default=1500)
    ap.add_argument("--step-seconds", type=float, default=2.5, help="to estimate the time saved")
    ap.add_argument("--every", type=int, default=1, help="print every Nth checkpoint")
    ap.add_argument("--follow", action="store_true", help="keep polling the file")
    a = ap.parse_args()

    seen, rows = 0, []
    said = False
    while True:
        if os.path.exists(a.log):
            with open(a.log, "r", errors="ignore") as f:
                f.seek(0)
                for ln in f:
                    m = LINE.search(ln)
                    if not m or int(m.group(1)) <= seen:
                        continue
                    seen = int(m.group(1))
                    rows.append((seen, float(m.group(2)), float(m.group(3)),
                                 float(m.group(4)), float(m.group(5)), float(m.group(6))))
                    if len(rows) % a.every:
                        continue
                    _, ce, kl, gce, gkl, best = rows[-1]
                    print(f"step {seen:4d}  ce {ce:.4f}  kl {kl:.6f}  "
                          f"gate ce {gce:.4f} kl {gkl:.6f}  best {best:.4f}", flush=True)
                    if len(rows) > a.window:
                        old = rows[-a.window - 1]
                        d_best = 100 * (best - old[5]) / max(old[5], 1e-9)
                        d_ce = 100 * (gce - old[3]) / max(old[3], 1e-9)
                        if abs(d_best) < 100 * a.eps and len(rows) > a.window:
                            left = a.total_steps - seen
                            print(f"  !! objective has converged: over the last "
                                  f"{seen - old[0]} steps the best value moved {d_best:+.3f}% and "
                                  f"the CE term {d_ce:+.3f}%.\n"
                                  f"     Recommendation: stop here. Further training is unlikely to "
                                  f"change quality and costs ~{left * a.step_seconds / 60:.0f} min "
                                  f"({left} of {a.total_steps} steps).", flush=True)
                            said = True
        if not a.follow:
            break
        time.sleep(20)
    if not rows:
        print("no checkpoints parsed yet", flush=True)
    elif not said:
        print("  (no stagnation detected)", flush=True)


if __name__ == "__main__":
    main()
