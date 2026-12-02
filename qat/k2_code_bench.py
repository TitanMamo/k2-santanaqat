#!/usr/bin/env python
"""k2_code_bench.py — smallish executable coding benchmark (MBPP) with a one-step feedback retry.

Per item: 3-shot MBPP prompt -> generate the function -> run the item's asserts in a
subprocess. If it fails, feed the failing assert back and let the model produce a corrected
version (pass@2 with feedback; the "slightly agentic" part, bounded to one retry).

Emits the same task JSON shape as k2_task_bench.py (task name "code") so k2_task_compare.py
works unchanged. Items are sorted by task_id, identical across runs.

Usage:
  python k2_code_bench.py --port 8399 --tag f16                       # all 424 eval items
  python k2_code_bench.py --port 8399 --tag clean --ids code_ids_f16.json
  python k2_code_bench.py --port 8399 --tag f16 --n 20 --out /tmp/x.json   # smoke
"""
import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import urllib.request

DATA = "/mnt/Data/qat_k2/code_eval/sanitized-mbpp.json"
PY = sys.executable
SENTINEL = "__K2_TESTS_COMPLETED__"

SYS = ("You are an expert Python programmer, and here is your task: {prompt} "
       "Your code should pass these tests:\n\n{tests}\n\n[BEGIN]\n{code}[DONE]\n\n")


def load_items(path=DATA):
    d = json.load(open(path))
    return sorted(d, key=lambda x: x["task_id"])


def build_fewshot(items):
    """First 3 sanitized items as few-shot; they are excluded from the eval set."""
    shots, ids = [], []
    for it in items[:3]:
        tests = "\n".join(it["test_list"])
        code = it["code"].rstrip("\n") + "\n"
        shots.append(SYS.format(prompt=it["prompt"], tests=tests, code=code))
        ids.append(it["task_id"])
    return "".join(shots), ids


def target_prompt(it):
    return SYS.format(prompt=it["prompt"], tests="\n".join(it["test_list"]),
                      code="")[:-len("[DONE]\n\n")]


def gen(port, prompt, max_tokens=320, stop=("[DONE]", "\n\n\n")):
    body = json.dumps({"prompt": prompt, "max_tokens": max_tokens, "temperature": 0,
                       "stop": list(stop), "top_k": 1}).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/completions", data=body,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        d = json.loads(r.read())
    return d["choices"][0]["text"]


def extract_code(text):
    """Slice out the first plausible top-level def block (drops trailing prose)."""
    text = text.split("[DONE]")[0]
    lines = text.splitlines()
    start = next((i for i, l in enumerate(lines)
                  if l.startswith(("def ", "import ", "from ", "class "))), None)
    if start is None:
        return ""
    out = []
    for l in lines[start:]:
        if l and not l[0].isspace() and not l.startswith(("#", "def ", "import ", "from ",
                                                          "class ", "@")):
            break
        out.append(l)
    return "\n".join(out).strip("\n")


def run_tests(it, code, timeout=10):
    imports = "\n".join(it.get("test_imports") or [])
    # The model's code runs BEFORE the asserts, so a bare `sys.exit(0)` / `os._exit(0)`
    # would exit 0 and be scored as a pass. Require a sentinel printed AFTER the tests.
    body = "\n".join(x for x in (imports, code, "\n".join(it["test_list"])) if x)
    src = body + f"\nprint({SENTINEL!r})\n"
    with tempfile.TemporaryDirectory() as td:
        env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "HOME": td,
               "PYTHONHASHSEED": "0", "PYTHONDONTWRITEBYTECODE": "1"}
        try:
            p = subprocess.run([PY, "-c", src], capture_output=True, text=True,
                               timeout=timeout, cwd=td, env=env)
        except subprocess.TimeoutExpired:
            return False, "timeout"
        if p.returncode == 0:
            if SENTINEL in (p.stdout or ""):
                return True, ""
            return False, "exit 0 before the tests completed (no sentinel)"
        err = (p.stderr or "").strip().splitlines()
        return False, (err[-1] if err else f"exit {p.returncode}")[:300]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8399)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--ids", help="JSON list of task_ids to run (e.g. the F16-solvable set)")
    ap.add_argument("--n", type=int, default=0, help="first N eval items (0 = all)")
    ap.add_argument("--attempts", type=int, default=2)
    ap.add_argument("--data", default=DATA)
    ap.add_argument("--out", default=None)
    ap.add_argument("--ids-out", default=None, help="write the task_ids this run solved")
    ap.add_argument("--workers", type=int, default=4,
                    help="concurrent items (the server batches them; 1 = sequential). MBPP items are independent")
    args = ap.parse_args()

    items = load_items(args.data)
    fewshot, shot_ids = build_fewshot(items)
    eval_items = [it for it in items if it["task_id"] not in shot_ids]
    if args.ids:
        want = set(json.load(open(args.ids)))
        eval_items = [it for it in eval_items if it["task_id"] in want]
    if args.n:
        eval_items = eval_items[:args.n]

    t0 = time.time()

    def run_item(it):
        """One MBPP item: up to --attempts generations with the failing assert fed back."""
        prompt = fewshot + target_prompt(it)
        ok, code, err, used, nerr = False, "", "", 0, 0
        for a in range(args.attempts):
            used = a + 1
            try:
                raw = gen(args.port, prompt)
            except Exception as e:  # noqa: BLE001
                err = f"gen error: {e}"
                nerr += 1
                if a + 1 < args.attempts:      # transport error: retry the SAME prompt
                    time.sleep(1.0)
                    continue
                break
            code = extract_code(raw)
            ok, err = run_tests(it, code)
            if ok:
                break
            # one-step feedback retry: show the failing assert and ask for a corrected version
            prompt = (prompt + code + "\n\n# The tests failed with:\n# " + err.replace("\n", "\n# ")
                      + "\n# Corrected version:\n[BEGIN]\n")
        return ({"q": it["prompt"][:100], "gold": it["code"][:200], "pred": code,
                 "ok": ok, "task_id": it["task_id"], "attempts": used, "error": err}, nerr)

    workers = max(1, args.workers or 1)
    results = []
    if workers > 1:
        import threading
        from concurrent.futures import ThreadPoolExecutor, as_completed
        lock, done = threading.Lock(), [0]
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = {ex.submit(run_item, it): it for it in eval_items}
            for fu in as_completed(futs):
                results.append(fu.result())
                with lock:
                    done[0] += 1
                    n = done[0]
                    if n % 25 == 0 or n == len(eval_items):
                        acc0 = sum(r["ok"] for r, _ in results) / len(results)
                        print(f"  code {n}/{len(eval_items)} pass {acc0*100:.1f}% "
                              f"({time.time()-t0:.0f}s, {workers} workers)", flush=True)
    else:
        for k, it in enumerate(eval_items):
            results.append(run_item(it))
            if (k + 1) % 10 == 0 or k + 1 == len(eval_items):
                acc0 = sum(r["ok"] for r, _ in results) / len(results)
                print(f"  code {k+1}/{len(eval_items)} pass {acc0*100:.1f}% ({time.time()-t0:.0f}s)",
                      flush=True)

    order = {it["task_id"]: i for i, it in enumerate(eval_items)}
    results.sort(key=lambda r: order[r[0]["task_id"]])   # stable, deterministic output order
    recs = [r for r, _ in results]
    n_gen_err = sum(ne for _, ne in results)
    solved = [r["task_id"] for r in recs if r["ok"]]

    acc = sum(r["ok"] for r in recs) / max(1, len(recs))
    if n_gen_err > 0.10 * max(1, len(recs)):
        raise SystemExit(f"ABORT: {n_gen_err}/{len(recs)} generation errors (>10%) -- the server "
                         f"died mid-run; refusing to write a {acc*100:.1f}% pseudo-result to {args.out}")
    out = {"tag": args.tag,
           "tasks": {"code": {"acc": acc, "n": len(recs), "gen_errors": n_gen_err, "items": recs}},
           "elapsed_s": round(time.time() - t0, 1)}
    path = args.out or f"/mnt/Data/qat_k2/tasks_{args.tag}.json"
    if os.path.exists(path) and not args.out:
        old = json.load(open(path))
        if old.get("tasks", {}).get("code", {}).get("n", 0) > len(recs):
            raise SystemExit(f"REFUSE: {path} already holds a {old['tasks']['code']['n']}-item run; "
                             f"this is {len(recs)} items -- pass --out for a scratch run")
        old.setdefault("tasks", {}).update(out["tasks"])
        old["elapsed_s"] = old.get("elapsed_s", 0) + out["elapsed_s"]
        out = old
    json.dump(out, open(path, "w"), indent=1)
    if args.ids_out:
        json.dump(sorted(solved), open(args.ids_out, "w"), indent=0)
    print(f"== code: acc {out['tasks']['code']['acc']*100:.1f}% ({len(recs)}) "
          f"pass@{args.attempts}+feedback; gen_errors {n_gen_err}; solved {len(solved)} -> {path}")


if __name__ == "__main__":
    main()
