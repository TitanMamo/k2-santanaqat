#!/usr/bin/env python
"""Task-level benchmark for K2 models through llama-server (OpenAI completions API).

Tasks:
  gsm8k   4-shot exact match (the bench_gsm8k template; a floor task for 0.5B base)
  arc     ARC-Easy, letter choice scored by first-token logprobs (partial-success task)
  probes  a small factual/arithmetic/logic set (free-form, substring match)
  hs      HellaSwag validation, 4-way ending scored by continuation logprobs

Usage:
  python k2_task_bench.py --port 8399 --tag f16 --tasks arc gsm8k probes --n 100 \
      --out /mnt/Data/qat_k2/tasks_f16.json
"""
import argparse
import json
import math
import re
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor


def post(port, body, timeout=600):
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/completions",
                                 data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def gen(port, prompt, max_tokens=320, stop=None):
    body = {"prompt": prompt, "max_tokens": max_tokens, "temperature": 0.0, "stop": stop or []}
    return post(port, body)["choices"][0]["text"]


def letter_choice(port, prompt, letters):
    """Return (best_letter, scores) from the first-token logprobs; fallback to 1-token gen."""
    try:
        r = post(port, {"prompt": prompt, "max_tokens": 1, "temperature": 0.0,
                        "logprobs": 8, "echo": False})
        ch = r["choices"][0]
        lp = ch.get("logprobs") or {}
        scores = {L: None for L in letters}
        content = lp.get("content")
        if content:
            for e in (content[0].get("top_logprobs") or []):
                s = (e.get("token") or "").strip().upper()
                v = e.get("logprob")
                if s in scores and v is not None:
                    scores[s] = v if scores[s] is None else max(scores[s], v)
        else:
            top = lp.get("top_logprobs") or []
            if top:
                for k, v in top[0].items():
                    s = k.strip().upper()
                    if s in scores:
                        scores[s] = v if scores[s] is None else max(scores[s], v)
        if any(v is not None for v in scores.values()):
            best = max((L for L in letters if scores[L] is not None), key=lambda L: scores[L])
            return best, scores
    except Exception:
        pass
    txt = gen(port, prompt, max_tokens=1).strip().upper()
    m = re.search(r"[A-E]", txt)
    best = m.group(0) if m else None
    return best, {best: 0.0} if best else {}


def score_continuation(port, prompt, completion, n_ctx_tokens):
    """Mean logprob of the continuation tokens via echo+logprobs."""
    r = post(port, {"prompt": prompt + completion, "max_tokens": 1, "temperature": 0.0,
                    "echo": True, "logprobs": 1})
    ch = r["choices"][0]
    lp = ch.get("logprobs") or {}
    content = lp.get("content") or []
    toks = [e.get("logprob") for e in content] if content else (lp.get("token_logprobs") or [])
    tail = toks[n_ctx_tokens:]
    if not tail:
        return -1e9
    vals = [v for v in tail if v is not None and math.isfinite(v)]
    return sum(vals) / max(1, len(vals))


# --- GSM8K -------------------------------------------------------------------------
FEWSHOT = [
    ("Natalia sold clips to 48 of her friends in April, and then she sold half as many clips in May. How many clips did Natalia sell altogether in April and May?",
     "Natalia sold 48/2 = 24 clips in May. Natalia sold 48+24 = 72 clips altogether in April and May. #### 72"),
    ("Weng earns $12 an hour for babysitting. Yesterday, she just did 50 minutes of babysitting. How much did she earn?",
     "Weng earns 12/60 = $0.2 per minute. Working 50 minutes, she earned 0.2 x 50 = $10. #### 10"),
    ("Betty is saving money for a new wallet which costs $100. Betty has only half of the money she needs. Her parents decided to give her $15 for that purpose, and her grandparents twice as much as her parents. How much more money does Betty need to buy the wallet?",
     "Betty has 100/2 = $50. Her parents gave her $15 and grandparents 2*15 = $30. Total: 50+15+30 = $95. She needs 100-95 = $5 more. #### 5"),
    ("James writes a 3-page letter to 2 different friends twice a week. How many pages does he write a year?",
     "He writes 3*2 = 6 pages per occasion, twice a week: 6*2 = 12 pages a week. A year: 12*52 = 624 pages. #### 624"),
]


def pmap(fn, xs, workers):
    """Ordered parallel map. workers<=1 keeps the old serial path for A/B comparison."""
    if workers is None or workers <= 1:
        return [fn(x) for x in xs]
    with ThreadPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(fn, xs))


def fmt(q, a=None):
    s = f"<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n"
    if a is not None:
        s += f"{a}<|im_end|>\n"
    return s


def gsm8k_prompt(question):
    return "".join(fmt(q, a) for q, a in FEWSHOT) + fmt(question)


def extract_answer(text):
    """Return (answer, rule).  The rule is recorded so a score can be audited: an answer
    taken from the fallback ("last number in the text") measures answer FORMAT, not
    arithmetic, so a run dominated by it must not be quoted as a math result."""
    # FIRST marker, not the last.  Measured on 2026-10-26: neither the F16 nor the quantized
    # model emits the <|im_end|> stop token on this 4-shot prompt, so both keep generating to the
    # 320-token cap and degenerate (F16 drifts into garbage, the quantized arm loops on its own
    # answer: 17.5 markers/answer vs 3.0).  Taking the LAST marker therefore scores the garbage
    # tail: F16 read 15.0% and PTQ 38.5% that way, while the FIRST marker gives 50.0% and 45.5% --
    # i.e. the "quantized arms are 2.5x better at math" inversion was a loop artifact.
    m = re.findall(r"####\s*\$?(-?[0-9][0-9,\.]*)", text)
    if m:
        return m[0].replace(",", "").rstrip("."), "marker"
    m = re.findall(r"(-?[0-9][0-9,\.]*)", text)
    if m:
        return m[0].replace(",", "").rstrip("."), "fallback"
    return None, "none"


def eval_gsm8k(port, n, dump):
    from datasets import load_dataset
    g = load_dataset("openai/gsm8k", "main", split="test")
    items = []
    for ex in list(g)[:n]:
        gold = ex["answer"].split("####")[-1].strip().replace(",", "")
        txt = gen(port, gsm8k_prompt(ex["question"]), max_tokens=320, stop=["<|im_end|>"])
        pred, rule = extract_answer(txt)
        items.append({"q": ex["question"][:160], "gold": gold, "pred": pred, "rule": rule,
                      "ok": pred == gold, "chars": len(txt),
                      "n_markers": len(re.findall(r"####", txt)),
                      "text": txt if dump else txt[:1200]})
        if len(items) % 20 == 0:
            acc = sum(i["ok"] for i in items) / len(items)
            nm = sum(1 for i in items if i["rule"] == "marker")
            print(f"  gsm8k {len(items)}/{n} acc {acc:.3f}  marker-format {nm}/{len(items)}", flush=True)
    return items


# --- ARC (Easy by default; Challenge for an unsaturated axis) ----------------------
ARC_SPLIT = "ARC-Easy"      # ARC-Challenge: a 7B scores ~57-62 % instead of 97.5 %


def eval_arc(port, n, dump):
    from datasets import load_dataset
    d = load_dataset("allenai/ai2_arc", ARC_SPLIT, split="test")
    items = []
    LETTERS = "ABCDE"
    exs = list(d) if n <= 0 else list(d)[:n]      # n <= 0 = every item
    for ex in exs:
        ch = ex["choices"]
        # FIX (2026-10-28): ARC-Easy has 8/200 items whose dataset labels are digits ("1".."4").
        # Presenting those digits and then scoring A-E meant every arm answered into a void and was
        # counted wrong (pred=None, scores={}). Re-lettering the choices A..E keeps one protocol for
        # all 200 items and maps the gold answer back onto the same alphabet.
        raw_labels = list(ch["label"])[:5]
        texts = list(ch["text"])[:5]
        labels = LETTERS[:len(texts)]
        prompt = "Question: " + ex["question"].strip() + "\n" + \
                 "\n".join(f"{L}. {t}" for L, t in zip(labels, texts)) + "\nAnswer:"
        best, scores = letter_choice(port, prompt, labels)
        key = ex["answerKey"]
        gold = labels[raw_labels.index(key)] if key in raw_labels else key
        ok = best == gold
        items.append({"q": ex["question"][:160], "gold": gold, "gold_raw": key, "pred": best,
                      "ok": ok, "scores": scores})
        if len(items) % 50 == 0:
            acc = sum(i["ok"] for i in items) / len(items)
            print(f"  arc {len(items)}/{len(exs)} acc {acc:.3f}", flush=True)
    # position breakdown: ARC is ordered by source, so a slice can be much easier than the whole set
    blk = 200
    print(f"  arc position breakdown (blocks of {blk}): "
          + "  ".join(f"{i//blk}:{sum(x['ok'] for x in items[i:i+blk])/max(1,len(items[i:i+blk])):.2f}"
                      for i in range(0, len(items), blk)), flush=True)
    return items


# --- HellaSwag ---------------------------------------------------------------------
def eval_hs(port, n, dump, hf, workers=4):
    from datasets import load_dataset
    d = load_dataset("Rowan/hellaswag", split="validation")
    letters = ["A", "B", "C", "D"]
    exs = list(d)[:n]

    def one(ex):
        ctx = ex["ctx"]
        ends = ex["endings"]
        prompt = (ctx + "\nWhich ending is most plausible?\n" +
                  "".join(f"{L}. {e}\n" for L, e in zip(letters, ends)) + "Answer:")
        best, scores = letter_choice(port, prompt, letters)
        gold = int(ex["label"])
        return {"q": ctx[:120], "gold": gold,
                "pred": letters.index(best) if best in letters else None,
                "ok": best == letters[gold], "scores": scores}

    items = []
    for i, it in enumerate(pmap(one, exs, workers)):
        items.append(it)
        if (i + 1) % 100 == 0:
            acc = sum(x["ok"] for x in items) / len(items)
            print(f"  hs {len(items)}/{n} acc {acc:.3f}", flush=True)
    return items


# --- probes ------------------------------------------------------------------------
PROBES = [
    ("The capital of France is", "Paris"),
    ("The capital of Germany is", "Berlin"),
    ("The capital of Japan is", "Tokyo"),
    ("2 + 2 =", "4"),
    ("7 * 8 =", "56"),
    ("12 - 5 =", "7"),
    ("The opposite of hot is", "cold"),
    ("Water freezes at 0 degrees", "Celsius"),
    ("The largest planet in the solar system is", "Jupiter"),
    ("The author of Hamlet was", "Shakespeare"),
    ("The chemical symbol for gold is", "Au"),
    ("The sun rises in the", "east"),
    ("One kilometer is 1000", "meters"),
    ("The square root of 81 is", "9"),
    ("The first president of the United States was", "Washington"),
    ("A triangle has", "three"),
    ("The currency of Japan is the", "yen"),
    ("The ocean between Europe and America is the", "Atlantic"),
    ("The number of days in a leap year is", "366"),
    ("The capital of Italy is", "Rome"),
    # --- appended 2026-10-22: expand n=20 -> 100 so the probe delta has real error bars.
    # The original 20 stay first, so PROBES[:20] is unchanged and old runs remain comparable.
    ("The capital of Spain is", "Madrid"),
    ("The capital of Russia is", "Moscow"),
    ("The capital of China is", "Beijing"),
    ("The capital of India is", "New Delhi"),
    ("The capital of Brazil is", "Bras"),
    ("The capital of Canada is", "Ottawa"),
    ("The capital of Australia is", "Canberra"),
    ("The capital of Egypt is", "Cairo"),
    ("The capital of Greece is", "Athens"),
    ("The capital of Portugal is", "Lisbon"),
    ("The capital of Sweden is", "Stockholm"),
    ("The capital of Norway is", "Oslo"),
    ("The capital of Poland is", "Warsaw"),
    ("The capital of Turkey is", "Ankara"),
    ("The capital of Mexico is", "Mexico City"),
    ("The capital of the Netherlands is", "Amsterdam"),
    ("The capital of Belgium is", "Brussels"),
    ("The capital of Austria is", "Vienna"),
    ("The capital of Switzerland is", "Bern"),
    ("The capital of Argentina is", "Buenos Aires"),
    ("The capital of South Korea is", "Seoul"),
    ("The capital of Thailand is", "Bangkok"),
    ("The capital of Vietnam is", "Hanoi"),
    ("The capital of Nigeria is", "Abuja"),
    ("The chemical symbol for silver is", "Ag"),
    ("The chemical symbol for iron is", "Fe"),
    ("The chemical symbol for sodium is", "Na"),
    ("The chemical symbol for calcium is", "Ca"),
    ("The chemical symbol for helium is", "He"),
    ("The chemical symbol for copper is", "Cu"),
    ("The chemical symbol for zinc is", "Zn"),
    ("The chemical symbol for lead is", "Pb"),
    ("The chemical symbol for mercury is", "Hg"),
    ("9 * 9 =", "81"),
    ("144 / 12 =", "12"),
    ("100 - 37 =", "63"),
    ("15 + 27 =", "42"),
    ("6 * 7 =", "42"),
    ("81 / 9 =", "9"),
    ("13 + 29 =", "42"),
    ("50 - 18 =", "32"),
    ("11 * 11 =", "121"),
    ("8 + 9 =", "17"),
    ("100 / 4 =", "25"),
    ("7 + 6 =", "13"),
    ("Water boils at 100 degrees", "Celsius"),
    ("The red planet is", "Mars"),
    ("The planet with the rings is", "Saturn"),
    ("The closest star to Earth is", "Sun"),
    ("The largest ocean on Earth is the", "Pacific"),
    ("The highest mountain in the world is", "Everest"),
    ("The smallest planet in the solar system is", "Mercury"),
    ("The natural satellite of Earth is the", "Moon"),
    ("The gas we need to breathe is", "oxygen"),
    ("H2O is commonly known as", "water"),
    ("The author of Romeo and Juliet was", "Shakespeare"),
    ("World War II ended in the year", "1945"),
    ("The first man on the moon was", "Armstrong"),
    ("The wall that fell in 1989 was the", "Berlin"),
    ("The French emperor defeated at Waterloo was", "Napoleon"),
    ("The Titanic sank in the year", "1912"),
    ("The US Declaration of Independence was signed in", "1776"),
    ("The author of 1984 was", "Orwell"),
    ("The author of Pride and Prejudice was", "Austen"),
    ("The boy wizard in J.K. Rowling's books is", "Harry Potter"),
    ("The author of The Hobbit was", "Tolkien"),
    ("The largest mammal on Earth is the", "blue whale"),
    ("The fastest land animal is the", "cheetah"),
    ("The number of continents on Earth is", "seven"),
    ("The number of legs on a spider is", "eight"),
    ("A dozen is", "12"),
    ("A century is", "100"),
    ("A score is", "20"),
    ("Half of 100 is", "50"),
    ("The number of months in a year is", "12"),
    ("The number of hours in a day is", "24"),
    ("The number of minutes in an hour is", "60"),
    ("The number of days in a week is", "seven"),
]


def eval_probes(port, n, dump):
    items = []
    for prompt, exp in PROBES[:n]:
        txt = gen(port, prompt, max_tokens=16)
        ok = exp.lower() in txt.lower()
        items.append({"q": prompt, "gold": exp, "text": txt[:120], "ok": ok,
                      "text_dump": txt if dump else None})
    return items


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--hf", default="/home/titan/.cache/huggingface/hub/models--unsloth--Qwen2.5-0.5B/snapshots/c96fd10340df5cf3780725aceb6f123e0987eea2",
                    help="tokenizer for the HellaSwag continuation split")
    ap.add_argument("--tasks", nargs="+", default=["arc", "gsm8k", "probes"])
    ap.add_argument("--arc-split", choices=["ARC-Easy", "ARC-Challenge"], default="ARC-Easy",
                    help="ARC difficulty. Easy is saturated for a 7B (97.5 pct, 2.5 points of "
                         "headroom); Challenge leaves ~40 points for the same cost per item.")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--out", default=None)
    ap.add_argument("--dump", action="store_true")
    ap.add_argument("--workers", type=int, default=4, help="concurrent requests (server needs -np N)")
    args = ap.parse_args()
    global ARC_SPLIT
    ARC_SPLIT = args.arc_split
    out = {"tag": args.tag, "tasks": {}}
    t0 = time.time()
    for t in args.tasks:
        print(f"== {t} ==", flush=True)
        if t == "gsm8k":
            items = eval_gsm8k(args.port, args.n, args.dump)
        elif t == "arc":
            items = eval_arc(args.port, args.n, args.dump)
        elif t == "hs":
            items = eval_hs(args.port, args.n, args.dump, args.hf, args.workers)   # was capped at 100 -> unusable for a 96.5% claim
        elif t == "probes":
            items = eval_probes(args.port, args.n, args.dump)
        else:
            continue
        acc = sum(i["ok"] for i in items) / max(1, len(items))
        out["tasks"][t] = {"acc": acc, "n": len(items), "items": items}
        print(f"== {t}: acc {acc:.4f} ({len(items)}) ==", flush=True)
    out["elapsed_s"] = time.time() - t0
    path = args.out or f"/mnt/Data/qat_k2/tasks_{args.tag}.json"
    json.dump(out, open(path, "w"), indent=1)
    print("wrote", path)


if __name__ == "__main__":
    main()
