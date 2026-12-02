#!/usr/bin/env python
"""Build a mixed QAT corpus (K1 npz format) from raw text sources.

Each source is tokenized, truncated to its target token count, cut into fixed-length
blocks, and the blocks are interleaved round-robin so a random-chunk sampler sees every
domain at the intended ratio.

Usage:
  python k2_mix_qat_corpus.py --hf HF --out mixed.npz --length 512 \
      --spec wiki:/path/wiki.train.raw:428000 uber:/path/ubergarm.txt:428000
"""
import argparse

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hf", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--length", type=int, default=512)
    ap.add_argument("--spec", nargs="+", required=True,
                    help="name:path:tokens (tokens = target token budget)")
    args = ap.parse_args()

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.hf)
    L = args.length
    per = []
    for s in args.spec:
        parts = s.split(":")
        name, path, ntok = parts[0], parts[1], int(parts[2])
        weight = int(parts[3]) if len(parts) > 3 else 1
        ids = tok(open(path).read(), add_special_tokens=False)["input_ids"][:ntok]
        blocks = [ids[i:i + L] for i in range(0, len(ids) - L + 1, L)]
        per.append((name, blocks, weight))
        print(f"{name}: {len(ids)} tokens -> {len(blocks)} blocks x{weight}", flush=True)

    out = []
    n_cycles = max(len(b) for _, b, _ in per)
    for i in range(n_cycles):
        for name, blocks, weight in per:
            for _ in range(weight):
                # repeat shorter sources so the per-cycle weights give a uniform ratio
                out.append(blocks[i % len(blocks)])
    arr = np.asarray(out, dtype=np.int32)
    np.savez_compressed(args.out, input_ids=arr)
    print("wrote", args.out, arr.shape, flush=True)


if __name__ == "__main__":
    main()
