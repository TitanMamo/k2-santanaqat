#!/usr/bin/env python
"""Local fallback for the K2 teacher top-k cache (when Modal GPU provisioning is unavailable).

The 7B F16 teacher is 14.2 GiB and cannot be resident on the 3060, but accelerate's device_map
can shard it across GPU + CPU: ~19 of 28 layers on the card, the rest in host RAM, the forward
handles the hand-off.  Slower than a datacentre card (rows are ~1-3 s instead of ~0.1 s), so use
it only when the cloud path is dead.

Output format is identical to modal_k2_teacher.py, i.e. exactly what
k2_block_qat_v5.py --tgt-cache expects:
    {"lp": [fp16 [T,k]], "ids": [int32 [T,k]], "n_tr": nblocks, "N": k}

Usage:
  python k2_teacher_cache_local.py --hf /mnt/Data/models/qwen25-7b \
      --npz /mnt/Data/qat_k2/poolv3b65.npz --rows 1538 --n-tr 1500 --k 32 \
      --out /mnt/Data/qat_k2/pipeline_qwen7b_clean/tgt_cache_top32.pt
"""
import argparse, os, time
import numpy as np
import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hf", required=True)
    ap.add_argument("--npz", default="/mnt/Data/qat_k2/poolv3b65.npz")
    ap.add_argument("--rows", type=int, default=1538)
    ap.add_argument("--n-tr", type=int, default=1500)
    ap.add_argument("--k", type=int, default=32)
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-memory", default="11GiB")   # GPU budget (leave room for activations)
    ap.add_argument("--load-8bit", action="store_true",
                    help="bitsandbytes int8 teacher: 7.2 GB, fully resident, ~0.005 nats from f16. "
                         "Use when the f16 teacher (14.2 GiB) does not fit the card.")
    args = ap.parse_args()

    from transformers import AutoModelForCausalLM
    t0 = time.time()
    if args.load_8bit:
        from transformers import BitsAndBytesConfig
        print(f"loading teacher {args.hf} in int8 (bitsandbytes, fully resident) ...", flush=True)
        bnb = BitsAndBytesConfig(load_in_8bit=True)
        m = AutoModelForCausalLM.from_pretrained(
            args.hf, quantization_config=bnb, device_map={"": 0},
            torch_dtype=torch.float16).eval()
    else:
        print(f"loading teacher {args.hf} fp16 with device_map auto (gpu {args.max_memory}) ...", flush=True)
        m = AutoModelForCausalLM.from_pretrained(
            args.hf, torch_dtype=torch.float16, device_map="auto",
            max_memory={0: args.max_memory, "cpu": "24GiB"}, low_cpu_mem_usage=True).eval()
    dev_map = getattr(m, "hf_device_map", {})
    on_gpu = sum(1 for v in dev_map.values() if str(v).startswith("cuda")) if dev_map else -1
    print(f"  {len(dev_map)} modules, {on_gpu} on GPU, rest on CPU; "
          f"cuda {torch.cuda.memory_allocated()/2**30:.1f} GiB", flush=True)

    ids_all = np.load(args.npz)["input_ids"][:args.rows]
    print(f"pool {args.npz}: {ids_all.shape} rows", flush=True)
    lp, idx = [], []
    with torch.no_grad():
        for r0 in range(0, args.rows, args.bs):
            # keep the ids on CPU: with device_map="auto" accelerate's hooks move each module's
            # inputs to that module's device, and forcing .cuda() here breaks the CPU-side
            # embedding ("index is on cuda:0, other tensors on cpu")
            x = torch.from_numpy(ids_all[r0:r0 + args.bs].astype("int64")).cpu()
            lg = m(input_ids=x).logits                       # [B, T, V] fp16
            for b in range(lg.shape[0]):
                l = torch.log_softmax(lg[b].float().cpu(), -1)
                v, i = l.topk(args.k, -1)
                lp.append(v.half())
                idx.append(i.to(torch.int32))
            del lg
            torch.cuda.empty_cache()
            if (r0 // args.bs) % 25 == 0:
                print(f"  {r0}/{args.rows} rows  ({time.time()-t0:.0f}s, "
                      f"{(time.time()-t0)/max(1,r0//args.bs):.2f}s/step)", flush=True)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    torch.save({"lp": lp, "ids": idx, "n_tr": args.n_tr, "N": args.k}, args.out)
    sz = os.path.getsize(args.out)
    print(f"saved {args.out}  {sz/1e6:.1f} MB  ({time.time()-t0:.0f}s total)", flush=True)


if __name__ == "__main__":
    main()
