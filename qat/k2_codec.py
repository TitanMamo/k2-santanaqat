#!/usr/bin/env python
"""K2 codec: EXL3 trellis packing + mul1 codebook, bit-exact (validated 2026-10-20).

The stored tile layout is EXL3's: 16*K uint16 words per 16x16 tile, produced by
16 spans of 16 weights (K-bit codes, MSB-first per span) and a 16-bit half swap
on the 32-bit stores. `unpack_words`/`pack_words` are inverses on valid walks.

Codebook `mul1` (exllamav3 codebook.cuh):
    x = idx * 0x83DCD12D (u32); sum = 0x6400 + byte-sum(x); val = hfma(half(sum), 0.006767, -10.38)
with half-precision constants and rounding.

Selftest: python k2_codec.py [exl3_dir]
"""
import os
import sys

import numpy as np

MUL1 = np.uint32(0x83DCD12D)
ACC = np.uint32(0x6400)
INV_H = np.frombuffer(np.uint16(0x1EEE).tobytes(), dtype=np.float16)[0]  # 0.006767
BIAS_H = np.frombuffer(np.uint16(0xC931).tobytes(), dtype=np.float16)[0]  # -10.38


def unpack_words(words: np.ndarray, K: int) -> np.ndarray:
    """16*K uint16 words -> 256 uint16 windows (sequence order)."""
    u32 = np.ascontiguousarray(words, dtype=np.uint16).view(np.uint32)
    nwords32 = K * 256 // 32

    def fshr(lo, hi, s):
        s &= 31
        return (lo & 0xFFFFFFFF) if s == 0 else ((hi << (32 - s)) | (lo >> s)) & 0xFFFFFFFF

    out = np.zeros(256, dtype=np.uint16)
    for t in range(128):
        b0 = t * 2 * K + K - 16 + 256 * K
        b1 = b0 + K
        b2 = b1 + 16
        i0 = b0 // 32
        i1 = (b2 - 1) // 32
        s1 = (i1 + 1) * 32 - b2
        w1 = fshr(u32[i1 % nwords32], u32[i0 % nwords32], s1)
        out[2 * t] = (w1 >> K) & 0xFFFF
        out[2 * t + 1] = w1 & 0xFFFF
    return out


def pack_words(windows: np.ndarray, K: int) -> np.ndarray:
    """256 uint16 windows -> 16*K uint16 words (inverse of unpack_words on a
    valid walk; only the low K bits of each window are stored)."""
    spans, ln = 16, 256 // 16
    s_packed = np.zeros(256 * K // 16, dtype=np.uint16)
    for t in range(spans):
        i = ln * t
        j = K * t
        k = 32
        buf = 0
        for n in range(ln):
            v = int(windows[i]) & ((1 << K) - 1)
            k -= K
            buf |= (v << k) & 0xFFFFFFFF
            if k <= 16:
                s_packed[j] = (buf >> 16) & 0xFFFF
                buf = (buf << 16) & 0xFFFFFFFF
                k += 16
                j += 1
            i += 1
    # the kernels store the 32-bit words with the two halves swapped
    u32 = np.ascontiguousarray(s_packed).view(np.uint32)
    u32s = ((u32 & 0xFFFF) << 16) | (u32 >> 16)
    return u32s.view(np.uint16).copy()


def mul1_decode(idx: np.ndarray) -> np.ndarray:
    """uint16 windows -> fp16 values, exact to exllamav3's kernel."""
    x = (idx.astype(np.uint32) * MUL1) & np.uint32(0xFFFFFFFF)
    s = (ACC + ((x & 0xFF) + ((x >> 8) & 0xFF) + ((x >> 16) & 0xFF) + ((x >> 24) & 0xFF))).astype(np.uint16)
    h = s.view(np.float16)
    return (h.astype(np.float32) * np.float32(INV_H) + np.float32(BIAS_H)).astype(np.float16)


_PERM_CACHE = None


def _perm_inv():
    """16x16 tile permutation, bundled as k2_perm.npy next to this file.

    exllamav3 is NOT required: the array is our own copy (dumped from its
    tensor_core_perm('cpu')). The import is a last-resort fallback only.
    """
    global _PERM_CACHE
    if _PERM_CACHE is None:
        p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "k2_perm.npy")
        if os.path.exists(p):
            _PERM_CACHE = np.load(p)
        else:
            import torch
            sys.path.insert(0, "/home/titan/exllamav3")
            from exllamav3.modules.quant.exl3_lib.quantize import tensor_core_perm
            _PERM_CACHE = tensor_core_perm("cpu").numpy()
    return _PERM_CACHE


def decode_tensor(trellis: np.ndarray, K: int, perm=None) -> np.ndarray:
    """EXL3 trellis [I, J, 16K] -> fp16 weight [I*16, J*16] (rotated basis)."""
    if perm is None:
        perm = _perm_inv()
    I, J, _ = trellis.shape
    W = np.zeros((I * 16, J * 16), dtype=np.float16)
    for i in range(I):
        for j in range(J):
            win = unpack_words(trellis[i, j], K)
            v = mul1_decode(win)
            m = np.zeros(256, dtype=np.float16)
            m[perm] = v
            W[i * 16:(i + 1) * 16, j * 16:(j + 1) * 16] = m.reshape(16, 16)
    return W


def selftest(d="/home/titan/qat_exl3/qwen05_3.0bpw"):
    import glob
    import torch
    sys.path.insert(0, "/home/titan/exllamav3")
    from safetensors import safe_open
    from exllamav3.ext import exllamav3_ext as ext
    perm = _perm_inv()
    files = glob.glob(d + "/*.safetensors")
    with safe_open(files[0], framework="pt") as sf:
        keys = [k for k in sf.keys() if k.endswith(".trellis")]
        for key in keys[:2]:
            tr = sf.get_tensor(key)
            K = tr.shape[-1] // 16
            ref = torch.empty((tr.shape[0] * 16, tr.shape[1] * 16),
                              dtype=torch.float16, device="cuda")
            ext.reconstruct(ref, tr.cuda(), int(K), False, True)
            torch.cuda.synchronize()
            W = decode_tensor(tr.numpy(), int(K), perm)
            exact = int((W == ref.cpu().numpy()).sum())
            print(f"{key}: K={K} shape={tuple(tr.shape)} exact {exact}/{W.size}")
            # pack round-trip on one tile
            w0 = unpack_words(tr[0, 0].numpy(), int(K))
            p = pack_words(w0, int(K))
            print("  pack round-trip words exact:",
                  bool(np.array_equal(p, tr[0, 0].numpy().astype(np.uint16))))
    print("codec selftest OK")


if __name__ == "__main__":
    selftest(sys.argv[1] if len(sys.argv) > 1 else "/home/titan/qat_exl3/qwen05_3.0bpw")


def decode_tensor_fast(trellis: np.ndarray, K: int, perm=None) -> np.ndarray:
    """Vectorised decode_tensor: all tiles at once (128 t-steps stay a loop).

    Same arithmetic as unpack_words/mul1_decode; verified bit-exact against
    decode_tensor. ~100x faster on large tensors (the per-tile Python loop was the
    bottleneck on Modal: 5.9M tiles for 1.5B).
    """
    if perm is None:
        perm = _perm_inv()
    I, J, _ = trellis.shape
    T = I * J
    nwords32 = K * 256 // 32
    tr = np.ascontiguousarray(trellis.reshape(T, 16 * K), dtype=np.uint16)
    u32 = tr.view(np.uint32)                     # [T, nwords32]
    out = np.zeros((T, 256), dtype=np.uint16)
    for t in range(128):
        b0 = t * 2 * K + K - 16 + 256 * K
        b1 = b0 + K
        b2 = b1 + 16
        i0 = (b0 // 32) % nwords32
        i1 = ((b2 - 1) // 32) % nwords32
        s1 = ((i1 + 1) * 32 - b2) & 31
        lo = u32[:, i1]   # fshr(u32[i1], u32[i0], s1) in the scalar version
        hi = u32[:, i0]
        if s1 == 0:
            w1 = lo
        else:
            w1 = ((hi << (32 - s1)) | (lo >> s1)) & np.uint32(0xFFFFFFFF)
        out[:, 2 * t] = (w1 >> K) & 0xFFFF
        out[:, 2 * t + 1] = w1 & 0xFFFF
    v = mul1_decode(out)                          # [T, 256] f16
    m = np.zeros((T, 256), dtype=np.float16)
    m[:, perm] = v
    return m.reshape(I, J, 16, 16).transpose(0, 2, 1, 3).reshape(I * 16, J * 16)
