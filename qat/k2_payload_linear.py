import os
#!/usr/bin/env python
"""PayloadLinear — compressed-resident K2 linear for QAT.

The trellis payload (3.34 bpw) stays in VRAM; the f16 weights are decoded transiently inside
each forward and are NOT retained between the forward and the recompute of the checkpointed
backward. Combined with per-block activation checkpointing this gives:

    VRAM = payload (0.63 GB @1.5B, 2.9 GB @7B) + ONE decoded block + activations + logits

i.e. Path 1 of the low-VRAM plan: the model is resident in compressed form, nothing streams
from host memory, and no f16 master copy exists.

The decode uses exllamav3's CUDA reconstruct (ms per tensor). The fused decode-into-GEMM
kernel (Phase 2) removes this pass and the f16 scratch.

Forward (same math as the deployed graph):
    y = sv * H( (H(x*su)) @ W_dec )      W_dec = decode(trellis)
"""
import numpy as np
import torch
import torch.nn as nn

import k2_codec
from k2_fused_triton import fused_mm

# token block of the fused decode-into-GEMM kernel (see the comment at the call site)
_BT = int(os.environ.get("K2_BT", "128"))

HAD = 128

# --- fused attention projections that the pack stores SPLIT --------------------------------
# spark2_5 (Spark-X2.x) has ONE fused `self_attn.q_k_v_proj`, while exllamav3 quantizes exactly
# those weights as three matrices (`q_proj`/`k_proj`/`v_proj`, each with its own suh/svh).
# `<prefix>.q_k_v_proj.trellis` therefore does not exist, and the old code's bare `continue` left
# the whole fused attention projection f16 in the student graph: 3 of 7 trellises per layer were
# never trained and the gate CE/KL described a student with better attention than the deployed
# model. Mapping the fused module onto its three sub-trellises is what fixes that.
#
# The output dim is [Q;K;V] in that order. That is the convention of every reference:
#   HF    modeling_spark.py:170-173   q = qkv[..., :q_dim]; k = [q_dim:q_dim+kv]; v = rest
#   exl   architecture/spark2_5.py:181  key_fused_qkv = "q_k_v_proj" -> the shared Attention split
#   ours  src/llama-build-context.cpp / src/graphs/build_spark2_5.cpp  llm_build_mul_mat_qkv
# and it is verified numerically on this checkpoint (qat_tools/SPARK2_5_PORT_NOTES.md §1: GGUF
# rows 0/1, 4096/4097, 5120/5121 match the HF tensor bit-exactly, while the interleaved candidate
# is ~26 sigma off). The slice sizes are read from the pack, never hard-coded.
FUSED_SPLITS = {"q_k_v_proj": ("q_proj", "k_proj", "v_proj")}

_NOTES = set()


def _note(msg):
    """Print a message once per process: replacement runs once per decoder layer (36 on Spark)."""
    if msg not in _NOTES:
        _NOTES.add(msg)
        print(f"  [payload] {msg}", flush=True)


def _trellis_or_none(sf, key):
    try:
        return sf.get_tensor(key + ".trellis")
    except Exception:  # noqa: BLE001  - a missing key is the normal "this linear is not quantized"
        return None


class _DtypeRef:
    """What PayloadLinear.weight returns: only `.dtype` is ever read (see the property)."""
    __slots__ = ("dtype",)

    def __init__(self, dtype):
        self.dtype = dtype


class PayloadLinear(nn.Module):
    def __init__(self, trellis, K, su, sv, h, bias=None, ext=None, fused=True, w_dtype=None):
        super().__init__()
        self.register_buffer("trellis", trellis.contiguous(), persistent=False)
        self.K = int(K)
        self.I, self.J = int(trellis.shape[0]), int(trellis.shape[1])
        self.in_f, self.out_f = self.I * 16, self.J * 16
        self.register_buffer("h", h.float().contiguous(), persistent=False)
        self.register_buffer("bias", None if bias is None else bias.float().to(trellis.device).contiguous())
        # su/sv arrive from the safetensors on CPU; follow the trellis to whatever device it is on
        # (without this, --payload dies with "found at least two devices" on the first forward)
        self.su = nn.Parameter(su.float().to(trellis.device).contiguous())
        self.sv = nn.Parameter(sv.float().to(trellis.device).contiguous())
        self._ext = ext
        self.fused = fused
        # the dtype the replaced nn.Linear had (model code reads `...weight.dtype` to pick the
        # compute dtype - Spark2_5DecoderLayer casts hidden_states to gate_proj.weight.dtype, so
        # reporting a different dtype than the block's other plain Linears crashes it)
        self.compute_dtype = torch.float16 if w_dtype is None else w_dtype
        if fused:
            self.register_buffer("perm", torch.from_numpy(np.asarray(k2_codec._perm_inv())).to(torch.int32),
                                 persistent=False)

    @property
    def weight(self):
        """No f16 master exists here. Model code that only needs the dtype - Spark2_5DecoderLayer
        does `hidden.to(self.mlp.gate_proj.weight.dtype)` - must keep working after replacement,
        so report the deployed compute dtype (f16) instead of raising AttributeError."""
        return _DtypeRef(self.compute_dtype)

    def scales(self):
        """Raw parameterisation: the loop treats these as the trainable scale pair."""
        return self.su.detach(), self.sv.detach()

    def decode(self):
        w = torch.empty((self.in_f, self.out_f), dtype=torch.float16, device=self.trellis.device)
        self._ext.reconstruct(w, self.trellis, self.K, False, True)
        return w

    def forward(self, x):
        sh, dtype = x.shape, x.dtype
        x = x.reshape(-1, self.in_f).float()
        nb_in = self.in_f // self.h.shape[0]
        x = (x * self.su).reshape(-1, nb_in, self.h.shape[0]) @ self.h
        if self.fused:
            # f16 operand = the deployed compute precision (and the tensor-core path)
            # BT: token block of the fused kernel. Each weight tile is decoded once per block,
            # so BT=512 at T=512 halves/quarters the decode work vs the 128 default - the
            # integrated-step BT sweep that picked 128 was measured at 0.5B, where the grid
            # (n_out ~ 560) underfilled the GPU at large BT. At 7B n_out is 224-1184.
            z = fused_mm(x.reshape(-1, self.in_f).to(torch.float16),
                         self.trellis, self.perm, self.K, block_t=_BT)
        else:
            # f16 scratch + cuBLAS. WHICH PATH IS FASTER DEPENDS ON THE MODEL SIZE (2026-11-14):
            #   1.5B (1536x8960, 27 MB fp16): fused is 1.28x faster (the scratch fits in L2)
            #   7B   (3584x18944, 136 MB):    scratch is 1.68x faster, 2.48 vs 4.16 s/step
            # The 7B fused kernel is launch-bound: 2,548 programs per step (one per 16-wide output
            # tile x token block), ~3.3 TFLOPS, 13,956 driver "Command Buffer Full" events.
            # This path also calls the reference decoder, so it is the more faithful of the two.
            w = self.decode()                        # f16, transient
            z = (x.reshape(-1, self.in_f).to(w.dtype) @ w).float()
        nb_out = self.out_f // self.h.shape[0]
        z = (z.reshape(-1, nb_out, self.h.shape[0]) @ self.h).reshape(-1, self.out_f) * self.sv
        if self.bias is not None:
            z = z + self.bias
        return z.reshape(*sh[:-1], self.out_f).to(dtype)


class FusedSplit(nn.Module):
    """A fused projection rebuilt as N Linears whose concatenation IS the fused output.

    The sub-modules keep the pack's own names (q_proj/k_proj/v_proj), so each one is replaced by
    its own trellis. forward() reproduces the replaced module's output exactly - a cat along the
    last dim - which keeps the HF attention's `qkv[..., :q_dim]` / `qkv[..., q_dim:...]` slicing
    valid without touching modeling_spark.py.
    """

    def __init__(self, parts):
        super().__init__()
        self._order = tuple(parts)                      # [Q; K; V]
        for leaf, mod in parts.items():
            setattr(self, leaf, mod)

    def forward(self, x):
        return torch.cat([getattr(self, leaf)(x) for leaf in self._order], dim=-1)


def _fused_split_spec(sf, key, leaves, mod):
    """Slices of a fused projection that the pack stores as `leaves`, or None if it does not.

    Returns [(leaf, sub_key, lo, hi, in_f, out_f)] in [Q;K;V] order. The widths come from the
    pack's own trellises, so a different head layout needs no change here; the caller verifies
    that the three slices add up to the fused module's out_features.
    """
    base = key.rpartition(".")[0]
    spec, off = [], 0
    for leaf in leaves:
        sub_key = f"{base}.{leaf}"
        tr = _trellis_or_none(sf, sub_key)
        if tr is None:
            return None
        I, J = int(tr.shape[0]), int(tr.shape[1])
        if I * 16 != mod.in_features:
            _note(f"{sub_key}: {I * 16} input features, but the fused module has "
                  f"{mod.in_features} - not splitting {key}")
            return None
        spec.append((leaf, sub_key, off, off + J * 16, I * 16, J * 16))
        off += J * 16
    if off != mod.out_features:
        raise ValueError(
            f"{key}: the pack's {'+'.join(leaves)} trellises cover {off} output features, but the "
            f"module has {mod.out_features}. Refusing to guess the fused row layout.")
    return spec


def _scales(sf, key, in_f, out_f, su_of, sv_of, fallback=None):
    """su/sv for one tensor: the deployed GGUF first (su_of/sv_of), else the pack's own suh/svh.

    fallback = (fused_key, lo, hi, fused_out_f) for a slice of a fused projection. A deployed
    pack that still carries the FUSED tensor has one `attn_qkv` su and one sv: its sv is per
    OUTPUT channel, so `sv[lo:hi]` is exact for the slice, and its su is the single input scale
    that fused tensor actually used - together they reproduce the deployed weight bit for bit.
    """
    if su_of is not None:
        try:
            return su_of(key, in_f), sv_of(key, out_f)
        except KeyError:
            if fallback is None:
                raise
            fkey, lo, hi, fout = fallback
            _note("split q/k/v: the deployed GGUF has no .su/.sv for attn_q/attn_k/attn_v "
                  "(it still carries the FUSED attn_qkv tensor), so the three slices take the "
                  "fused scales: su is one input vector, sv sliced per output row - exact")
            return su_of(fkey, in_f), sv_of(fkey, fout)[lo:hi]
    return sf.get_tensor(key + ".suh").float(), sf.get_tensor(key + ".svh").float()


def _make_payload(sf, key, mod, sl, h, dev, ext, fused, su_of, sv_of, fallback=None):
    """Build one PayloadLinear for `key`; `sl` = (lo, hi) output rows of `mod` it covers."""
    tr = _trellis_or_none(sf, key)
    K = int(tr.shape[-1] // 16)
    I, J = int(tr.shape[0]), int(tr.shape[1])
    su, sv = _scales(sf, key, I * 16, J * 16, su_of, sv_of, fallback)
    bias = getattr(mod, "bias", None)
    if bias is not None and sl is not None:
        bias = bias.detach()[sl[0]:sl[1]]
    return PayloadLinear(tr.to(dev), K, su, sv, h, bias=None if bias is None else bias.detach(),
                         ext=ext, fused=fused, w_dtype=mod.weight.dtype)


def _set_module(block, name, new):
    parent_name, _, leaf = name.rpartition(".")
    parent = block.get_submodule(parent_name) if parent_name else block
    setattr(parent, leaf, new)


def replace_linears_payload(block, sf, prefix, h, dev, ext, su_of=None, sv_of=None, fused=True):
    """Swap every trellis Linear for a PayloadLinear (trellis resident, decode on the fly).

    su_of/sv_of: optional callables (name -> vector) to take the scales from the deployed GGUF.
    A fused projection that the pack stores split (spark2_5's q_k_v_proj -> q/k/v, see
    FUSED_SPLITS) is rebuilt as three Linears first, so each slice keeps its own trellis.
    """
    out = {}
    for name, mod in list(block.named_modules()):
        if not isinstance(mod, nn.Linear):
            continue
        key = f"{prefix}.{name}" if name else prefix
        if _trellis_or_none(sf, key) is None:
            leaves = FUSED_SPLITS.get(name.rpartition(".")[2])
            spec = _fused_split_spec(sf, key, leaves, mod) if leaves else None
            if spec is None:
                if leaves:
                    _note(f"{key}: no .trellis and no split trellis - left f16 (untrained)")
                continue
            # one Linear per slice, then a wrapper that concatenates them back into the fused
            # output. The slices carry the f32 master weights only as a shape/consistency
            # placeholder; the trellis is what the forward uses.
            parts, subs = {}, {}
            for leaf, sub_key, lo, hi, in_f, out_f in spec:
                lin = nn.Linear(mod.in_features, out_f, bias=mod.bias is not None,
                                device=mod.weight.device, dtype=mod.weight.dtype)
                with torch.no_grad():
                    lin.weight.copy_(mod.weight.detach()[lo:hi])
                    if mod.bias is not None:
                        lin.bias.copy_(mod.bias.detach()[lo:hi])
                parts[leaf] = _make_payload(sf, sub_key, lin, None, h, dev, ext, fused,
                                            su_of, sv_of,
                                            fallback=(key, lo, hi, mod.out_features))
                subs[sub_key] = parts[leaf]
            _set_module(block, name, FusedSplit(parts))
            _note(f"q_k_v_proj: split into {'/'.join(leaves)} - {len(spec)} trellises per "
                  f"layer instead of 1 skipped fused projection")
            out.update(subs)
            continue
        pl = _make_payload(sf, key, mod, None, h, dev, ext, fused, su_of, sv_of)
        _set_module(block, name, pl)
        out[key] = pl
    return out
