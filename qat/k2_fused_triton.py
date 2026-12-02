"""k2_fused_triton.py — fused trellis-decode + GEMM (Path 1, Phase 2).

W[x, o] is decoded from the trellis tile (16x16) on the fly inside the GEMM, so no f16 weight
tensor is ever materialised. Two orientations:
  transpose=False:  y[t, o] = sum_x  x[t, x] * W[x, o]        (forward)
  transpose=True :  y[t, x] = sum_o  x[t, o] * W[x, o]        (backward, input gradient)

Decode (vectorised): for each of the 256 positions in a 16x16 tile the source word pair and bit
shift are fixed by K, so they are precomputed on the host (LO_IDX, HI_IDX, SHIFT, ODD). One
gather of 256 words + ~10 vector ops per tile -> the 256 values in permutation order; the tile
is then `m[p] = v[ip[p]]` (gather + reshape). The permuted tile is cast to the input dtype and
fed to tl.dot (f16 tensor cores).
"""
import numpy as np
import torch
import triton
import triton.language as tl


def _tables(K):
    """Per-position source word indices / shift / half selector for the trellis unpack."""
    n32 = K * 8
    lo = np.zeros(256, np.int32)
    hi = np.zeros(256, np.int32)
    sh = np.zeros(256, np.int32)
    odd = np.zeros(256, np.int32)
    for t in range(128):
        b0 = t * 2 * K + K - 16 + 256 * K
        b2 = b0 + K + 16
        i0 = (b0 // 32) % n32
        i1 = ((b2 - 1) // 32) % n32
        s1 = ((i1 + 1) * 32 - b2) & 31
        lo[2 * t] = lo[2 * t + 1] = i1
        hi[2 * t] = hi[2 * t + 1] = i0
        sh[2 * t] = sh[2 * t + 1] = s1
        odd[2 * t + 1] = 1
    return lo, hi, sh, odd


_TABLES = {}


def _get_tables(K, dev):
    if K not in _TABLES:
        lo, hi, sh, od = _tables(K)
        _TABLES[K] = (torch.from_numpy(lo).to(dev), torch.from_numpy(hi).to(dev),
                      torch.from_numpy(sh).to(dev), torch.from_numpy(od).to(dev))
    return _TABLES[K]


@triton.jit
def _decode_tile(tr_ptr, base, lo_ptr, hi_ptr, sh_ptr, od_ptr, ip_ptr, K: tl.constexpr,
                 dtype_x: tl.constexpr):
    pos = tl.arange(0, 256)
    lo_i = tl.load(lo_ptr + pos)
    hi_i = tl.load(hi_ptr + pos)
    sh = tl.load(sh_ptr + pos)
    odd = tl.load(od_ptr + pos)
    lo = tl.load(tr_ptr + base + lo_i).to(tl.uint32, bitcast=True)
    hi = tl.load(tr_ptr + base + hi_i).to(tl.uint32, bitcast=True)
    shf = (32 - sh) & 31
    w1 = tl.where(sh == 0, lo, ((hi << shf) | (lo >> sh)) & 0xFFFFFFFF)
    idx = tl.where(odd == 1, w1 & 0xFFFF, (w1 >> K) & 0xFFFF)
    xx = (idx * 0x83DCD12D) & 0xFFFFFFFF
    s = 0x6400 + ((xx & 0xFF) + ((xx >> 8) & 0xFF) + ((xx >> 16) & 0xFF) + ((xx >> 24) & 0xFF))
    hv = s.to(tl.uint16).to(tl.float16, bitcast=True)
    inv = tl.full((), 0x1EEE, tl.int32).to(tl.uint16).to(tl.float16, bitcast=True)
    bias = tl.full((), 0xC931, tl.int32).to(tl.uint16).to(tl.float16, bitcast=True)
    v = hv.to(tl.float32) * inv.to(tl.float32) + bias.to(tl.float32)      # sequence order
    ip = tl.load(ip_ptr + tl.arange(0, 256))
    return tl.gather(v, ip, 0).reshape(16, 16).to(dtype_x)               # m[c, r]


@triton.jit
def _fused_gemm(x_ptr, tr_ptr, y_ptr, ip_ptr, lo_ptr, hi_ptr, sh_ptr, od_ptr,
                T, IN, OUT, K: tl.constexpr, swap: tl.constexpr, BT: tl.constexpr):
    pid = tl.program_id(0)
    I = IN // 16
    J = OUT // 16
    ar16 = tl.arange(0, 16)
    dtype_x: tl.constexpr = x_ptr.dtype.element_ty

    if swap:
        i_out = pid % I
        t0 = (pid // I) * BT
        offs_t = t0 + tl.arange(0, BT)
        mask = offs_t < T
        acc = tl.zeros((BT, 16), dtype=tl.float32)
        for j in range(0, J):
            tile16 = _decode_tile(tr_ptr, (i_out * J + j) * 8 * K,
                                  lo_ptr, hi_ptr, sh_ptr, od_ptr, ip_ptr, K, dtype_x)
            xt = tl.load(x_ptr + offs_t[:, None] * OUT + j * 16 + ar16[None, :],
                         mask=mask[:, None], other=0.0)
            # dx = dy @ W^T: reduce over the OUTPUT channel (tile column), result = input channel
            acc += tl.dot(xt, tl.trans(tile16))
        tl.store(y_ptr + offs_t[:, None] * IN + i_out * 16 + ar16[None, :], acc, mask=mask[:, None])
    else:
        j_out = pid % J
        t0 = (pid // J) * BT
        offs_t = t0 + tl.arange(0, BT)
        mask = offs_t < T
        acc = tl.zeros((BT, 16), dtype=tl.float32)
        for i in range(0, I):
            tile16 = _decode_tile(tr_ptr, (i * J + j_out) * 8 * K,
                                  lo_ptr, hi_ptr, sh_ptr, od_ptr, ip_ptr, K, dtype_x)
            xt = tl.load(x_ptr + offs_t[:, None] * IN + i * 16 + ar16[None, :],
                         mask=mask[:, None], other=0.0)
            acc += tl.dot(xt, tile16)
        tl.store(y_ptr + offs_t[:, None] * OUT + j_out * 16 + ar16[None, :], acc, mask=mask[:, None])


def _inv_perm(perm):
    ip = torch.empty(256, dtype=torch.int32)
    for i, p in enumerate(perm.tolist()):
        ip[p] = i
    return ip


def fused_matmul(x, trellis, perm, K, transpose=False, block_t=128):
    I, J, _ = trellis.shape
    tr32 = trellis.view(torch.int32)
    T = x.shape[0]
    ip = _inv_perm(perm).to(x.device)
    lo, hi, sh, od = _get_tables(K, x.device)
    n_out = I if transpose else J
    if transpose:
        y = torch.zeros((T, I * 16), dtype=torch.float32, device=x.device)
    else:
        y = torch.zeros((T, J * 16), dtype=torch.float32, device=x.device)
    grid = (triton.cdiv(T, block_t) * n_out,)
    _fused_gemm[grid](x, tr32, y, ip, lo, hi, sh, od, T, I * 16, J * 16, K, transpose, block_t)
    return y


# ---------------------------------------------------------------------------------------------
# differentiable wrapper: y = x @ decode(trellis); backward = dy @ decode(trellis)^T
# ---------------------------------------------------------------------------------------------
_IP_CACHE = {}


def _ip(perm):
    key = int(perm.data_ptr())
    if key not in _IP_CACHE:
        _IP_CACHE[key] = _inv_perm(perm).to(perm.device).contiguous()
    return _IP_CACHE[key]


class _FusedMM(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, tr32, ip, lo, hi, sh, od, K, transpose, T, IN, OUT, BT):
        I, J = IN // 16, OUT // 16
        n_out = I if transpose else J
        y = torch.zeros((T, I * 16 if transpose else J * 16), dtype=torch.float32, device=x.device)
        grid = (triton.cdiv(T, BT) * n_out,)
        _fused_gemm[grid](x, tr32, y, ip, lo, hi, sh, od, T, IN, OUT, K, transpose, BT)
        ctx.save_for_backward(x, tr32, ip, lo, hi, sh, od)
        ctx.cfg = (K, transpose, T, IN, OUT, BT)
        return y

    @staticmethod
    def backward(ctx, dy):
        x, tr32, ip, lo, hi, sh, od = ctx.saved_tensors
        K, transpose, T, IN, OUT, BT = ctx.cfg
        dyc = dy.contiguous()
        dx = _FusedMM.apply(dyc, tr32, ip, lo, hi, sh, od, K, not transpose, T, IN, OUT, BT)
        return dx.to(x.dtype), None, None, None, None, None, None, None, None, None, None, None, None


def fused_mm(x, trellis, perm, K, transpose=False, block_t=128):
    """differentiable x @ decode(trellis) (or @ decode(trellis)^T)."""
    I, J, _ = trellis.shape
    tr32 = trellis.view(torch.int32)
    ip = _ip(perm.to(x.device))
    lo, hi, sh, od = _get_tables(K, x.device)
    return _FusedMM.apply(x, tr32, ip, lo, hi, sh, od, K, transpose,
                          x.shape[0], I * 16, J * 16, block_t)
