# -*- coding: utf-8 -*-
"""Portable FP8 weight-only GEMM/GEMV in Triton (WF8A16).

Format
------
Each weight is one byte: an IEEE-style 8-bit float, E4M3 (1 sign, 4 exponent, 3 mantissa bits, bias 7; the
`torch.float8_e4m3fn` encoding), times one power-of-two scale per output column:

    w[k, n] ~= s[n] * e4m3(q[k, n])            q uint8 (K, N), s fp32 (1, N), s[n] = 2^j

    e4m3(c): sign = c >> 7, e = (c >> 3) & 15, m = c & 7
             e > 0   (-1)^sign * 2^(e-7) * (1 + m/8)          normal, 2^-6 .. 448
             c == 0  0
    The subnormal codes (e == 0, m > 0: m * 2^-9) are never stored: quantize_fp8 rounds such a value to 0 or to
    the smallest normal, 2^-6. That is a weight below 2^-14.8 of its column's largest, moved by at most 2^-15.8
    of it; in exchange the kernel's decode has one select (zero) instead of a second code path per element.
    Every stored byte means what it means in E4M3.

The scale puts the column's largest weight in the top binade (224 .. 448], so the format's range lies below it.
Because the scale is a power of two, quantising is a pure rounding of the mantissa to 3 bits: the relative error
is the same for large and small weights (at most 1/16, 2.6 % rms), and weights that already are FP8 (an FP8
checkpoint) are stored exactly, but for subnormals.

Against the other formats (weight bytes include the scales):

    int8, group 128    1.03 bytes   uniform steps: error relative to the group's largest weight
    fp8                1.00 bytes   logarithmic steps: error relative to each weight
    int6, group 128    0.77 bytes   uniform steps

There are no group scales, so the K loop loads nothing but activations and weight bytes; the column scale is
applied once after the loop.

Kernel
------
One kernel with the two contraction forms of int6_gemm / int8_gemm:
  * USE_DOT=False  broadcast-and-reduce in fp32, for M <= RED_MAX_M (0 on CUDA: never; 4 on ROCm)
  * USE_DOT=True   tl.dot on bf16 tiles (E4M3 -> bf16 is exact), fp32 accumulate, M tiled above TILE_M
The byte is decoded with integer operations and a bit cast: for a normal number the 7 magnitude bits, shifted,
ARE the exponent and mantissa fields of the wider float (plus a constant for the bias).
Split-K: K is cut into SPLIT_K contiguous slices, partial sums go to a fp32 (SPLIT_K, B, M, N) buffer and are
reduced afterwards (deterministic, no atomics).

Only standard tl.* ops: nothing here is vendor specific.
"""

import threading

import torch
import triton
import triton.language as tl

FP8_MAX = 448.0            # largest E4M3 value
_F8 = torch.float8_e4m3fn


# --------------------------------------------------------------------------- #
# quantisation
# --------------------------------------------------------------------------- #
@torch.no_grad()
def quantize_fp8(w):
    """(K, N) or (B, K, N) float (or float8_e4m3fn) -> (q uint8 (.., K, N), scales fp32 (.., 1, N)).

    Runs on w's device. The scale of a column is the smallest power of two that brings its largest weight to
    at most 448; rounding is to the nearest E4M3 value."""
    squeeze = (w.dim() == 2)
    if squeeze:
        w = w.unsqueeze(0)
    B, K, N = w.shape
    q = torch.empty((B, K, N), dtype=torch.uint8, device=w.device)
    sc = torch.empty((B, 1, N), dtype=torch.float32, device=w.device)
    step = max(256, (1 << 24) // K)                      # column chunks: bounded fp32 temporaries
    for b in range(B):
        for n0 in range(0, N, step):
            wf = w[b, :, n0:n0 + step].float()
            amax = wf.abs().amax(dim=0, keepdim=True)                       # (1, n)
            # 2^j >= amax / 448; frexp gives amax / 448 = f * 2^e with f in [0.5, 1), so j = e (j = e - 1 when f = 0.5)
            f, e = torch.frexp(amax / FP8_MAX)
            j = torch.where(f == 0.5, e - 1, e).clamp(-120, 120)
            s = torch.where(amax > 0, torch.ldexp(torch.ones_like(amax), j), torch.ones_like(amax))
            x = wf / s                                                      # a division by 2^j is exact
            c = x.to(_F8).view(torch.uint8)
            # no subnormals: below the smallest normal 2^-6 (code 8) a value goes to it or to 0, whichever is nearer
            ax = x.abs()
            c = torch.where(ax < 2.0 ** -6, torch.where(ax >= 2.0 ** -7, (c & 128) | 8, torch.zeros_like(c)), c)
            q[b, :, n0:n0 + step] = c
            sc[b, :, n0:n0 + step] = s
            del wf, c, x, ax
    q[q == 0x80] = 0                                     # -0 -> +0
    if squeeze:
        q, sc = q[0], sc[0]
    return q.contiguous(), sc.contiguous()


@torch.no_grad()
def dequantize_fp8(q, sc, dtype=torch.float32):
    """Inverse of quantize_fp8: (.., K, N) uint8, (.., 1, N) -> (.., K, N) `dtype`."""
    return (q.view(_F8).to(torch.float32) * sc).to(dtype)


@torch.no_grad()
def quantize_act_fp8(x):
    """Activations (.., K) -> (FP8 codes as float8_e4m3fn (.., K), scale (.., 1) fp32): x ~= scale * e4m3(codes),
    one power-of-two scale per row, the row's largest element in (224, 448]. Standard E4M3, subnormals included."""
    xf = x.float()
    amax = xf.abs().amax(dim=-1, keepdim=True)
    f, e = torch.frexp(amax / FP8_MAX)
    j = torch.where(f == 0.5, e - 1, e).clamp(-120, 120)
    s = torch.where(amax > 0, torch.ldexp(torch.ones_like(amax), j), torch.ones_like(amax))
    return (xf / s).to(_F8), s


# --------------------------------------------------------------------------- #
# kernel
# --------------------------------------------------------------------------- #
def _configs():
    return [triton.Config({"BLOCK_N": bn, "BLOCK_K": bk}, num_warps=w, num_stages=st)
            for bn, bk, w, st in ((128, 64, 4, 2), (256, 64, 8, 2), (256, 32, 4, 2), (512, 16, 8, 2), (256, 16, 4, 2),
                                  (128, 64, 4, 3), (256, 64, 8, 3), (256, 32, 8, 4), (512, 16, 8, 4), (64, 64, 4, 3))]


_RED_MAX_ELEMS = 16384     # live (BLOCK_M, BLOCK_K, BLOCK_N) product of the reduction form


def _prune(configs, named_args, **kwargs):
    use_dot = kwargs.get("USE_DOT", named_args.get("USE_DOT"))
    bm = kwargs.get("BLOCK_M") or named_args.get("BLOCK_M") or 1
    if use_dot:                                          # tl.dot: K tile >= 16, accumulators BM x BN fp32
        keep = [c for c in configs if c.kwargs["BLOCK_N"] <= 256 and c.kwargs["BLOCK_K"] >= 32]
    else:
        keep = [c for c in configs if bm * c.kwargs["BLOCK_K"] * c.kwargs["BLOCK_N"] <= _RED_MAX_ELEMS]
    return keep or [min(configs, key=lambda c: c.kwargs["BLOCK_K"] * c.kwargs["BLOCK_N"])]


@triton.autotune(configs=_configs(), key=["M_KEY", "N", "K", "SPLIT_K", "USE_DOT", "BLOCK_M"],
                 prune_configs_by={"early_config_prune": _prune})
@triton.jit
def _wf8a16(
    A, Q, S, P,
    M, N, K, M_KEY, NUM_M,
    sa_b, sa_m, sa_k,
    sq_b, sq_k, sq_n,
    ss_b, ss_n,
    sp_s, sp_b, sp_m, sp_n,
    SPLIT_K: tl.constexpr, USE_DOT: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    """P[s, b] = A[b, :, Ks] @ e4m3(Q[b, Ks, :]) * S[b] for K slice s (fp32, or the output dtype when SPLIT_K == 1)."""
    pid_n = tl.program_id(0)
    pid_s = tl.program_id(1)
    pid_bm = tl.program_id(2)                 # batch x M tiles
    pid_b = pid_bm // NUM_M
    pid_m = pid_bm % NUM_M
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    m_mask = offs_m < M
    n_mask = offs_n < N
    kper = K // SPLIT_K
    k0 = pid_s * kper
    k1 = k0 + kper
    a_ptr = A + pid_b * sa_b + offs_m[:, None] * sa_m + (k0 + offs_k)[None, :] * sa_k
    q_ptr = Q + pid_b * sq_b + (k0 + offs_k)[:, None] * sq_k + offs_n[None, :] * sq_n
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for kk in range(0, kper, BLOCK_K):
        k_mask = (k0 + kk + offs_k) < k1
        c = tl.load(q_ptr, mask=k_mask[:, None] & n_mask[None, :], other=0).to(tl.int32)
        em = c & 127                                           # exponent | mantissa
        # normal: fp32 exponent field = e + 120, mantissa = m << 20, i.e. (em << 20) + (120 << 23); zero stays zero
        # (no subnormal codes are stored, see the module docstring). Measured: 5 % faster than the full decode at
        # M >= 64, and building bf16 bits in int16 directly was no faster than this
        bits = tl.where(em == 0, 0, (em << 20) + 1006632960) | ((c & 128) << 24)
        w = bits.to(tl.float32, bitcast=True)
        if USE_DOT:
            a = tl.load(a_ptr, mask=m_mask[:, None] & k_mask[None, :], other=0.0)
            acc = tl.dot(a, w.to(a.dtype), acc, out_dtype=tl.float32)      # E4M3 -> bf16 is exact
        else:
            a = tl.load(a_ptr, mask=m_mask[:, None] & k_mask[None, :], other=0.0).to(tl.float32)
            acc += tl.sum(a[:, :, None] * w[None, :, :], axis=1)
        a_ptr += BLOCK_K * sa_k
        q_ptr += BLOCK_K * sq_k
    acc *= tl.load(S + pid_b * ss_b + offs_n * ss_n, mask=n_mask, other=0.0)[None, :]
    p_ptr = P + pid_s * sp_s + pid_b * sp_b + offs_m[:, None] * sp_m + offs_n[None, :] * sp_n
    tl.store(p_ptr, acc.to(P.dtype.element_ty), mask=m_mask[:, None] & n_mask[None, :])


# --------------------------------------------------------------------------- #
# dispatch
# --------------------------------------------------------------------------- #
# Largest M of the reduction form (0 = always tl.dot). CUDA: 0 (measured on an RTX 5080, C = 4096, M = 1: the
# dot form 0.088 ms against 0.100 on the FFN matrices, 0.315 against 0.396 on the head, although 15 of its 16
# rows are padding). ROCm: 4, the threshold measured for the int6 kernel there (tl.dot is slow on Radeon for
# small M); not measured for this kernel. RWKV_FP8_RED_MAX_M overrides.
_red = __import__("os").environ.get("RWKV_FP8_RED_MAX_M")
RED_MAX_M = int(_red) if _red not in (None, "") else (4 if getattr(torch.version, "hip", None) else 0)
DOT_MIN_M = 16
TILE_M = 64               # M tile of the dot form above this
_LAUNCH_LOCK = threading.Lock()
_SM = {}


def _sm_count(dev):
    i = dev.index if dev.index is not None else torch.cuda.current_device()
    if i not in _SM:
        _SM[i] = torch.cuda.get_device_properties(i).multi_processor_count
    return _SM[i]


def plan_fp8(M, N, K, n_batch, device=None):
    """(split_k, use_dot) for one shape (see int8_gemm.choose_split_k for why this is a formula and not a timing
    made at run time). Splitting K gives a narrow N enough programs to fill the device; its price is the fp32
    partial-sum buffer (split_k x M x N written and read back). From a sweep on an RTX 5080 over the 8B cxa07X
    shapes (4096 x 28672, 14336 x 4096, 4096 x 4096, 2 x 4096 x 1024, 4096 x 196608), M = 1 .. 128:
      M <= 16 (weight-bandwidth bound)   about 0.75 programs per SM are enough: 1 / 4 / 4 / 8 / 1
      M  > 16 (compute bound)            about 2.5 per SM balance the load better, but the buffer grows with M:
                                         split_k <= K / (16 M), and at most 8"""
    use_dot = M > RED_MAX_M
    sm = _sm_count(device if device is not None else torch.device("cuda"))
    blocks = n_batch * -(-N // 256)
    want, cap = (0.75 * sm, 32) if M <= 16 else (2.5 * sm, min(8, K // (16 * M)))
    sk = 1
    while blocks * sk < want and sk * 2 <= cap and K % (sk * 2) == 0 and K // (sk * 2) >= 128:
        sk *= 2
    return sk, use_dot


def _impl(a, q, s, split_k, use_dot, launch_wrap=None):
    batched = (a.dim() == 3)
    A = a if batched else a.unsqueeze(0)
    Q = q if q.dim() == 3 else q.unsqueeze(0)
    S = s if s.dim() == 3 else s.unsqueeze(0)
    B, M, K = A.shape
    Bq, Kq, N = Q.shape
    if Kq != K:
        raise ValueError(f"K mismatch: a has {K}, fp8 weight has {Kq}")
    if Bq != B and Bq != 1:
        raise ValueError(f"batch mismatch: a has {B}, fp8 weight has {Bq}")
    if K % split_k:
        raise ValueError(f"split_k={split_k} must divide K={K}")
    if A.stride(2) != 1:
        A = A.contiguous()
    m_key = min(triton.next_power_of_2(M), 2 * TILE_M)
    # M tiles of the dot form: one tile up to TILE_M rows; above, TILE_M-row tiles (every tile streams the whole
    # weight again, and tiles wider than 64 rows measured slower: register pressure). 65..96 rows take 32-row
    # tiles: three of them, against two 64-row tiles of which the second is mostly padding (0.34 vs 0.38 ms on the
    # 8B model's 4096 x 28672 matrix)
    tile = TILE_M // 2 if TILE_M < M <= TILE_M + TILE_M // 2 else TILE_M
    block_m = (max(DOT_MIN_M, m_key) if M <= TILE_M else tile) if use_dot else m_key
    num_m = triton.cdiv(M, block_m)
    sb = (lambda t: t.stride(0) if Bq == B else 0)
    if split_k > 1:
        P = torch.empty((split_k, B, M, N), device=a.device, dtype=torch.float32)
    else:
        P = torch.empty((1, B, M, N), device=a.device, dtype=a.dtype)
    kern = launch_wrap(_wf8a16) if launch_wrap is not None else _wf8a16
    kern[lambda meta: (triton.cdiv(N, meta["BLOCK_N"]), split_k, B * num_m)](
        A, Q, S, P, M, N, K, m_key, num_m,
        A.stride(0), A.stride(1), A.stride(2),
        sb(Q), Q.stride(1), Q.stride(2),
        sb(S), S.stride(2),
        P.stride(0), P.stride(1), P.stride(2), P.stride(3),
        SPLIT_K=split_k, USE_DOT=use_dot, BLOCK_M=block_m)
    C = P.sum(0).to(a.dtype) if split_k > 1 else P[0]
    return C if batched else C[0]


def _autotune_load():
    from .int8_gemm import _autotune_load as f
    f()


def fp8_matmul(a, q, s, split_k=None, use_dot=None):
    """a (M, K) | (B, M, K) @ dequant(fp8 weight (K, N) | (B, K, N)) -> a.dtype.
    Eager entry point (tests, benches); the model uses fp8_matmul_op."""
    _autotune_load()
    B = a.shape[0] if a.dim() == 3 else 1
    M, K, N = a.shape[-2], a.shape[-1], q.shape[-1]
    if split_k is None or use_dot is None:
        sk, ud = plan_fp8(M, N, K, B, a.device)
        split_k = sk if split_k is None else split_k
        use_dot = ud if use_dot is None else use_dot
    with _LAUNCH_LOCK, torch.cuda.device(a.device):
        return _impl(a, q, s, split_k, use_dot)


try:
    from torch.library import triton_op, wrap_triton
    _HAS_TRITON_OP = True
except ImportError:                                   # pragma: no cover
    _HAS_TRITON_OP = False

if _HAS_TRITON_OP:
    @triton_op("rwkv_next::fp8_matmul", mutates_args={})
    def fp8_matmul_op(a: torch.Tensor, q: torch.Tensor, s: torch.Tensor, split_k: int, use_dot: bool) -> torch.Tensor:
        """Functional op for torch.compile / CUDA graphs (see int8_gemm.int8_matmul_op).
        The plan (split_k, use_dot) comes from plan_fp8, resolved by the caller."""
        _autotune_load()
        with _LAUNCH_LOCK, torch.cuda.device(a.device):
            return _impl(a, q, s, split_k, use_dot, launch_wrap=wrap_triton)
else:                                                 # pragma: no cover
    def fp8_matmul_op(a, q, s, split_k, use_dot):
        return fp8_matmul(a, q, s, split_k, use_dot)
