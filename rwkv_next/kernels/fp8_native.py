# -*- coding: utf-8 -*-
"""Native FP8 GEMM: cuBLASLt's E4M3 x E4M3 tensor-core kernels (CUDA 12.x / 13.x, GPUs with FP8 tensor cores).

fp8_gemm.py keeps the weight in FP8 but multiplies in bf16: the bytes are decoded in registers and contracted
with tl.dot. That is the right kernel while a step is weight-bandwidth bound (few rows). With many rows the step
is compute bound, and there the GPU's own FP8 matrix multiply is several times faster. Measured on an RTX 5080,
4096 x 28672 weight, ms per call (rows M):

    M              16      64     128     256     512    1024
    fp8_gemm     0.139   0.196   0.357   0.648   1.284   2.485
    cuBLASLt     0.135   0.177   0.291   0.352   0.558   0.598       (402 TFLOPS at M = 1024)

The native kernels take BOTH operands in FP8, so the activations are quantised too, per call:

    x[m, :] ~= s[m] * e4m3(c[m, :])        one power-of-two scale per row (fp8_gemm.quantize_act_fp8)

With `terms = 2` the rounding error of that is quantised again and sent through the same GEMM as M more rows,
x ~= s e4m3(c1) + (s / 16) e4m3(c2). A bf16 value has 8 significant bits and each term holds 4, so the two terms
hold a bf16 activation exactly (but for elements below 2^-14 of their row's largest), and the result is the
weight-only FP8 one to within bf16 rounding, for a GEMM of 2 M rows. Measured on llm-jp-4.1-8b cxa07X, 8 x 1024
tokens against bf16: weights only KL 0.0145 / top-1 93.6 %; activations with 1 term KL 0.0229 / 91.0 %; with
2 terms KL 0.0145 / 93.4 %.

The weight buffer is the one fp8_gemm uses: (K, N) uint8, row-major, with the (1, N) power-of-two column scales.
Read column-major that buffer is the N x K matrix W^T, the activations (M, K) are the K x M matrix X^T and the
output (M, N) is N x M, so the call is the plain product  C^T = W^T X^T  with no transposition flags.

cuBLASLt is called through ctypes on the library PyTorch has already loaded, on PyTorch's current stream, so the
calls are captured into CUDA graphs like any other kernel launch.
"""

from __future__ import annotations

import ctypes
import os
import threading

import torch
import triton
import triton.language as tl

_F8 = torch.float8_e4m3fn
_P, _I, _U64 = ctypes.c_void_p, ctypes.c_int, ctypes.c_uint64
_R32F, _R16BF, _E4M3 = 0, 14, 28           # cudaDataType
_COMPUTE_32F = 68                          # cublasComputeType_t
_DESC_FAST_ACCUM = 25                      # cublasLtMatmulDescAttributes_t
_PREF_MAX_WORKSPACE = 1
_N_ALGOS = 8                               # heuristic candidates timed per shape


class _Heur(ctypes.Structure):             # cublasLtMatmulHeuristicResult_t
    _fields_ = [("algo", _U64 * 8), ("ws", ctypes.c_size_t), ("state", _I), ("waves", ctypes.c_float), ("res", _I * 4)]


_lock = threading.Lock()
_lib = None
_handles = {}        # device index -> cublasLtHandle_t
_plans = {}          # (device index, N, K, M) -> (desc, A, B, C, _Heur)
_work = {}           # device index -> uint8 workspace tensor
_ok = {}             # device index -> bool
_one, _zero = ctypes.c_float(1.0), ctypes.c_float(0.0)
WORKSPACE = 32 << 20


def _load():
    global _lib
    if _lib is None:
        err = None
        for name in ("libcublasLt.so.13", "libcublasLt.so.12", "libcublasLt.so"):
            try:
                _lib = ctypes.CDLL(name)
                break
            except OSError as e:
                err = e
        if _lib is None:
            raise OSError(f"cuBLASLt not found ({err})")
    return _lib


def _handle(i):
    h = _handles.get(i)
    if h is None:
        h = _P()
        if _load().cublasLtCreate(ctypes.byref(h)) != 0:
            raise RuntimeError("cublasLtCreate failed")
        _handles[i] = h
    return h


def _candidates(i, N, K, M):
    """cuBLASLt's own ranking of algorithms for C (N x M) = A (N x K) * B (K x M), E4M3 x E4M3 -> bf16."""
    lt, h = _load(), _handle(i)
    desc = _P()
    if lt.cublasLtMatmulDescCreate(ctypes.byref(desc), _COMPUTE_32F, _R32F) != 0:
        return None
    fast = ctypes.c_int8(1)                # no periodic promotion of partial sums: the output is bf16 anyway
    lt.cublasLtMatmulDescSetAttribute(desc, _DESC_FAST_ACCUM, ctypes.byref(fast), 1)

    def lay(t, r, c, ld):
        l = _P()
        if lt.cublasLtMatrixLayoutCreate(ctypes.byref(l), t, _U64(r), _U64(c), ctypes.c_int64(ld)) != 0:
            raise RuntimeError("cublasLtMatrixLayoutCreate failed")
        return l
    A, B, C = lay(_E4M3, N, K, N), lay(_E4M3, K, M, K), lay(_R16BF, N, M, N)
    pref = _P()
    lt.cublasLtMatmulPreferenceCreate(ctypes.byref(pref))
    w = _U64(WORKSPACE)
    lt.cublasLtMatmulPreferenceSetAttribute(pref, _PREF_MAX_WORKSPACE, ctypes.byref(w), 8)
    res = (_Heur * _N_ALGOS)()
    n = _I(0)
    st = lt.cublasLtMatmulAlgoGetHeuristic(h, desc, A, B, C, C, pref, _N_ALGOS, res, ctypes.byref(n))
    lt.cublasLtMatmulPreferenceDestroy(pref)
    good = [res[j] for j in range(n.value) if res[j].state == 0] if st == 0 else []
    return (desc, A, B, C, good) if good else None


def available(device=None):
    """True when this GPU and cuBLASLt have E4M3 x E4M3 -> bf16 kernels."""
    i = torch.device(device if device is not None else "cuda").index
    i = torch.cuda.current_device() if i is None else i
    if i not in _ok:
        with _lock:
            try:
                with torch.cuda.device(i):
                    torch.zeros(1, device=f"cuda:{i}")           # the CUDA context
                    _ok[i] = _candidates(i, 256, 256, 16) is not None
            except Exception:
                _ok[i] = False
    return _ok[i]


def _launch(i, plan, a_ptr, b_ptr, c_ptr, heur=None):
    desc, A, B, C, res = plan
    r = heur if heur is not None else res
    ws = _work.get(i)
    if r.ws and (ws is None or ws.numel() < r.ws):
        ws = _work[i] = torch.empty(max(int(r.ws), 1 << 20), dtype=torch.uint8, device=f"cuda:{i}")
    st = _load().cublasLtMatmul(_handle(i), desc, ctypes.byref(_one), _P(a_ptr), A, _P(b_ptr), B, ctypes.byref(_zero),
                                _P(c_ptr), C, _P(c_ptr), C, ctypes.byref(r.algo), _P(ws.data_ptr() if r.ws else 0),
                                ctypes.c_size_t(r.ws), _P(torch.cuda.current_stream(i).cuda_stream))
    if st != 0:
        raise RuntimeError(f"cublasLtMatmul failed with status {st}")


def _plan(i, N, K, M, q, x, c):
    """The algorithm for one shape. cuBLASLt returns its candidates ranked by a model; the first is not always
    the fastest (4096 x 28672 at 32 rows: 0.27 ms where its neighbours take 0.13), so they are timed once on the
    call's own buffers. Not while a CUDA graph is being captured (no syncs there): then the first is taken."""
    key = (i, N, K, M)
    p = _plans.get(key)
    if p is not None:
        return p
    cand = _candidates(i, N, K, M)
    if cand is None:
        raise RuntimeError(f"cuBLASLt has no FP8 kernel for N={N} K={K} M={M}")
    desc, A, B, C, good = cand
    best = good[0]
    if len(good) > 1 and not torch.cuda.is_current_stream_capturing():
        import time
        times = []
        for g in good:
            try:
                _launch(i, (desc, A, B, C, g), q.data_ptr(), x.data_ptr(), c.data_ptr())
                torch.cuda.synchronize(i)
                t0 = time.perf_counter()
                for _ in range(3):
                    _launch(i, (desc, A, B, C, g), q.data_ptr(), x.data_ptr(), c.data_ptr())
                torch.cuda.synchronize(i)
                times.append(time.perf_counter() - t0)
            except RuntimeError:
                times.append(float("inf"))
        best = good[min(range(len(good)), key=times.__getitem__)]
    p = _plans[key] = (desc, A, B, C, best)
    return p


def gemm(x8, q):
    """x8 (M, K) float8_e4m3fn or uint8 codes, q (K, N) uint8 codes -> e4m3(x8) @ e4m3(q) as (M, N) bf16."""
    M, K = x8.shape
    N = q.shape[1]
    if q.shape[0] != K:
        raise ValueError(f"K mismatch: activations have {K}, the weight has {q.shape[0]}")
    x8, q = x8.contiguous(), q.contiguous()
    i = q.device.index
    c = torch.empty(M, N, dtype=torch.bfloat16, device=q.device)
    with _lock, torch.cuda.device(i):
        _launch(i, _plan(i, N, K, M, q, x8, c), q.data_ptr(), x8.data_ptr(), c.data_ptr())
    return c


# ---- activations -> FP8, and the GEMM's rows -> the result: one elementwise pass each --------------------- #
@triton.jit
def _encode(X, INV, C, M, K, sx_m, sc_m, TERMS: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_K: tl.constexpr):
    """C[m] = e4m3(X[m] * INV[m]); with TERMS == 2 also C[M + m] = e4m3(16 * (X[m] * INV[m] - value of C[m])).
    INV[m] is a power of two that brings row m's largest element into (224, 448]. Round to nearest (ties away
    from zero), standard E4M3 with subnormals."""
    offs_m = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_k = tl.program_id(1) * BLOCK_K + tl.arange(0, BLOCK_K)
    mask = (offs_m < M)[:, None] & (offs_k < K)[None, :]
    inv = tl.load(INV + offs_m, mask=offs_m < M, other=0.0)
    y = tl.load(X + offs_m[:, None] * sx_m + offs_k[None, :], mask=mask, other=0.0).to(tl.float32) * inv[:, None]
    ay = tl.abs(y)
    # normal: the fp32 exponent and top 3 mantissa bits, rounded (+ half of the 20 dropped bits; a carry runs
    # into the exponent by itself), minus the bias difference 120 << 3. Below 2^-6: m = round(|y| * 2^9), 0 .. 8
    em = ((ay.to(tl.int32, bitcast=True) + 524288) >> 20) - 960
    em = tl.where(ay < 0.015625, (ay * 512.0 + 0.5).to(tl.int32), tl.minimum(em, 126))
    code = em | tl.where(y < 0, 128, 0)
    tl.store(C + offs_m[:, None] * sc_m + offs_k[None, :], code.to(tl.uint8), mask=mask)
    if TERMS == 2:
        # the value just stored, exactly; the residual is at most half a step of the top binade (16), so 16 x it
        # fits the format: the second term's scale is the first's / 16, with no second pass for a maximum
        val = tl.where(em < 8, em.to(tl.float32) * 0.001953125, ((em << 20) + 1006632960).to(tl.float32, bitcast=True))
        r = (ay - val) * 16.0
        ar = tl.abs(r)
        em2 = ((ar.to(tl.int32, bitcast=True) + 524288) >> 20) - 960
        em2 = tl.where(ar < 0.015625, (ar * 512.0 + 0.5).to(tl.int32), tl.minimum(em2, 126))
        code2 = em2 | tl.where((r < 0) != (y < 0), 128, 0)
        tl.store(C + (offs_m + M)[:, None] * sc_m + offs_k[None, :], code2.to(tl.uint8), mask=mask)


@triton.jit
def _combine(O, S1, SC, OUT, M, N, so_m, sout_m, TERMS: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    """OUT[m, n] = (O[m, n] (+ O[M + m, n] / 16)) * S1[m] * SC[n]: the terms' rows summed, row and column scales"""
    offs_m = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = (offs_m < M)[:, None] & (offs_n < N)[None, :]
    o = tl.load(O + offs_m[:, None] * so_m + offs_n[None, :], mask=mask, other=0.0).to(tl.float32)
    if TERMS == 2:
        o += tl.load(O + (offs_m + M)[:, None] * so_m + offs_n[None, :], mask=mask, other=0.0).to(tl.float32) * 0.0625
    s1 = tl.load(S1 + offs_m, mask=offs_m < M, other=0.0)
    sc = tl.load(SC + offs_n, mask=offs_n < N, other=0.0)
    tl.store(OUT + offs_m[:, None] * sout_m + offs_n[None, :], (o * s1[:, None] * sc[None, :]).to(OUT.dtype.element_ty), mask=mask)


def encode_act(x, terms=2):
    """x (M, K) bf16 -> (codes uint8 (terms * M, K), row scales fp32 (M,)): x ~= scale * (e4m3(c1) + e4m3(c2) / 16)"""
    M, K = x.shape
    x = x.contiguous()
    amax = x.abs().amax(dim=-1).float()
    f, e = torch.frexp(amax / 448.0)                       # scale 2^j >= amax / 448
    j = torch.where(f == 0.5, e - 1, e).clamp(-100, 100)
    j = torch.where(amax > 0, j, torch.zeros_like(j))
    one = torch.ones_like(amax)
    scale, inv = torch.ldexp(one, j), torch.ldexp(one, -j)
    c = torch.empty(terms * M, K, dtype=torch.uint8, device=x.device)
    bm = 1 if M < 16 else 4
    _encode[(triton.cdiv(M, bm), triton.cdiv(K, 1024))](x, inv, c, M, K, x.stride(0), c.stride(0), TERMS=terms, BLOCK_M=bm,
                                                        BLOCK_K=1024, num_warps=4)
    return c, scale


def supported(device, N, K, M):
    """whether cuBLASLt has an FP8 kernel for this shape (it has none for some odd sizes, e.g. N = 333, K = 1000)"""
    i = torch.device(device).index
    key = (i, N, K, M)
    if key not in _plans and ("no",) + key not in _plans:
        with _lock, torch.cuda.device(i):
            if _candidates(i, N, K, M) is None:
                _plans[("no",) + key] = True
    return ("no",) + key not in _plans


def _matmul2d(x, q, s, terms):
    M = x.shape[0]
    N = q.shape[1]
    if not supported(x.device, N, q.shape[0], terms * M):
        from .fp8_gemm import fp8_matmul
        return fp8_matmul(x, q, s)                                   # the bf16-arithmetic kernel
    with torch.cuda.device(x.device):
        c, s1 = encode_act(x, terms)
        o = gemm(c, q)                                               # (terms * M, N) bf16: one GEMM for both terms
        out = torch.empty(M, N, dtype=torch.bfloat16, device=x.device)
        bm = 1 if M < 16 else 4
        _combine[(triton.cdiv(M, bm), triton.cdiv(N, 1024))](o, s1, s.reshape(-1).contiguous(), out, M, N, o.stride(0), out.stride(0),
                                                             TERMS=terms, BLOCK_M=bm, BLOCK_N=1024, num_warps=4)
    return out


def fp8_native_matmul(x, q, s, terms=2):
    """x (M, K) | (B, M, K) bf16 @ dequant(fp8 weight q (K, N) | (B, K, N), column scales s) -> bf16.
    The activations are quantised to FP8 per row, in `terms` terms (see the module docstring)."""
    if x.dim() == 2:
        return _matmul2d(x, q if q.dim() == 2 else q[0], s if s.dim() == 2 else s[0], terms)
    if q.dim() == 2:
        B, M, K = x.shape
        return _matmul2d(x.reshape(B * M, K), q, s, terms).view(B, M, -1)
    return torch.stack([_matmul2d(x[b], q[b], s[b], terms) for b in range(x.shape[0])])


try:
    from torch.library import custom_op

    @custom_op("rwkv_next::fp8_native_matmul", mutates_args=())
    def fp8_native_op(x: torch.Tensor, q: torch.Tensor, s: torch.Tensor, terms: int) -> torch.Tensor:
        return fp8_native_matmul(x, q, s, terms)

    @fp8_native_op.register_fake
    def _(x, q, s, terms):
        return x.new_empty(*x.shape[:-1], q.shape[-1])
except ImportError:                                   # pragma: no cover
    fp8_native_op = fp8_native_matmul


# ---- when the model uses it ------------------------------------------------------------------------------- #
def settings():
    """(min_rows, terms) from RWKV_FP8_NATIVE / RWKV_FP8_ACT_TERMS (the engine sets both from its settings).
    RWKV_FP8_NATIVE: 'auto' (default), 'off', or the smallest row count that takes the native path.
    RWKV_FP8_ACT_TERMS: 2 (default) or 1.
    auto = the measured break-even on an RTX 5080 with the 8B cxa07X: above 64 rows with 2 terms (decode step at
    64 rows 20.4 ms against 21.6 native; above 64 rows the bf16-arithmetic kernel needs a second M tile and a step
    of 96 or 112 rows takes 35.5 ms, against 28.8 native at 128), from 64 rows with 1 term. Below it the kernel of
    fp8_gemm.py is used."""
    terms = 1 if str(os.environ.get("RWKV_FP8_ACT_TERMS") or "2").strip() == "1" else 2
    v = str(os.environ.get("RWKV_FP8_NATIVE") or "auto").strip().lower()
    if v in ("off", "0", "no", "false", "none"):
        return None, terms
    if v in ("auto", "on", "yes", "true", ""):
        return (64 if terms == 1 else 65), terms
    return max(1, int(v)), terms
