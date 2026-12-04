# -*- coding: utf-8 -*-
"""RWKV-7 WKV recurrence (forward only), Triton. Replaces rwkvfla's fused_recurrent_dplr_delta_rule.

Per head the state S (K x V, fp32) evolves as

    S_t = diag(d_t) S_{t-1} + b_t (a_t^T S_{t-1}) + k_t v_t^T          d_t = exp(-exp(w_t))
    o_t = S_t^T r_t

with the RWKV-7 operands a = -kk, b = kk * a_gate. One program owns one (sequence, head, BV-column block)
and keeps its K x BV slice of the state in registers for the whole sequence.

Differences from the rwkvfla kernel it replaces (same math):
  * the decay is taken RAW (w, the log-log decay) and exp(-exp(w)) is computed in fp32 in the kernel; the old
    path computed gk = -exp(w) outside and rounded it to bf16 before the kernel exponentiated it again
  * N_KEEP (rollback of a speculative verify): row b runs only its first n[b] steps, so dropped draft steps
    need no masking pass and no stacked copies; the state can be written back in place (h0 == ht)
  * STORE_O / STORE_HT switch the output and the final state off (rollback needs no o, verify no state)
  * varlen (cu_seqlens) packed prefill with a per-sequence initial state, as before

Layouts: r, w, k, v, a, b (B, T, H*K) contiguous (bf16); h0 / ht (N, H, K, V) fp32 or bf16 (the recurrence
itself always runs in fp32 registers; the dtype is only how the state is stored between calls); o like v.
Portable: standard tl.* only.

Adapted from flash-linear-attention / rwkvfla (MIT, Copyright (c) 2023-2025 Songlin Yang, Yu Zhang).
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


def _configs():
    return [triton.Config({"BV": bv}, num_warps=w, num_stages=s)
            for bv in (16, 32, 64) for w in (1, 2, 4) for s in (1, 2)]


@triton.jit(do_not_specialize=["T"])
def _wkv7_raw(r, w, k, v, a, b, o, h0, ht, cu, nkeep, T,
              H: tl.constexpr, K: tl.constexpr, V: tl.constexpr, BK: tl.constexpr, BV: tl.constexpr,
              IS_VARLEN: tl.constexpr, HAS_H0: tl.constexpr, STORE_HT: tl.constexpr, STORE_O: tl.constexpr,
              HAS_N: tl.constexpr):
    i_v = tl.program_id(0).to(tl.int64)
    i_nh = tl.program_id(1).to(tl.int64)
    i_n, i_h = i_nh // H, i_nh % H
    if IS_VARLEN:
        bos = tl.load(cu + i_n).to(tl.int64)
        eos = tl.load(cu + i_n + 1).to(tl.int64)
        L = eos - bos
    else:
        bos = i_n * T
        L = T
    if HAS_N:
        L = tl.minimum(L, tl.load(nkeep + i_n).to(tl.int64))
    o_k = tl.arange(0, BK)
    o_v = i_v * BV + tl.arange(0, BV)
    mk = o_k < K
    mv = o_v < V
    mh = mk[:, None] & mv[None, :]
    base_k = bos * H * K + i_h * K + o_k
    base_v = bos * H * V + i_h * V + o_v
    S = tl.zeros([BK, BV], dtype=tl.float32)
    if HAS_H0:
        S += tl.load(h0 + i_nh * K * V + o_k[:, None] * V + o_v[None, :], mask=mh, other=0).to(tl.float32)
    for t in range(0, L):
        ok = base_k + t * H * K
        ov = base_v + t * H * V
        rr = tl.load(r + ok, mask=mk, other=0).to(tl.float32)
        ww = tl.load(w + ok, mask=mk, other=0).to(tl.float32)
        kk = tl.load(k + ok, mask=mk, other=0).to(tl.float32)
        aa = tl.load(a + ok, mask=mk, other=0).to(tl.float32)
        bb = tl.load(b + ok, mask=mk, other=0).to(tl.float32)
        vv = tl.load(v + ov, mask=mv, other=0).to(tl.float32)
        d = tl.exp(-tl.exp(ww))
        S = d[:, None] * S + bb[:, None] * tl.sum(aa[:, None] * S, 0)[None, :] + kk[:, None] * vv[None, :]
        if STORE_O:
            tl.store(o + ov, tl.sum(S * rr[:, None], 0).to(o.dtype.element_ty), mask=mv)
    if STORE_HT:
        tl.store(ht + i_nh * K * V + o_k[:, None] * V + o_v[None, :], S.to(ht.dtype.element_ty), mask=mh)


# Autotuned entry for the normal calls. The in-place replay (h0 IS ht) must NOT go through the autotuner: it
# benchmarks every config on the real arguments, i.e. it would advance the state once per candidate. It uses a
# fixed config instead (it is a tiny call: T <= K_max+1 steps).
_wkv7_fwd = triton.autotune(configs=_configs(), key=["K", "V", "STORE_O", "STORE_HT", "HAS_N", "IS_VARLEN"])(_wkv7_raw)
REPLAY_BV, REPLAY_WARPS = 32, 2
# The in-place decode step (wkv7_step: T = 1, state read and written once per token). Fixed for the same reason.
STEP_BV = int(__import__("os").environ.get("RWKV_WKV_STEP_BV") or 32)
STEP_WARPS = int(__import__("os").environ.get("RWKV_WKV_STEP_WARPS") or 2)


def _launch(r, w, k, v, a, b, h0, ht, cu, nkeep, store_o, H, K, launch_wrap=None):
    B, T, _ = r.shape
    V = K
    N = B if cu is None else cu.numel() - 1
    o = torch.empty_like(v) if store_o else v                    # o unused (never written) when not stored
    args = (r, w, k, v, a, b, o, h0 if h0 is not None else r, ht if ht is not None else r,
            cu if cu is not None else r, nkeep if nkeep is not None else r, T)
    kw = dict(H=H, K=K, V=V, BK=triton.next_power_of_2(K), IS_VARLEN=cu is not None, HAS_H0=h0 is not None,
              STORE_HT=ht is not None, STORE_O=store_o, HAS_N=nkeep is not None)
    if h0 is not None and h0 is ht:                               # in place: fixed config, no autotune
        kern = launch_wrap(_wkv7_raw) if launch_wrap is not None else _wkv7_raw
        bv, warps = (STEP_BV, STEP_WARPS) if store_o else (REPLAY_BV, REPLAY_WARPS)
        kern[(triton.cdiv(V, bv), N * H)](*args, BV=bv, num_warps=warps, **kw)
    else:
        kern = launch_wrap(_wkv7_fwd) if launch_wrap is not None else _wkv7_fwd
        kern[lambda meta: (triton.cdiv(V, meta["BV"]), N * H)](*args, **kw)
    return o


try:
    from torch.library import triton_op, wrap_triton
    _HAS_TRITON_OP = True
except ImportError:                                               # pragma: no cover
    _HAS_TRITON_OP = False

if _HAS_TRITON_OP:
    @triton_op("rwkv_next::wkv7_fwd", mutates_args={})
    def _wkv7_op(r: torch.Tensor, w: torch.Tensor, k: torch.Tensor, v: torch.Tensor, a: torch.Tensor, b: torch.Tensor,
                 h0: torch.Tensor, H: int, K: int, final: bool) -> tuple[torch.Tensor, torch.Tensor]:
        """Functional form for torch.compile (o and the final state are fresh outputs). h0 may be empty (0 rows)."""
        B = r.shape[0]
        # the new state has the incoming state's dtype (fp32, or bf16 when the pool stores it so)
        ht = torch.empty(B, H, K, K, device=r.device, dtype=h0.dtype if h0.numel() else torch.float32) if final else r.new_empty(0)
        with torch.cuda.device(r.device):
            o = _launch(r, w, k, v, a, b, h0 if h0.numel() else None, ht if final else None, None, None, True, H, K,
                        launch_wrap=wrap_triton)
        return o, ht

    @triton_op("rwkv_next::wkv7_step", mutates_args={"state"})
    def _wkv7_step_op(r: torch.Tensor, w: torch.Tensor, k: torch.Tensor, v: torch.Tensor, a: torch.Tensor, b: torch.Tensor,
                      state: torch.Tensor, H: int, K: int) -> torch.Tensor:
        """In-place form for the decode step: `state` (B, H, K, K) fp32 is advanced where it lives."""
        with torch.cuda.device(r.device):
            return _launch(r, w, k, v, a, b, state, state, None, None, True, H, K, launch_wrap=wrap_triton)


def wkv7_step(r, w, k, v, a, b, state, H, K):
    """o = recurrence over (B, T, H*K) inputs, `state` (B, H, K, K) fp32 advanced IN PLACE (a contiguous tensor
    or view, e.g. a slice of the slot pool). The decode step uses this: at large batch sizes the state is the
    larger part of the memory traffic (the 8B cxa07X reads and writes 67 MB per row and token), and a
    functional update pays for it twice, once in the kernel and once copying the new state into the pool."""
    r, w, k, v, a, b = (t.contiguous() for t in (r, w, k, v, a, b))
    if not state.is_contiguous():
        raise ValueError("wkv7_step needs a contiguous state")
    if _HAS_TRITON_OP:
        return _wkv7_step_op(r, w, k, v, a, b, state, H, K)
    with torch.cuda.device(r.device):
        return _launch(r, w, k, v, a, b, state, state, None, None, True, H, K)


# --------------------------------------------------------------------------- #
# delta log: the state is not rewritten every token
# --------------------------------------------------------------------------- #
# With S_j = M_j S_{j-1} + k_j v_j^T,  M_j = diag(d_j) + b_j a_j^T,  the output of token t is
#
#     o_t = S_t^T r_t = S_0^T x_0 + sum_j (k_j . x_j) v_j,      x_t = r_t,   x_{j-1} = M_j^T x_j = d_j x_j + a_j (b_j . x_j)
#
# so it needs the state S_0 of some tokens ago (read only) and the (w, k, v, a, b) of the tokens since: the "log".
# The chain over the log is a few K-vector operations per entry; the state is read once per token and written only
# when a row's log is full and is merged into it (_wkv7_merge: the plain recurrence over the log, in place).
# A decode step then moves the state through memory about 1 + 2 / LOG times instead of twice, and the rollback of
# a speculative verify is a change of the row's log length. The idea is the DeltaLog of BlinkDL's Albatross
# (faster3a_2607/cuda/rwkv7_wkv_deltalog_v3a.cu); this kernel also takes T > 1 new tokens per row (verify).
#
# Layouts: new inputs r, w, k, v, a, b (B, T, H*K); logs lw, lk, lv, la, lb (B, LCAP, H*K); cnt (B,) int64 = log
# entries of each row; s0 (B, H, K, V) fp32 or bf16; o (B, T, H*V). The kernel appends the T new tokens to the log
# at [cnt, cnt + T) (the caller makes sure they fit and advances cnt: by T for a decode step, by the accepted
# count after a verify).
@triton.jit(do_not_specialize=["T", "LCAP"])
def _wkv7_lazy(r, w, k, v, a, b, o, lw, lk, lv, la, lb, s0, cnt, T, LCAP,
               H: tl.constexpr, K: tl.constexpr, V: tl.constexpr, BK: tl.constexpr, BV: tl.constexpr):
    i_v = tl.program_id(0).to(tl.int64)
    i_nh = tl.program_id(1).to(tl.int64)
    i_n, i_h = i_nh // H, i_nh % H
    c = tl.load(cnt + i_n).to(tl.int64)
    o_k = tl.arange(0, BK)
    o_v = i_v * BV + tl.arange(0, BV)
    mk = o_k < K
    mv = o_v < V
    S = tl.load(s0 + i_nh * K * V + o_k[:, None] * V + o_v[None, :], mask=mk[:, None] & mv[None, :], other=0).to(tl.float32)
    new_k = i_n * T * H * K + i_h * K + o_k                 # + j * H * K: token j of this call
    new_v = i_n * T * H * V + i_h * V + o_v
    log_k = i_n * LCAP * H * K + i_h * K + o_k              # + j * H * K: log entry j
    log_v = i_n * LCAP * H * V + i_h * V + o_v
    for t in range(0, T):
        x = tl.load(r + new_k + t * H * K, mask=mk, other=0).to(tl.float32)
        acc = tl.zeros([BV], dtype=tl.float32)
        for jj in range(0, t + 1):                           # this call's tokens t .. 0
            ok = new_k + (t - jj) * H * K
            kk = tl.load(k + ok, mask=mk, other=0).to(tl.float32)
            vv = tl.load(v + new_v + (t - jj) * H * V, mask=mv, other=0).to(tl.float32)
            acc += tl.sum(kk * x) * vv
            d = tl.exp(-tl.exp(tl.load(w + ok, mask=mk, other=0).to(tl.float32)))
            aa = tl.load(a + ok, mask=mk, other=0).to(tl.float32)
            bb = tl.load(b + ok, mask=mk, other=0).to(tl.float32)
            x = d * x + aa * tl.sum(bb * x)
        for jj in range(0, c):                               # the log, newest first
            ok = log_k + (c - 1 - jj) * H * K
            kk = tl.load(lk + ok, mask=mk, other=0).to(tl.float32)
            vv = tl.load(lv + log_v + (c - 1 - jj) * H * V, mask=mv, other=0).to(tl.float32)
            acc += tl.sum(kk * x) * vv
            d = tl.exp(-tl.exp(tl.load(lw + ok, mask=mk, other=0).to(tl.float32)))
            aa = tl.load(la + ok, mask=mk, other=0).to(tl.float32)
            bb = tl.load(lb + ok, mask=mk, other=0).to(tl.float32)
            x = d * x + aa * tl.sum(bb * x)
        tl.store(o + new_v + t * H * V, (tl.sum(S * x[:, None], 0) + acc).to(o.dtype.element_ty), mask=mv)
    for t in range(0, T):                                    # append: every program its V block, the first the K vectors
        tl.store(lv + log_v + (c + t) * H * V, tl.load(v + new_v + t * H * V, mask=mv, other=0), mask=mv)
        if i_v == 0:
            ok = new_k + t * H * K
            ol = log_k + (c + t) * H * K
            tl.store(lw + ol, tl.load(w + ok, mask=mk, other=0), mask=mk)
            tl.store(lk + ol, tl.load(k + ok, mask=mk, other=0), mask=mk)
            tl.store(la + ol, tl.load(a + ok, mask=mk, other=0), mask=mk)
            tl.store(lb + ol, tl.load(b + ok, mask=mk, other=0), mask=mk)


@triton.jit(do_not_specialize=["LCAP"])
def _wkv7_merge(lw, lk, lv, la, lb, st, nmerge, LCAP,
                H: tl.constexpr, K: tl.constexpr, V: tl.constexpr, BK: tl.constexpr, BV: tl.constexpr):
    """st[row] := the recurrence over the row's first nmerge[row] log entries, in place. A row with nmerge = 0
    touches no memory (that is the point: most rows of a step are not due)."""
    i_v = tl.program_id(0).to(tl.int64)
    i_nh = tl.program_id(1).to(tl.int64)
    i_n, i_h = i_nh // H, i_nh % H
    L = tl.load(nmerge + i_n).to(tl.int64)
    if L > 0:
        o_k = tl.arange(0, BK)
        o_v = i_v * BV + tl.arange(0, BV)
        mk = o_k < K
        mv = o_v < V
        mh = mk[:, None] & mv[None, :]
        sp = st + i_nh * K * V + o_k[:, None] * V + o_v[None, :]
        S = tl.load(sp, mask=mh, other=0).to(tl.float32)
        base_k = i_n * LCAP * H * K + i_h * K + o_k
        base_v = i_n * LCAP * H * V + i_h * V + o_v
        for t in range(0, L):
            ok = base_k + t * H * K
            d = tl.exp(-tl.exp(tl.load(lw + ok, mask=mk, other=0).to(tl.float32)))
            kk = tl.load(lk + ok, mask=mk, other=0).to(tl.float32)
            aa = tl.load(la + ok, mask=mk, other=0).to(tl.float32)
            bb = tl.load(lb + ok, mask=mk, other=0).to(tl.float32)
            vv = tl.load(lv + base_v + t * H * V, mask=mv, other=0).to(tl.float32)
            S = d[:, None] * S + bb[:, None] * tl.sum(aa[:, None] * S, 0)[None, :] + kk[:, None] * vv[None, :]
        tl.store(sp, S.to(st.dtype.element_ty), mask=mh)


# Measured (RTX 5080, 64 rows x 32 heads of 128 x 128, 32 layers): BV 64 with ONE warp. The chain's dot products
# are reductions over a K vector; with more warps each of them goes through shared memory (7 log entries cost
# 1.2 ms at 1 warp, 2.2 at 2, 4.3 at 8), and BV 128 with one warp spills (19 ms).
LAZY_BV = int(__import__("os").environ.get("RWKV_WKV_LAZY_BV") or 64)
LAZY_WARPS = int(__import__("os").environ.get("RWKV_WKV_LAZY_WARPS") or 1)


def _lazy_launch(r, w, k, v, a, b, state, logs, cnt, H, K, launch_wrap=None):
    B, T, _ = r.shape
    o = torch.empty_like(v)
    kern = launch_wrap(_wkv7_lazy) if launch_wrap is not None else _wkv7_lazy
    kern[(triton.cdiv(K, LAZY_BV), B * H)](r, w, k, v, a, b, o, *logs, state, cnt, T, logs[0].shape[1], H=H, K=K, V=K,
                                           BK=triton.next_power_of_2(K), BV=LAZY_BV, num_warps=LAZY_WARPS)
    return o


if _HAS_TRITON_OP:
    @triton_op("rwkv_next::wkv7_lazy", mutates_args={"lw", "lk", "lv", "la", "lb"})
    def _wkv7_lazy_op(r: torch.Tensor, w: torch.Tensor, k: torch.Tensor, v: torch.Tensor, a: torch.Tensor, b: torch.Tensor,
                      state: torch.Tensor, lw: torch.Tensor, lk: torch.Tensor, lv: torch.Tensor, la: torch.Tensor,
                      lb: torch.Tensor, cnt: torch.Tensor, H: int, K: int) -> torch.Tensor:
        with torch.cuda.device(r.device):
            return _lazy_launch(r, w, k, v, a, b, state, (lw, lk, lv, la, lb), cnt, H, K, launch_wrap=wrap_triton)


def wkv7_lazy(r, w, k, v, a, b, state, logs, cnt, H, K):
    """o (B, T, H*K) for T new tokens per row from `state` (B, H, K, K; read only) and each row's log (see above);
    the new tokens are appended to the logs at [cnt, cnt + T). logs = (lw, lk, lv, la, lb), each (B, LCAP, H*K)
    contiguous and in the inputs' dtype; cnt (B,) int64 with cnt + T <= LCAP."""
    r, w, k, v, a, b = (t.contiguous() for t in (r, w, k, v, a, b))
    if _HAS_TRITON_OP:
        return _wkv7_lazy_op(r, w, k, v, a, b, state, *logs, cnt, H, K)
    with torch.cuda.device(r.device):
        return _lazy_launch(r, w, k, v, a, b, state, logs, cnt, H, K)


def wkv7_merge(logs, state, n_merge, H, K):
    """state (B, H, K, K) := the recurrence over the first n_merge[b] log entries of row b, IN PLACE; rows with
    n_merge = 0 are not touched. Fixed tile (no autotune: it benchmarks on the real arguments)."""
    with torch.cuda.device(state.device):
        _wkv7_merge[(triton.cdiv(K, REPLAY_BV), state.shape[0] * H)](*logs, state, n_merge.contiguous(), logs[0].shape[1],
                                                                     H=H, K=K, V=K, BK=triton.next_power_of_2(K),
                                                                     BV=REPLAY_BV, num_warps=REPLAY_WARPS)
    return state


def wkv7(r, w, k, v, a, b, state, H, K, cu_seqlens=None, final=True):
    """o, final_state = recurrence over (B, T, H*K) inputs from `state` (B|N, H, K, K) fp32 or None.
    w is RAW (decay = exp(-exp(w))). cu_seqlens (N+1,) int32: packed varlen (B must be 1)."""
    r, w, k, v, a, b = (t.contiguous() for t in (r, w, k, v, a, b))
    if cu_seqlens is None and _HAS_TRITON_OP:
        h0 = state.contiguous() if state is not None else r.new_empty(0, dtype=torch.float32)
        o, ht = _wkv7_op(r, w, k, v, a, b, h0, H, K, final)
        return o, (ht if final else None)
    N = r.shape[0] if cu_seqlens is None else cu_seqlens.numel() - 1
    ht = torch.empty(N, H, K, K, device=r.device, dtype=state.dtype if state is not None else torch.float32) if final else None
    with torch.cuda.device(r.device):
        o = _launch(r, w, k, v, a, b, state.contiguous() if state is not None else None, ht, cu_seqlens, None, True, H, K)
    return o, ht


def wkv7_replay(r, w, k, v, a, b, state, n_keep, H, K):
    """Rollback: state (B, H, K, K) fp32 := the recurrence over the first n_keep[b] steps of row b, IN PLACE.
    No output is computed."""
    r, w, k, v, a, b = (t.contiguous() for t in (r, w, k, v, a, b))
    with torch.cuda.device(r.device):
        _launch(r, w, k, v, a, b, state, state, None, n_keep.contiguous(), False, H, K)
    return state
