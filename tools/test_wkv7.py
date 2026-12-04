#!/usr/bin/env python3
"""rwkv_next/kernels/wkv7.py against a pure-PyTorch fp64 recurrence (and rwkvfla, if installed).
Cases: plain (T=1, 4, 300) with / without initial state, the torch.compile op path, varlen packed prefill
with per-sequence initial states, and the rollback replay (first n[b] steps, in place).

  python tools/test_wkv7.py"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from rwkv_next.kernels.wkv7 import wkv7, wkv7_replay, wkv7_step, wkv7_lazy, wkv7_merge


def ref(r, w, k, v, a, b, s0):
    """fp32 loop. inputs (B, T, H, K); s0 (B, H, K, V) or None -> (o, sT)."""
    B, T, H, K = r.shape
    S = torch.zeros(B, H, K, K, dtype=torch.float64, device=r.device) if s0 is None else s0.double().clone()
    o = torch.empty(B, T, H, K, dtype=torch.float64, device=r.device)
    for t in range(T):
        rr, ww, kk, vv, aa, bb = (x[:, t].double() for x in (r, w, k, v, a, b))
        d = torch.exp(-torch.exp(ww))
        S = d[..., None] * S + bb[..., None] * (aa[..., None] * S).sum(-2, keepdim=True) + kk[..., None] * vv[..., None, :]
        o[:, t] = (S * rr[..., None]).sum(-2)
    return o, S


def inputs(B, T, H, K, dev, seed):
    g = torch.Generator(device=dev).manual_seed(seed)
    rn = lambda *s: torch.randn(*s, device=dev, generator=g)
    r, k, v = rn(B, T, H, K) * 0.5, rn(B, T, H, K) * 0.5, rn(B, T, H, K) * 0.5
    w = -torch.nn.functional.softplus(-rn(B, T, H, K)) - 0.5                  # RWKV-7 range
    kk = torch.nn.functional.normalize(rn(B, T, H, K), dim=-1)
    ag = torch.sigmoid(rn(B, T, H, K))
    a, b = -kk, kk * ag
    return [x.bfloat16() for x in (r, w, k, v, a, b)]


def rel(x, y):
    return ((x.double() - y.double()).norm() / y.double().norm().clamp_min(1e-12)).item()


def main():
    dev = "cuda"
    H, K = 8, 64
    bad = 0
    flat = lambda x: x.reshape(x.shape[0], x.shape[1], H * K)
    for B, T, use_s0 in ((3, 1, True), (2, 4, True), (2, 300, False), (1, 300, True)):
        ins = inputs(B, T, H, K, dev, B * 1000 + T)
        s0 = torch.randn(B, H, K, K, device=dev) * 0.3 if use_s0 else None
        o_ref, s_ref = ref(*ins, s0)
        for mode in ("eager", "op"):
            if mode == "op":
                o, s = torch.compile(lambda *x: wkv7(*x, s0, H, K))(*map(flat, ins))
            else:
                o, s = wkv7(*map(flat, ins), s0, H, K)
            eo, es = rel(o.view(B, T, H, K), o_ref), rel(s, s_ref)
            ok = eo < 2e-2 and es < 1e-3
            bad += not ok
            print(f"B={B} T={T:3d} h0={use_s0!s:5} {mode:5s}: o rel {eo:.2e}  state rel {es:.2e}  {'ok' if ok else 'FAIL'}")
        try:
            from rwkvfla.ops.generalized_delta_rule import fused_recurrent_dplr_delta_rule as fla
            r, w, k, v, a, b = ins
            of, sf = fla(q=r, k=k, v=v, a=a, b=b, gk=-torch.exp(w.float()), scale=1.0, initial_state=s0, output_final_state=True)
            print(f"      rwkvfla (fp32 gk)   : o rel {rel(of, o_ref):.2e}  state rel {rel(sf, s_ref):.2e}  (reference for the old path)")
        except ImportError:
            pass
    # varlen with per-sequence initial states
    lens = [5, 1, 37, 300]
    seqs = [inputs(1, L, H, K, dev, 7 + L) for L in lens]
    s0 = torch.randn(len(lens), H, K, K, device=dev) * 0.3
    cat = [torch.cat([sq[j] for sq in seqs], 1) for j in range(6)]
    cu = torch.tensor([0] + list(torch.tensor(lens).cumsum(0)), dtype=torch.int32, device=dev)
    o, s = wkv7(*map(flat, cat), s0, H, K, cu_seqlens=cu)
    off = 0
    for i, L in enumerate(lens):
        o_ref, s_ref = ref(*seqs[i], s0[i:i + 1])
        eo, es = rel(o[:, off:off + L].view(1, L, H, K), o_ref), rel(s[i:i + 1], s_ref)
        ok = eo < 2e-2 and es < 1e-3; bad += not ok; off += L
        print(f"varlen seq {i} (T={L:3d}): o rel {eo:.2e}  state rel {es:.2e}  {'ok' if ok else 'FAIL'}")
    # rollback replay: keep the first n[b] of T=4 steps, in place
    B, T = 4, 4
    ins = inputs(B, T, H, K, dev, 99)
    s0 = torch.randn(B, H, K, K, device=dev) * 0.3
    n = torch.tensor([1, 2, 4, 3], device=dev)
    st = s0.clone()
    wkv7_replay(*map(flat, ins), st, n, H, K)
    for i in range(B):
        _, s_ref = ref(*(x[i:i + 1, :int(n[i])] for x in ins), s0[i:i + 1])
        es = rel(st[i:i + 1], s_ref); ok = es < 1e-3; bad += not ok
        print(f"replay row {i} keep {int(n[i])}/{T}: state rel {es:.2e}  {'ok' if ok else 'FAIL'}")
    # in-place decode step (on a slice of a larger pool, as the model calls it), eager and under torch.compile;
    # fp32 and bf16 state storage (bf16: the state is rounded once per step, so the tolerance is its 8-bit mantissa)
    B, T = 3, 6
    ins = inputs(B, T, H, K, dev, 123)
    s0 = torch.randn(B, H, K, K, device=dev) * 0.3
    o_ref, s_ref = ref(*ins, s0)
    for dt, tol in ((torch.float32, 1e-3), (torch.bfloat16, 3e-2)):
        for mode in ("eager", "op"):
            pool = torch.zeros(B + 2, H, K, K, device=dev, dtype=dt); pool[:B] = s0; pool[B:] = 7.0
            fn = (lambda *x: wkv7_step(*x, H, K)) if mode == "eager" else torch.compile(lambda *x: wkv7_step(*x, H, K) * 1.0)
            os_ = [fn(*(flat(x[:, t:t + 1]) for x in ins), pool[:B]) for t in range(T)]
            eo, es = rel(torch.cat(os_, 1).view(B, T, H, K), o_ref), rel(pool[:B].float(), s_ref)
            ok = eo < max(2e-2, tol) and es < tol and bool((pool[B:] == 7.0).all())
            bad += not ok
            print(f"step in place, state {str(dt).split('.')[-1]:8s} {mode:5s}: o rel {eo:.2e}  state rel {es:.2e}  {'ok' if ok else 'FAIL'}")
    # the functional paths with a bf16 state: the new state comes back in the state's dtype
    stb = s0.bfloat16()
    o, s = wkv7(*map(flat, ins), stb, H, K)
    _, s_refb = ref(*ins, stb)
    ok = s.dtype == torch.bfloat16 and rel(s.float(), s_refb) < 1e-2; bad += not ok
    print(f"functional, bf16 state: dtype {s.dtype}, state rel {rel(s.float(), s_refb):.2e}  {'ok' if ok else 'FAIL'}")
    # delta log: a stream of decode steps (T = 1) and speculative verifies (T = 4, of which n[b] are kept), the
    # state only written by merges; outputs and the merged state against the reference recurrence over the
    # tokens that were kept. Rows keep different counts, so their logs fill and merge at different steps.
    B, cap = 3, 8
    g = torch.Generator(device="cpu").manual_seed(5)
    for dt, tol in ((torch.float32, 1e-3), (torch.bfloat16, 2e-2)):
        for mode in ("eager", "op"):
            s0 = torch.randn(B, H, K, K, device=dev) * 0.3
            st = s0.to(dt).clone()
            logs = tuple(torch.zeros(B, cap, H * K, device=dev, dtype=torch.bfloat16) for _ in range(5))
            cnt = torch.zeros(B, dtype=torch.long, device=dev)
            lazy = (lambda *x: wkv7_lazy(*x, H, K)) if mode == "eager" else torch.compile(lambda *x: wkv7_lazy(*x, H, K) * 1.0)
            kept = [[] for _ in range(B)]                    # per row: the inputs of the tokens that count
            worst_o, merges = 0.0, 0
            for step in range(14):
                T = 1 if step % 3 else 4
                ins = inputs(B, T, H, K, dev, 500 + step)
                full = cnt + T > cap
                wkv7_merge(logs, st, torch.where(full, cnt, torch.zeros_like(cnt)), H, K); merges += int(full.sum())
                cnt = torch.where(full, torch.zeros_like(cnt), cnt)
                o = lazy(*map(flat, ins), st, logs, cnt).view(B, T, H, K)
                n = torch.ones(B, dtype=torch.long) if T == 1 else torch.randint(1, T + 1, (B,), generator=g)
                for i in range(B):
                    hist = [torch.cat(list(col), 1) for col in zip(*kept[i])] if kept[i] else None
                    cur = [x[i:i + 1] for x in ins]
                    seq = cur if hist is None else [torch.cat([h_, c_], 1) for h_, c_ in zip(hist, cur)]
                    o_ref, _ = ref(*seq, s0[i:i + 1].to(dt).float())
                    worst_o = max(worst_o, rel(o[i:i + 1], o_ref[:, -T:]))
                    kept[i].append([x[i:i + 1, :int(n[i])] for x in ins])
                cnt = cnt + n.to(dev)
            wkv7_merge(logs, st, cnt, H, K)                  # flush
            es = 0.0
            for i in range(B):
                seq = [torch.cat([x[j] for x in kept[i]], 1) for j in range(6)]
                es = max(es, rel(st[i:i + 1].float(), ref(*seq, s0[i:i + 1].to(dt).float())[1]))
            ok = worst_o < max(2e-2, tol) and es < tol and merges > 0
            bad += not ok
            print(f"delta log, state {str(dt).split('.')[-1]:8s} {mode:5s}: o rel {worst_o:.2e}  merged state rel {es:.2e}  "
                  f"({merges} row merges)  {'ok' if ok else 'FAIL'}")
    print("ALL PASSED" if not bad else f"{bad} FAILED")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
