#!/usr/bin/env python3
"""Output quality of engine configurations against a reference configuration, on any supported model
(plain RWKV-7 or cxa07X), by teacher-forced DECODING: B rows of T tokens are fed one token per step through
the decode path (the in-place state update, decode-shaped kernels), so rounding that happens once per token
(the stored recurrent state) accumulates as it does when serving.

  python tools/eval_quality.py --ckpt <model> --ref bf16:tp2 --configs fp8,fp8:bf16,int8,int6 [--text a.md,b.txt]
                               [--rows 8] [--len 1024] [--out /tmp/rwkv_next_quality]

A configuration is  quant[:tpN][:bf16|:fp32][:logN][:att8]   (logN: a delta log of N tokens, STATE_LOG; tpN: tensor parallel over GPUs 0..N-1, for a reference that
does not fit one GPU; bf16 / fp32: the stored WKV state's precision; att8: time-mix kept at int8 under int6).
Reported per configuration: cross-entropy of the text, its difference to the reference, KL(reference || config),
top-1 agreement, each also for the last quarter of the rows (where state error would have built up), and the
largest absolute value the WKV state reached.
The reference's log-probabilities are kept on disk (--out, rows * len * vocab fp16) and reused when present for
the same tokens (the file name carries their hash).
"""
import argparse, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
import torch.multiprocessing as mp


def parse(cfg):
    parts = cfg.split(":")
    d = {"quant": parts[0], "tp": 1, "state": "fp32", "keep_int8": (), "log": 0}
    for p in parts[1:]:
        if p.startswith("tp"):
            d["tp"] = int(p[2:])
        elif p in ("bf16", "fp32"):
            d["state"] = p
        elif p.startswith("log"):
            d["log"] = int(p[3:])
        elif p == "att8":
            d["keep_int8"] = ("att",)
        else:
            raise ValueError(f"unknown part {p!r} in configuration {cfg!r}")
    return d


def tokens(a):
    from rwkv_next.frontend import Frontend
    tok = Frontend.load(a.ckpt).tokenizer
    files = [f for f in a.text.split(",") if f] or [f for f in (
        os.path.join(a.ckpt if os.path.isdir(a.ckpt) else os.path.dirname(a.ckpt), "README.md"),
        os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "docs", "architecture.md")) if os.path.exists(f)]
    ids = []
    for f in files:
        ids += tok.encode(open(f, encoding="utf-8").read())
    n = a.rows * a.len
    if len(ids) < n:
        raise SystemExit(f"the text has {len(ids)} tokens, {n} are needed (--text, --rows, --len)")
    step = len(ids) // a.rows                       # rows start at evenly spaced places of the text
    return [ids[i * step: i * step + a.len] for i in range(a.rows)]


def run(rank, world, a, cfg, rows, port, out):
    from rwkv_next import tp as tpm
    from rwkv_next.model import load_model
    c = parse(cfg)
    T = tpm.init(rank, world, port, rank)
    dev = torch.device("cuda", rank)
    m = load_model(a.ckpt, T, dev, quant=c["quant"], keep_int8=c["keep_int8"], verbose=(rank == 0))
    B, n = len(rows), len(rows[0])
    m.alloc_slots(B, state_dtype=c["state"], log_cap=c["log"])
    ids = torch.tensor(rows, device=dev)                        # (B, n)
    lp = torch.empty(B, n, m.V, dtype=torch.float16) if rank == 0 else None
    smax, t0 = 0.0, time.time()
    for t in range(n):
        torch.cuda.synchronize()                                # lockstep (see tp.py)
        h = m.forward_decode(ids[:, t], B)
        if rank == 0:
            lp[:, t] = m.logits(h).float().log_softmax(-1).half().cpu()
            if t % 64 == 63 or t == n - 1:
                m.flush_state()
                smax = max(smax, float(m.wkv.abs().max()))
    torch.cuda.synchronize(); T.barrier()
    if rank == 0:
        torch.save({"lp": lp, "state_max": smax, "weights_gb": sum(b.numel() * b.element_size() for b in m.buffers()) / 1e9,
                    "state_mb_per_row": m.state_bytes_per_slot() / 1e6, "s": time.time() - t0}, out)
    os._exit(0)


def get(a, cfg, rows, port):
    # the file is named after the tokens too: a cached reference must never be compared with other text
    import hashlib
    tag = hashlib.sha1(repr(rows).encode()).hexdigest()[:8]
    out = os.path.join(a.out, cfg.replace(":", "_") + f"-{a.rows}x{a.len}-{tag}.pt")
    if not (os.path.exists(out) and a.reuse):
        world = parse(cfg)["tp"]
        mp.start_processes(run, args=(world, a, cfg, rows, port, out), nprocs=world, start_method="spawn", join=True)
    d = torch.load(out)
    if cfg != a.ref:
        os.remove(out)                  # only the reference is kept: each file is rows * len * vocab * 2 bytes
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True); ap.add_argument("--ref", default="bf16")
    ap.add_argument("--configs", default="fp8,int8,int6"); ap.add_argument("--text", default="")
    ap.add_argument("--rows", type=int, default=8); ap.add_argument("--len", type=int, default=1024)
    ap.add_argument("--out", default="/tmp/rwkv_next_quality"); ap.add_argument("--port", type=int, default=29713)
    ap.add_argument("--no-reuse", dest="reuse", action="store_false", help="recompute the reference even when its file exists")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rows = tokens(a)
    tgt = torch.tensor(rows)[:, 1:]                             # (B, n-1): the token after each position
    ref = get(a, a.ref, rows, a.port)
    rl = ref["lp"][:, :-1].float()
    q4 = slice(3 * (a.len - 1) // 4, None)

    def ce(lp, sl=slice(None)):
        return float(-lp[:, sl].gather(-1, tgt[:, sl].unsqueeze(-1)).mean())
    print(f"\n{a.rows} rows x {a.len} tokens, reference {a.ref}: CE {ce(rl):.4f} (last quarter {ce(rl, q4):.4f}), "
          f"weights {ref['weights_gb']:.2f} GB/rank, state {ref['state_mb_per_row']:.1f} MB/row/rank, |state| max {ref['state_max']:.1f}")
    print(f"{'config':<16}{'weights GB':>11}{'state MB/row':>13}{'dCE':>9}{'KL':>9}{'top-1':>8}  |{'dCE':>9}{'KL':>9}{'top-1':>8}   (last quarter)   |state| max")
    for i, cfg in enumerate([c for c in a.configs.split(",") if c]):
        r = get(dict_ns(a, reuse=False), cfg, rows, a.port + 1 + i)
        ql = r["lp"][:, :-1].float()
        kl = (rl.exp() * (rl - ql)).sum(-1)                     # (B, n-1)
        ag = (rl.argmax(-1) == ql.argmax(-1)).float()
        print(f"{cfg:<16}{r['weights_gb']:>11.2f}{r['state_mb_per_row']:>13.1f}{ce(ql) - ce(rl):>+9.4f}{float(kl.mean()):>9.4f}"
              f"{float(ag.mean()) * 100:>7.1f}%  |{ce(ql, q4) - ce(rl, q4):>+9.4f}{float(kl[:, q4].mean()):>9.4f}"
              f"{float(ag[:, q4].mean()) * 100:>7.1f}%{'':>19}{r['state_max']:>10.1f}", flush=True)
        del ql, kl


def dict_ns(a, **kw):
    b = argparse.Namespace(**vars(a))
    for k, v in kw.items():
        setattr(b, k, v)
    return b


if __name__ == "__main__":
    main()
