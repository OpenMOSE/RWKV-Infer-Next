#!/usr/bin/env python3
"""cxa07X models (rwkv_next/model_cxa.py) against the model's own transformers implementation.

  python tools/test_cxa.py --ckpt <model folder> [--ref <folder with the transformers code>] [--quant bf16]
                           [--tp 1|2] [--compile]

The reference (trust_remote_code, bf16) runs every prompt in one pass. The engine model then
  1. prefills the same prompts packed into one call, two of them in several chunks (1 token, 2 tokens, the rest:
     the causal-conv and token-shift state across chunk borders), and
  2. decodes 24 greedy tokens per row, eager and through the CUDA graph, from the same state.
Logits are compared at every prompt position and at every decode step (the reference is fed the engine's tokens).
bf16 rounds differently per batch shape, so the check is the size of the logit difference and the argmax
agreement, not equality. With --tp 2 the engine side runs tensor parallel on GPUs 0 and 1.
"""
import argparse, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
import torch.multiprocessing as mp

PROMPTS = [
    [{"role": "user", "content": "りんごが3個入った箱が7箱あります。そのうち2箱を友達にあげました。残りのりんごは何個ですか？"}],
    [{"role": "system", "content": "あなたは親切なアシスタントです。"}, {"role": "user", "content": "Explain why the sky is blue."},
     {"role": "assistant", "content": "Rayleigh scattering."}, {"role": "user", "content": "もう少し詳しく、日本語で。"}],
    [{"role": "user", "content": "こんにちは"}],
]
STEPS = 24


def prompts(ckpt):
    from rwkv_next.frontend import Frontend
    fe = Frontend.load(ckpt)
    return [fe.tokenizer.encode(fe.template.render(m, add_generation_prompt=True)) for m in PROMPTS]


def engine_run(rank, world, a, port, ids, out):
    from rwkv_next import tp as tpm
    from rwkv_next.model import load_model
    T = tpm.init(rank, world, port, rank)
    dev = torch.device("cuda", rank)
    m = load_model(a.ckpt, T, dev, quant=a.quant, verbose=rank == 0)
    m.alloc_slots(4)
    N = len(ids)
    cuts = [[len(s)] if i == 0 else [1, 2, len(s) - 3] for i, s in enumerate(ids)]      # chunk lengths per prompt
    done = [0] * N
    hs = [[] for _ in range(N)]
    for c in range(3):
        sel = [i for i in range(N) if c < len(cuts[i])]
        seqs = [ids[i][done[i]:done[i] + cuts[i][c]] for i in sel]
        flat = torch.tensor(sum(seqs, []), device=dev)
        cu = torch.tensor([0] + list(torch.tensor([len(s) for s in seqs]).cumsum(0)), device=dev, dtype=torch.int32)
        h = m.forward_prefill(flat, cu, torch.tensor(sel, device=dev), torch.tensor([done[i] == 0 for i in sel], device=dev),
                              logits_positions=torch.arange(len(flat), device=dev))
        o = 0
        for i, s in zip(sel, seqs):
            hs[i].append(h[o:o + len(s)]); o += len(s); done[i] += len(s)
    res = {"prefill": None, "eager": [], "graph": [], "tokens": {}}
    if rank == 0:
        res["prefill"] = [m.logits(torch.cat(x)).float().cpu() for x in hs]
        first = torch.stack([r[-1].argmax(-1) for r in res["prefill"]]).to(dev)
    else:
        first = torch.zeros(N, dtype=torch.long, device=dev)
    snap = m.snapshot()
    for mode in ("eager", "graph"):
        m.restore(snap)
        if mode == "graph":
            if a.compile:
                m.compile([4])
            m.capture_decode([4])
        t = first.clone()
        toks = [t.tolist()]
        for _ in range(STEPS):
            torch.cuda.synchronize()            # lockstep, as the engine (see tools/test_tp.py)
            T.broadcast(t)                      # rank 0 samples; the other ranks get its tokens
            if mode == "eager":
                l = m.logits(m.forward_decode(t, N))
            else:
                l, _ = m.decode(t, N)
            if rank == 0:
                res[mode].append(l.float().cpu()); t = l.argmax(-1); toks.append(t.tolist())
        res["tokens"][mode] = toks
    torch.cuda.synchronize(); T.barrier()       # no rank exits before every collective is done (see tools/test_tp.py)
    if rank == 0:
        res["vram_gb"] = torch.cuda.max_memory_allocated(dev) / 1e9
        torch.save(res, out)
    os._exit(0)


def reference(a, ids, eng, out):
    from transformers import AutoModelForCausalLM
    dev = f"cuda:{a.ref_gpu}"
    model = AutoModelForCausalLM.from_pretrained(a.ref or a.ckpt, trust_remote_code=True, dtype=torch.bfloat16).to(dev).eval()
    res = {"prefill": [], "eager": [], "graph": []}
    with torch.no_grad():
        for i, s in enumerate(ids):
            o = model(torch.tensor([s], device=dev), use_cache=True)
            res["prefill"].append(o.logits[0].float().cpu())
            for mode in ("eager", "graph"):
                pk = None
                import copy
                o2 = model(torch.tensor([s], device=dev), use_cache=True); pk = o2.past_key_values
                rows = []
                for step in range(STEPS):
                    o2 = model(torch.tensor([[eng["tokens"][mode][step][i]]], device=dev), past_key_values=pk, use_cache=True)
                    pk = o2.past_key_values; rows.append(o2.logits[0, -1].float().cpu())
                res[mode].append(rows)
    torch.save(res, out)
    os._exit(0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True); ap.add_argument("--ref", default="", help="folder with the transformers code (default: --ckpt)")
    ap.add_argument("--quant", default="bf16"); ap.add_argument("--tp", type=int, default=1)
    ap.add_argument("--compile", action="store_true"); ap.add_argument("--ref_gpu", type=int, default=0)
    ap.add_argument("--port", type=int, default=29713); ap.add_argument("--out", default="/tmp/rwkv_next_cxa")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    ids = prompts(a.ckpt)
    print("prompt tokens:", [len(s) for s in ids])
    eo, ro = os.path.join(a.out, "engine.pt"), os.path.join(a.out, "ref.pt")
    mp.start_processes(engine_run, args=(a.tp, a, a.port, ids, eo), nprocs=a.tp, start_method="spawn", join=True)
    E = torch.load(eo)
    p = mp.get_context("spawn").Process(target=reference, args=(a, ids, E, ro)); p.start(); p.join()
    R = torch.load(ro)
    scale = max(x.abs().max().item() for x in R["prefill"])
    ok = True

    def report(name, pairs, need):
        nonlocal ok
        d = max((x - y).abs().max().item() for x, y in pairs)
        ag = sum((x.argmax(-1) == y.argmax(-1)).float().sum().item() for x, y in pairs) / sum(x.shape[0] if x.dim() > 1 else 1 for x, _ in pairs)
        good = ag >= need and d < 0.1 * scale
        ok &= good
        print(f"{name:38s} max |dlogit| {d:6.3f} (logit scale {scale:.1f})  argmax agreement {ag * 100:5.1f}%  {'OK' if good else 'DIFF'}")

    need = 0.9 if a.quant == "bf16" else 0.8
    report("prefill (packed, chunked) vs reference", list(zip(E["prefill"], R["prefill"])), need)
    for mode in ("eager", "graph"):
        pairs = [(torch.stack([E[mode][s][i] for s in range(STEPS)]), torch.stack(R[mode][i])) for i in range(len(ids))]
        report(f"decode {mode} vs reference", pairs, need)
    same = E["tokens"]["eager"] == E["tokens"]["graph"]
    print(f"greedy tokens eager == graph: {same}   engine peak VRAM {E['vram_gb']:.1f} GB (rank 0, quant {a.quant}, tp {a.tp})")
    print("RESULT:", "OK" if ok else "FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
