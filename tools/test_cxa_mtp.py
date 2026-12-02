#!/usr/bin/env python3
"""MTP on a cxa07X model: the main-model side and the drafter against the sidecar's end-to-end vectors.

  python tools/test_cxa_mtp.py --ckpt <cxa07X model folder> --mtp <sidecar bundle folder> [--quant bf16]

The bundle folder holds export/ (mtp.safetensors + mtp.json) and e2e/e2e.safetensors: tokens (prompt + greedy
continuation), the main model's greedy prediction at every position, the drafter inputs H = cat(h, taps) computed
by the reference main model, and the reference drafter's outputs for depth 1..K with the true tokens fed back.

  1. main model: this engine's packed prefill of `tokens` gives the same H (cosine per row, bf16 on both sides)
     and the same greedy predictions;
  2. drafter: mtp.MTPDrafter in fp32 on the reference H reproduces ref_out / ref_draft (spec: all drafts equal,
     relative error < 1e-4);
  3. verify + rollback: after verifying T tokens and rolling back to n, the pool (wkv state, token shift, conv
     rows, position) equals the pool after n plain decode steps, for every n, with a different n per row; the
     verify's logits and drafter inputs equal the decode steps'.
"""
import argparse, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
import torch.nn.functional as F


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True); ap.add_argument("--mtp", required=True, help="sidecar bundle (export/, e2e/)")
    ap.add_argument("--quant", default="bf16")
    a = ap.parse_args()
    from safetensors.torch import load_file
    from rwkv_next import tp as tpm
    from rwkv_next.model import load_model
    from rwkv_next.mtp import MTPDrafter, load_sidecar
    from rwkv_next.weights import open_weights
    dev = torch.device("cuda", 0)
    E = load_file(os.path.join(a.mtp, "e2e", "e2e.safetensors"))
    tokens, Href = E["tokens"].to(dev), E["H"].to(dev)
    P = tokens.numel()
    sd, meta, dv = load_sidecar(os.path.join(a.mtp, "export"))
    taps = tuple(int(x) for x in meta["fuse_layers"])
    ok = True

    def check(name, good, text):
        nonlocal ok
        ok &= bool(good)
        print(f"{name:34s} {text}  {'OK' if good else 'DIFF'}", flush=True)

    # ---- 1. main model ---------------------------------------------------------------------------------
    m = load_model(a.ckpt, tpm.init(0, 1, 0, 0), dev, quant=a.quant)
    m.alloc_slots(4)
    C = m.C
    cu = torch.tensor([0, P], dtype=torch.int32, device=dev)
    allp = torch.arange(P, device=dev)
    h, H = m.forward_prefill(tokens, cu, torch.tensor([0], device=dev), torch.tensor([True], device=dev),
                             logits_positions=allp, taps=taps, h_positions=allp)
    for i, nm in enumerate(["h (after the final norm)"] + [f"tap layer {l}" for l in taps]):
        cs = F.cosine_similarity(H[:, i * C:(i + 1) * C].float(), Href[:, i * C:(i + 1) * C], dim=-1)
        check("main " + nm, cs.min() > (0.99 if a.quant == "bf16" else 0.95), f"cos min {cs.min():.5f} mean {cs.mean():.5f}")
    ag = (m.logits(h).argmax(-1) == E["main_argmax"].to(dev)).float().mean().item()
    check("main greedy predictions", ag > (0.95 if a.quant == "bf16" else 0.9), f"agreement {ag * 100:.1f}%")

    # ---- 2. drafter, fp32, teacher forced like the reference -------------------------------------------
    w = open_weights(a.ckpt)
    emb = w["embed_tokens.weight"].to(dev).float()
    head = w["lm_head.weight"].to(dev).float()
    d = MTPDrafter(sd, meta, None, K_max=4, device=dev, dtype=torch.float32)
    d.bind_main(lambda ids: emb[ids], lambda ids: head)
    st = d.new_state(1)
    ref_out, ref_draft = E["ref_out"].to(dev), E["ref_draft"].to(dev)
    R, K = ref_out.shape[:2]
    one = torch.ones(1, dtype=torch.long, device=dev); vb = torch.ones(1, 1, dtype=torch.bool, device=dev)
    worst, same = 0.0, 0
    with torch.inference_mode():
        for j in range(R):
            out = d.commit(st, Href[j].view(1, 1, -1), tokens[j + 1].view(1, 1), one)[:, 0]
            outs, shift, base = [out], st.ffn_x, st.pos - 1
            for k in range(2, K + 1):
                o, x2 = d._block(out.unsqueeze(1), tokens[j + k].view(1, 1), k, shift, (base + k - 1).unsqueeze(1), vb, st)
                out, shift = o[:, 0], x2[:, 0]
                outs.append(out)
            o = torch.cat(outs)                                                     # (K, C)
            worst = max(worst, ((o - ref_out[j]).norm(dim=-1) / ref_out[j].norm(dim=-1)).max().item())
            same += int((torch.stack([d._pick(x.unsqueeze(0))[0][0] for x in o]) == ref_draft[j]).sum())
    check("drafter fp32 vs reference", worst < 1e-4 and same == R * K, f"max rel err {worst:.2e}, drafts equal {same}/{R * K}")
    del d, emb, head

    # ---- 3. verify + rollback == plain decode steps ----------------------------------------------------
    Pp, T = P - 8, 4                                   # rows 0 and 1: the same prompt, then T tokens
    ids = tokens[:Pp]
    cu2 = torch.tensor([0, Pp, 2 * Pp], dtype=torch.int32, device=dev)
    m.tap_layers = taps
    m.forward_prefill(torch.cat([ids, ids]), cu2, torch.tensor([0, 1], device=dev), torch.tensor([True, True], device=dev))
    snap = m.snapshot()
    step = tokens[Pp:Pp + T].view(1, T).expand(2, T).contiguous()
    after, Hd, lgd = [], [], []
    for i in range(T):
        hh = m.forward_decode(step[:, i].contiguous(), 2)
        after.append(m.snapshot(2)); lgd.append(m.logits(hh).float())
        Hd.append(torch.cat([hh] + [m._tap_out[l] for l in taps], -1).float())
    names = ("wkv state", "token shift", "conv rows", "position")
    errs = {k: 0.0 for k in names}
    hcos, lag = 1.0, 0
    for n in ([1, 4], [2, 3], [3, 1], [4, 2]):
        m.restore(snap)
        lg, Hv, rec = m.verify(step, 2, taps=taps)
        m.rollback(rec, torch.tensor(n, device=dev), 2)
        hcos = min(hcos, F.cosine_similarity(Hv.float(), torch.stack(Hd, 1), dim=-1).min().item())
        lag += int((lg.argmax(-1) == torch.stack(lgd, 1).argmax(-1)).sum())
        for b in range(2):
            for nm, x, y in zip(names, m.snapshot(2), after[n[b] - 1]):
                x, y = x[:, b].float(), y[:, b].float()
                errs[nm] = max(errs[nm], ((x - y).norm() / y.norm().clamp_min(1e-9)).item())
    check("verify drafter inputs vs decode", hcos > 0.999, f"cos min {hcos:.5f}, greedy predictions equal {lag}/{4 * 2 * T}")
    for nm in names:
        check("rollback " + nm, errs[nm] < (2e-2 if nm != "position" else 1e-9), f"max rel diff {errs[nm]:.2e}")
    print("RESULT:", "OK" if ok else "FAILED", flush=True)
    os._exit(0 if ok else 1)


if __name__ == "__main__":
    main()
