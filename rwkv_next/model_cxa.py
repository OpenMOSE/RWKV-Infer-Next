# -*- coding: utf-8 -*-
"""cxa07X: a Llama-family model whose attention layers were replaced by an RWKV-7 style time-mix
(e.g. llm-jp-4.1-8b-thinking-cxa07X-RWKV). Same engine interface as model.RWKV7TP: packed, quantised
(bf16 / fp8 / int8 / int6), tensor parallel, slot pool, CUDA graphs.

Embeddings, RMSNorms, the SwiGLU MLP and RoPE are the Llama teacher's. Per layer (D hidden, H query heads,
Hkv key/value heads (GQA), N head size, Kc causal-conv length):

    xln             = RMSNorm(x)
    xr..xg          = xln + (xln_prev - xln) * mu_{r,k,v,w,a,g}                token shift
    r, k, v         = causal_conv_Kc( W_r xr , W_k xk , W_v xv )               depthwise over time
    r, k            = RoPE(r, k)                                               absolute position of the row
    v               = lerp(v, v_first, sigmoid(v0 + xv v1 v2))                 value residual from layer 0
    lnw             = -softplus(-(w0 + tanh(xw w1) w2)) - 0.5                  decay = exp(-exp(lnw))
    a               = sigmoid(a0 + xa a1 a2);  g = sigmoid(tanh(xg g1) g2)
    r_n, k_n        = RMSNorm_head(r) * r_norm, RMSNorm_head(k) * k_norm       k, v repeated H / Hkv times
    kk              = k_n / |k_n|;  k_w = k_n * (1 - decay + a)
    y               = WKV7(r_n, lnw, k_w, v, -kk, kk * a)                      kernels/wkv7.py, state (N, N) per head
    x              += W_o(y * g * out_scale)
    x              += W_down( silu(W_gate h) * W_up h ),  h = RMSNorm(x)

Tensor parallel split (rank r of tp; Hl = H/tp query heads, Hkl = Hkv/tp key/value heads, Fl = F/tp):

    time mix   mu (6,1,D), LoRA down (w1, a1, v1, g1), r_norm / k_norm        replicated
               W_r (D, Hl N), W_kv (2, D, Hkl N), conv weights, LoRA up,
               w0 / a0 / v0                                                   this rank's heads
               wkv state (Hl, N, N), conv rows, v_first                       local
               W_o (Hl N, D)                                                  row shard -> partial sum -> ALL-REDUCE
    MLP        W_gate | W_up (D, 2 Fl) column shard (one GEMM), W_down (Fl, D) row shard -> ALL-REDUCE
    emb, norms, token-shift state, positions                                  replicated
    head                                                                      rank 0 only

tp must divide Hkv (a rank's query heads then use only its own key/value heads) and F.

State per slot: wkv (L, Hl, N, N) fp32, the token shift (L, D), the last Kc-1 pre-conv r|k|v rows
(L, Kc-1, Hl N + 2 Hkl N) and the row's position (RoPE). A zero state is a fresh row.

MTP speculative decoding: the drafter (mtp.py) reads the raw embedding, the hidden after the final RMSNorm and
the output residual stream of the sidecar's fuse layers. A verify step runs K+1 tokens per row without writing the
pool and records, per layer, the wkv inputs, the token-shift inputs and the pre-conv rows; rollback(n) replays the
wkv recurrence over the first n tokens and takes the shift / conv rows / position at n.
"""

from __future__ import annotations

import os

import torch
import torch.nn as nn
import torch.nn.functional as F

from .model import GROUP_K, QW, RWKV7TP, wkv7, wkv7_lazy, wkv7_replay, wkv7_step
from .tp import TP


def _rms(x, w, eps):
    """Llama RMSNorm: normalised in fp32, weight applied in x's dtype."""
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)).to(x.dtype) * w


def _rot(x):
    h = x.shape[-1] // 2
    return torch.cat((-x[..., h:], x[..., :h]), dim=-1)


class CxaLayer(nn.Module):
    """One block, this rank's shard, split at the two all-reduces like model.Layer."""

    def __init__(self, i, D, H, Hkv, N, Kc, F_, out_scale, eps, tp: TP):
        super().__init__()
        self.i, self.D, self.N, self.Kc, self.eps, self.out_scale = i, D, N, Kc, eps, out_scale
        self.Hl, self.Hkl, self.rep = H // tp.world, Hkv // tp.world, H // Hkv
        self.Cl, self.Ckl = self.Hl * N, self.Hkl * N
        self.Cc = self.Cl + 2 * self.Ckl               # r | k | v channels (the conv / conv-state width)
        self.Fl = F_ // tp.world

    # ---- time mix ------------------------------------------------------- #
    def part_att(self, x, v_first, wkv, shift, conv, cos, sin, cu_seqlens=None, pk=None, want_rec=False, inplace=False,
                 lazy=None):
        """x: residual (B, T, D). shift (B, D), conv (B, Kc-1, Cc), wkv (B, Hl, N, N): the rows' state.
        cos / sin (B, T, 1, N): RoPE at each row's absolute positions.
        Packed prefill (cu_seqlens): x is (1, sumT, D), the states hold one row per sequence and pk carries the
        gather indices (CXA07TP._packed_index).
        -> (out_partial (B, T, D), v_first, new_wkv, new_shift, new_conv)
        inplace (decode): `wkv` is the pool's own rows, advanced where they are; new_wkv is None.
        lazy (delta log, see RWKV7TP._log_begin): `wkv` is only read, the tokens go to the rows' logs.
        want_rec (spec verify, unpacked): no final wkv state; -> (out_partial, v_first, wkv inputs, xln (B, T, D),
        xp (B, Kc-1+T, Cc) = old conv rows + this call's pre-conv rows), what rollback needs."""
        B, T, D = x.shape
        M = B * T
        Hl, Hkl, N, Cl, Ckl, Kc = self.Hl, self.Hkl, self.N, self.Cl, self.Ckl, self.Kc
        xln = _rms(x, self.ln1_w, self.eps)
        if pk is None:
            new_shift = xln[:, -1].contiguous()
            prev = shift.unsqueeze(1) if T == 1 else torch.cat([shift.unsqueeze(1), xln[:, :-1]], dim=1)
        else:
            new_shift = xln[0].index_select(0, pk["last"])
            prev = torch.cat([xln[0], shift], 0).index_select(0, pk["shift"]).unsqueeze(0)
        xall = torch.addcmul(xln.reshape(1, M, D), (prev - xln).reshape(1, M, D), self.x_mix)     # (6, M, D): r k v w a g
        r = self.W_r(xall[0])                                                                   # (M, Cl)
        kv = self.W_kv(xall[1:3])                                                               # (2, M, Ckl)
        rkv = torch.cat([r, kv[0], kv[1]], dim=-1)                                              # (M, Cc) pre-conv
        cw = self.conv_w                                                                        # (Kc, Cc); [Kc-1] = current token
        if pk is None:
            xp = torch.cat([conv, rkv.view(B, T, -1)], dim=1)                                   # (B, Kc-1+T, Cc)
            y = xp[:, Kc - 1:] * cw[Kc - 1]
            for d in range(1, Kc):
                y = y + xp[:, Kc - 1 - d: Kc - 1 - d + T] * cw[Kc - 1 - d]
            new_conv = xp[:, T:].contiguous()
        else:
            src = torch.cat([rkv, conv.reshape(-1, self.Cc)], 0)                                # rows, then every sequence's old conv rows
            y = rkv * cw[Kc - 1]
            for d in range(1, Kc):
                y = y + src.index_select(0, pk["conv"][d - 1]) * cw[Kc - 1 - d]
            new_conv = src.index_select(0, pk["conv_new"]).view(-1, Kc - 1, self.Cc)
            y = y.unsqueeze(0)
        r = y[..., :Cl].reshape(B, T, Hl, N)
        k = y[..., Cl:Cl + Ckl].reshape(B, T, Hkl, N)
        v = y[..., Cl + Ckl:].reshape(B, T, Hkl * N)
        r = r * cos + _rot(r) * sin
        k = k * cos + _rot(k) * sin
        xv, xw, xa, xg = xall[2], xall[3], xall[4], xall[5]
        if self.i == 0:
            v_first = v
        else:
            v = v + (v_first - v) * torch.sigmoid(self.b_v + (xv @ self.v1) @ self.v2).view(B, T, Hkl * N)
        lnw = (-F.softplus(-(self.b_w + torch.tanh(xw @ self.w1) @ self.w2)) - 0.5).view(B, T, Hl, N)
        a = torch.sigmoid(self.b_a + (xa @ self.a1) @ self.a2).view(B, T, Hl, N)
        g = torch.sigmoid(torch.tanh(xg @ self.g1) @ self.g2)                                   # (M, Cl)
        r_n = _rms(r, self.r_norm, self.eps)
        k_n = _rms(k, self.k_norm, self.eps)
        if self.rep > 1:                                                                        # GQA: one k/v head serves rep query heads
            k_n = k_n.repeat_interleave(self.rep, dim=2)
            vv = v.view(B, T, Hkl, N).repeat_interleave(self.rep, dim=2)
        else:
            vv = v.view(B, T, Hkl, N)
        kk = F.normalize(k_n, dim=-1, p=2.0)
        decay = torch.exp(-torch.exp(lnw.float())).to(x.dtype)
        k_w = k_n * (1.0 - decay + a)
        f = lambda t: t.reshape(B, T, Cl)
        ins = (f(r_n), f(lnw), f(k_w), f(vv), f(-kk), f(kk * a))
        if lazy is not None:
            o, new_wkv = wkv7_lazy(*ins, wkv, lazy, Hl, N), None
        elif inplace:
            o, new_wkv = wkv7_step(*ins, wkv, Hl, N), None
        else:
            o, new_wkv = wkv7(*ins, wkv, Hl, N, cu_seqlens, final=not want_rec)
        out = self.W_out(o.reshape(M, Cl).to(x.dtype) * g * self.out_scale).view(B, T, D)
        if want_rec:                            # returned rather than stored: no side effects under torch.compile
            return out, v_first, ins, xln, xp
        return out, v_first, new_wkv, new_shift, new_conv

    # ---- MLP (SwiGLU) --------------------------------------------------- #
    def part_ffn(self, x, att_out):
        """x + reduced att_out -> (x, mlp_partial)."""
        x = x + att_out
        B, T, D = x.shape
        h = _rms(x, self.ln2_w, self.eps).reshape(B * T, D)
        gu = self.W_gu(h)                                                                       # (M, 2 Fl): gate | up
        return x, self.W_down(F.silu(gu[:, :self.Fl]) * gu[:, self.Fl:]).view(B, T, D)


class CXA07TP(RWKV7TP):
    arch = "cxa07x"
    supports_mtp = True

    def __init__(self, cfg: dict, tp: TP, device):
        nn.Module.__init__(self)
        self.cfg, self.tp, self.device = cfg, tp, torch.device(device)
        self.L, self.C, self.V, self.N = cfg["n_layer"], cfg["n_embd"], cfg["vocab_size"], cfg["head_size"]
        self.H, self.Hkv, self.F, self.Kc = cfg["n_head"], cfg["n_kv_head"], cfg["dim_ffn"], cfg["conv_kernel"]
        self.eps, self.nope = cfg["rms_norm_eps"], cfg["nope"]
        w = tp.world
        if self.H % self.Hkv:
            raise ValueError(f"{self.H} heads are not a multiple of {self.Hkv} key/value heads")
        if self.Hkv % w or self.F % w:
            raise ValueError(f"tp={w} must divide the key/value head count ({self.Hkv}) and the MLP width ({self.F})")
        self.Hl = self.H // w
        self.layers = nn.ModuleList([CxaLayer(i, self.C, self.H, self.Hkv, self.N, self.Kc, self.F, cfg["out_scale"],
                                              self.eps, tp) for i in range(self.L)])
        self.has_head = tp.rank == 0
        self.slots = 0
        self.tap_layers = ()
        self._tap_out = {}
        self._compiled = {}
        self._graphs = {}

    # ---- loading -------------------------------------------------------- #
    @staticmethod
    def config_of(sd, path=None):
        from .weights import read_json
        hf = (read_json(path, "config.json") if path else None) or {}
        L = 1 + max(int(k.split(".")[1]) for k in sd.keys() if k.startswith("layers."))
        V, D = sd["embed_tokens.weight"].shape
        a = "layers.0.self_attn."
        N = int(hf.get("rwkv_head_size") or sd[a + "r_norm"].shape[0])
        H = sd[a + "receptance.weight"].shape[0] // N
        Hkv = sd[a + "key.weight"].shape[0] // N
        return {"n_layer": L, "n_embd": D, "vocab_size": V, "head_size": N, "n_head": H, "n_kv_head": Hkv,
                "dim_ffn": sd["layers.0.mlp.gate_proj.weight"].shape[0], "conv_kernel": sd[a + "conv_r.weight"].shape[1],
                "out_scale": float(hf.get("rwkv_out_scale") or 4.0 / N), "rms_norm_eps": float(hf.get("rms_norm_eps") or 1e-6),
                "rope_theta": float(hf.get("rope_theta") or 10000.0), "nope": bool(hf.get("rwkv_nope", False))}

    @classmethod
    @torch.no_grad()
    def load(cls, path, tp: TP, device, quant="int6", group_k=GROUP_K, quant_head="int8", keep_int8=(), verbose=True):
        """This rank's shard, one layer at a time (lazy tensors -> GPU -> quantised there), as RWKV7TP.load."""
        from .weights import open_weights
        sd = open_weights(path)
        cfg = cls.config_of(sd, path)
        m = cls(cfg, tp, device)
        dev, bf = m.device, torch.bfloat16
        D, N, r = m.C, m.N, tp.rank
        ly0 = m.layers[0]
        Cl, Ckl, Fl = ly0.Cl, ly0.Ckl, ly0.Fl
        cs = slice(r * Cl, (r + 1) * Cl)             # this rank's query-head channels
        ks = slice(r * Ckl, (r + 1) * Ckl)           # ... and key/value-head channels
        fs = slice(r * Fl, (r + 1) * Fl)
        g = lambda k: sd[k]
        to = lambda t: t.to(dev, dtype=bf).contiguous()
        q_att = "int8" if (quant == "int6" and "att" in keep_int8) else quant
        q_ffn = "int8" if (quant == "int6" and "ffn" in keep_int8) else quant
        for i, ly in enumerate(m.layers):
            p = f"layers.{i}."
            a = p + "self_attn."
            ly.register_buffer("ln1_w", to(g(p + "input_layernorm.weight")))
            ly.register_buffer("ln2_w", to(g(p + "post_attention_layernorm.weight")))
            ly.register_buffer("x_mix", torch.cat([to(g(a + "x_" + c).reshape(1, D)) for c in "rkvwag"]).view(6, 1, D))
            ly.W_r = QW(to(g(a + "receptance.weight")[cs].t()), q_att, group_k)
            ly.W_kv = QW(torch.stack([to(g(a + n_ + ".weight")[ks].t()) for n_ in ("key", "value")]), q_att, group_k)
            ly.W_out = QW(to(g(a + "output.weight")[:, cs].t()), q_att, group_k)
            ly.register_buffer("conv_w", torch.cat([to(g(a + "conv_r.weight")[cs]), to(g(a + "conv_k.weight")[ks]),
                                                    to(g(a + "conv_v.weight")[ks])]).t().contiguous())      # (Kc, Cc)
            # LoRA stays bf16, as in RWKV7TP (the decay / gate LoRAs are sensitive to quantisation)
            for nm, sl in (("w", cs), ("a", cs), ("v", ks), ("g", cs)):
                ly.register_buffer(nm + "1", to(g(a + nm + "1")))
                ly.register_buffer(nm + "2", to(g(a + nm + "2")[:, sl]))
            ly.register_buffer("b_w", to(g(a + "w0").reshape(-1)[cs]).view(1, Cl))
            ly.register_buffer("b_a", to(g(a + "a0").reshape(-1)[cs]).view(1, Cl))
            ly.register_buffer("b_v", to(g(a + "v0").reshape(-1)[ks]).view(1, Ckl))
            ly.register_buffer("r_norm", to(g(a + "r_norm"))); ly.register_buffer("k_norm", to(g(a + "k_norm")))
            f = p + "mlp."
            ly.W_gu = QW(torch.cat([to(g(f + "gate_proj.weight")[fs].t()), to(g(f + "up_proj.weight")[fs].t())], dim=1),
                         q_ffn, group_k)
            ly.W_down = QW(to(g(f + "down_proj.weight")[:, fs].t()), q_ffn, group_k)
            torch.cuda.empty_cache()
        m.load_embedding(g("embed_tokens.weight"), quant)      # per row when quantised, as RWKV7TP
        m.register_buffer("ln_out_w", to(g("norm.weight")))
        m.register_buffer("inv_freq", (1.0 / (cfg["rope_theta"] ** (torch.arange(0, N, 2, dtype=torch.float32) / N))).to(dev))
        if m.has_head:
            qh = m.head_quant(quant, quant_head)
            m.head = QW(to(g("lm_head.weight").t()), qh, group_k)
        del sd
        torch.cuda.empty_cache()
        if verbose:
            gb = sum(b.numel() * b.element_size() for b in m.buffers()) / 1e9
            print(f"[rank {tp.rank}] {os.path.basename(str(path).rstrip('/'))}: cxa07X L{m.L} D{m.C} H{m.H}/{m.Hkv} N{m.N} "
                  f"F{m.F} V{m.V} conv{m.Kc}, tp {tp.world} (heads {m.Hl}/rank), quant {quant}"
                  + (f" (int8: {','.join(keep_int8)})" if keep_int8 and quant == 'int6' else "")
                  + f", weights {gb:.2f} GB on {dev}", flush=True)
        return m

    # ---- state pool ----------------------------------------------------- #
    def alloc_slots(self, S, state_dtype="fp32", log_cap=0):
        dev, bf = self.device, torch.bfloat16
        self.slots = S
        self.wkv = torch.zeros(self.L, S, self.Hl, self.N, self.N, device=dev, dtype=self._state_dtype(state_dtype))
        self.att_shift = torch.zeros(self.L, S, self.C, device=dev, dtype=bf)
        self.conv = torch.zeros(self.L, S, self.Kc - 1, self.layers[0].Cc, device=dev, dtype=bf)
        self.pos = torch.zeros(1, S, device=dev, dtype=torch.long)       # (1, S): next position of the row (RoPE)
        self._alloc_log(S, log_cap)
        return self.state_bytes_per_slot() * S

    def state_bytes_per_slot(self):
        return (self.L * (self.Hl * self.N * self.N * self.wkv.element_size() + self.C * 2 + (self.Kc - 1) * self.layers[0].Cc * 2) + 8
                + self._log_bytes())

    def _pool(self):
        return (self.wkv, self.att_shift, self.conv, self.pos) + ((*self.log, self.nlog) if self.log_cap else ())

    # ---- forward -------------------------------------------------------- #
    def _rope(self, pos):
        """pos (B, T) long -> cos, sin (B, T, 1, N) bf16 (computed in fp32, as transformers' LlamaRotaryEmbedding)."""
        if self.nope:
            one = torch.ones(*pos.shape, 1, self.N, device=pos.device, dtype=torch.bfloat16)
            return one, torch.zeros_like(one)
        fr = pos.float().unsqueeze(-1) * self.inv_freq
        emb = torch.cat((fr, fr), dim=-1)
        return emb.cos().to(torch.bfloat16).unsqueeze(2), emb.sin().to(torch.bfloat16).unsqueeze(2)

    def _norm_out(self, x):
        return _rms(x, self.ln_out_w, self.eps)

    def draft_embed(self, ids):
        """the drafter's token input: the raw embedding (its own LayerNorm follows)"""
        return self.embed(ids)

    def forward_decode(self, ids, B, rec=None):
        """One token for slots [0, B). Updates the pool in place. -> final hidden (B, D) after the output norm."""
        x = self.embed(ids).view(B, 1, self.C)
        cos, sin = self._rope(self.pos[0, :B].view(B, 1))
        v_first = None
        cnt = self._log_begin(B, 1) if self.log_cap else None
        for i, (fa, ff) in enumerate(self._layer_fns(B)):
            if cnt is None:
                out, v_first, _, ns, nc = fa(x, v_first, self.wkv[i, :B], self.att_shift[i, :B], self.conv[i, :B], cos, sin,
                                             inplace=True)
            else:
                out, v_first, _, ns, nc = fa(x, v_first, self.wkv[i, :B], self.att_shift[i, :B], self.conv[i, :B], cos, sin,
                                             lazy=self._log_rows(i, B, cnt))
            self.tp.all_reduce(out)
            x, fo = ff(x, out)
            self.tp.all_reduce(fo)
            x = x + fo
            self.att_shift[i, :B].copy_(ns); self.conv[i, :B].copy_(nc)      # the wkv state was advanced in place
            if i in self.tap_layers:
                self._tap_out[i] = x[:, -1]
        self.pos[0, :B] += 1
        if cnt is not None:
            self.nlog[0, :B] = cnt + 1
        return self._norm_out(x[:, -1])

    def _packed_index(self, cu_seqlens, Nn):
        """Gather indices for a packed chunk of Nn sequences (sumT rows): where each row finds its previous rows.
        Sources are cat([rows (sumT), old state rows]): the token shift has one old row per sequence, the conv
        Kc-1 (oldest first)."""
        Kc = self.Kc
        cu = cu_seqlens.long()
        starts, lens = cu[:-1], cu[1:] - cu[:-1]
        sumT = int(cu[-1])
        dev = cu.device
        seq = torch.repeat_interleave(torch.arange(Nn, device=dev), lens)
        p = torch.arange(sumT, device=dev)
        t = p - starts[seq]                                              # position inside this chunk
        conv = []
        for d in range(1, Kc):                                           # row t-d: in the chunk, or old conv row Kc-1+t-d
            conv.append(torch.where(t >= d, p - d, sumT + seq * (Kc - 1) + (Kc - 1) + t - d))
        j = torch.arange(Kc - 1, device=dev).view(1, -1)                 # new conv rows = the last Kc-1 of [old rows; chunk]
        e = lens.view(-1, 1) - (Kc - 1) + j
        s_ = torch.arange(Nn, device=dev).view(-1, 1)
        conv_new = torch.where(e >= 0, starts.view(-1, 1) + e, sumT + s_ * (Kc - 1) + (Kc - 1) + e).reshape(-1)
        return {"shift": torch.where(t >= 1, p - 1, sumT + seq), "conv": conv, "conv_new": conv_new,
                "last": cu[1:] - 1, "seq": seq, "t": t, "lens": lens}

    def forward_prefill(self, ids, cu_seqlens, slots, fresh, logits_positions=None, taps=(), h_positions=None):
        """Packed prefill of N sequences into `slots` (see RWKV7TP.forward_prefill); fresh rows start from the
        zero state at position 0, the others continue their slot (chunked prefill)."""
        Nn = slots.numel()
        if self.log_cap and bool((self.nlog[0].index_select(0, slots[~fresh]) > 0).any()):
            self.flush_state()                  # a row that decoded is continued by a prefill (not the engine's order)
        if fresh.any():
            self.reset_slots(slots[fresh])
        pk = self._packed_index(cu_seqlens, Nn)
        cos, sin = self._rope((self.pos[0].index_select(0, slots)[pk["seq"]] + pk["t"]).view(1, -1))
        x = self.embed(ids).view(1, -1, self.C)
        v_first = None
        tapped = {}
        for i, ly in enumerate(self.layers):
            out, v_first, nw, ns, nc = ly.part_att(x, v_first, self.wkv[i].index_select(0, slots),
                                                   self.att_shift[i].index_select(0, slots),
                                                   self.conv[i].index_select(0, slots), cos, sin, cu_seqlens, pk)
            self.tp.all_reduce(out)
            x, fo = ly.part_ffn(x, out)
            self.tp.all_reduce(fo)
            x = x + fo
            self.wkv[i].index_copy_(0, slots, nw); self.att_shift[i].index_copy_(0, slots, ns)
            self.conv[i].index_copy_(0, slots, nc)
            if i in taps and h_positions is not None:
                tapped[i] = x[0].index_select(0, h_positions)
        self.pos[0].index_add_(0, slots, pk["lens"])
        pos = logits_positions if logits_positions is not None else pk["last"]
        h = self._norm_out(x[0].index_select(0, pos))
        if h_positions is None:
            return h
        return h, torch.cat([self._norm_out(x[0].index_select(0, h_positions))] + [tapped[l] for l in taps], -1)

    # ---- speculative decoding: verify T tokens per row, then roll back to n[b] ------------------------- #
    def forward_verify(self, ids, B, taps=()):
        """ids (B, T) long for slots [0, B). Reads the pool, does NOT write it (rollback does).
        -> (hidden (B, T, D) after the output norm, H (B, T, D*(1+len(taps))) drafter inputs, rec)."""
        T = ids.shape[1]
        x = self.embed(ids).view(B, T, self.C)
        cos, sin = self._rope(self.pos[0, :B].view(B, 1) + torch.arange(T, device=self.device).view(1, T))
        v_first = None
        rec = {"wkv": [], "att_in": [], "conv": []}
        tapped = {}
        fns = next(iter(self._compiled.values()), None) or [(ly.part_att, ly.part_ffn) for ly in self.layers]
        cnt = self._log_begin(B, T) if self.log_cap else None      # delta log: the T tokens go to the log, uncommitted
        for i, (fa, ff) in enumerate(fns):
            out, v_first, ins, xln, xp = fa(x, v_first, self.wkv[i, :B], self.att_shift[i, :B], self.conv[i, :B],
                                            cos, sin, want_rec=True, lazy=None if cnt is None else self._log_rows(i, B, cnt))
            self.tp.all_reduce(out)
            x, fo = ff(x, out)
            self.tp.all_reduce(fo)
            x = x + fo
            rec["wkv"].append(ins); rec["att_in"].append(xln); rec["conv"].append(xp)
            if i in taps:
                tapped[i] = x
        h = self._norm_out(x)
        H = torch.cat([h] + [tapped[l] for l in taps], -1) if taps else h
        return h, H, rec

    def rollback(self, rec, n, B):
        """Pool slots [0, B) := state after the first n[b] tokens of the verify (1 <= n <= T): the wkv recurrence
        is replayed from the pool's incoming state over the first n[b] recorded steps (kernels/wkv7.wkv7_replay),
        the token shift is the recorded input at n-1, the conv rows are the Kc-1 pre-conv rows before position n
        (old rows included when n < Kc-1), and the position advances by n."""
        n = n.to(self.device).long()
        Kc, Cc = self.Kc, self.layers[0].Cc
        si = (n - 1).view(B, 1, 1).expand(B, 1, self.C)
        ci = (n.view(B, 1) + torch.arange(Kc - 1, device=self.device).view(1, -1)).view(B, Kc - 1, 1).expand(B, Kc - 1, Cc)
        if self.log_cap:                        # delta log: the verify's tokens are in the log; n of them now count
            self.nlog[0, :B] += n
        for i, ins in enumerate(rec["wkv"]):
            if not self.log_cap:
                wkv7_replay(*(t[:B] for t in ins), self.wkv[i, :B], n, self.Hl, self.N)
            self.att_shift[i, :B].copy_(rec["att_in"][i][:B].gather(1, si).squeeze(1))
            self.conv[i, :B].copy_(rec["conv"][i][:B].gather(1, ci))
        self.pos[0, :B] += n
