# -*- coding: utf-8 -*-
"""What the front needs to know about the running model: tokenizer, chat template, output format, stop tokens.

    RWKV-7 G1 (world vocabulary, 65536 tokens)   the built-in TRIE tokenizer, <think> reasoning, token 0 ends a text
    models with their own tokenizer.json          the Hugging Face `tokenizers` file, the model's eos token ids;
                                                  a Harmony chat format (<|channel|>analysis / final / commentary)
                                                  is detected from the template and parsed by parse.HarmonyParser

No torch / CUDA here (the front process never loads them).
"""

from __future__ import annotations

import os

from .chat import Detok
from .parse import HarmonyParser, StreamParser
from .template import ChatTemplate
from .weights import model_dir, read_json

WORLD_VOCAB = 65536
_world = None


def world_tokenizer():
    global _world
    if _world is None:
        from .tokenizer import RWKVTokenizer
        _world = RWKVTokenizer()
    return _world


class HFTokenizer:
    """tokenizer.json through the `tokenizers` library. Special tokens are kept as text in both directions
    (a rendered chat prompt contains them, and the output parser reads them)."""

    def __init__(self, path):
        from tokenizers import Tokenizer
        self.tk = Tokenizer.from_file(path)
        self.special = set(self.tk.get_added_tokens_decoder().keys())

    def encode(self, text):
        return self.tk.encode(text, add_special_tokens=False).ids

    def decode(self, ids):
        d = HFDetok(self)
        return d.push(list(ids)) + d.flush()


class HFDetok:
    """Token ids -> text pieces for an HFTokenizer.

    SentencePiece-style tokenizers mark a word start with '▁' and drop that marker at the start of every text
    segment (the text between two special tokens), so decoding has to follow the same segments: each one is
    decoded on its own, and a segment that continues earlier text (the prompt, or text already emitted) keeps its
    leading space. A piece is only emitted when it ends on a complete character (byte-fallback tokens)."""

    HOLD = 8          # tokens of an incomplete character held back before giving up on it
    COMPACT = 64      # tokens after which an emitted segment is cut (decode cost stays linear)

    def __init__(self, tok: HFTokenizer):
        self.tok = tok
        self.seg, self.mid, self.sent, self.held = [], True, 0, 0     # mid: the segment continues earlier text

    def _text(self):
        if not self.seg:
            return ""
        tk = self.tok.tk
        s = tk.decode(self.seg, skip_special_tokens=False)
        if self.mid and (tk.id_to_token(self.seg[0]) or "").startswith("▁"):
            s = " " + s                                               # the decoder dropped it as a segment start
        return s

    def push(self, ids) -> str:
        out = []
        for i in ids:
            if i in self.tok.special:
                out.append(self.flush())
                out.append(self.tok.tk.id_to_token(i) or "")
                self.mid = False
                continue
            self.seg.append(i)
            s = self._text()
            if s.endswith("�") and self.held < self.HOLD:
                self.held += 1
                continue
            out.append(s[self.sent:]); self.sent, self.held = len(s), 0
            if len(self.seg) >= self.COMPACT:
                self.seg, self.mid, self.sent = [], True, 0
        return "".join(out)

    def flush(self) -> str:
        s = self._text()[self.sent:]
        self.seg, self.sent, self.held = [], 0, 0
        return s


def _eos_ids(d):
    for name in ("generation_config.json", "config.json"):
        e = (read_json(d, name) or {}).get("eos_token_id")
        if e is not None:
            return [int(x) for x in (e if isinstance(e, (list, tuple)) else [e])]
    return None


class Frontend:
    """kind: 'g1' (RWKV world vocabulary) | 'harmony' | 'hf' (own tokenizer, no known channel format)."""

    def __init__(self, kind, tokenizer, template, stop_token_ids=None):
        self.kind, self.tokenizer, self.template, self.stop_token_ids = kind, tokenizer, template, stop_token_ids

    @classmethod
    def load(cls, model_path, template_setting="auto"):
        d = model_dir(model_path) if model_path else None
        tj = os.path.join(d, "tokenizer.json") if d else None
        vocab = (read_json(d, "config.json") or {}).get("vocab_size") if d else None
        if not (tj and os.path.isfile(tj)) or vocab in (None, WORLD_VOCAB):
            return cls("g1", world_tokenizer(), ChatTemplate.load(model_path, template_setting))
        tok = HFTokenizer(tj)
        tc = read_json(d, "tokenizer_config.json") or {}
        bos = tc.get("bos_token")
        bos = bos.get("content") if isinstance(bos, dict) else bos
        tmpl = ChatTemplate.load(model_path, template_setting)
        tmpl.bos_token = bos or ""
        harmony = "<|channel|>" in tmpl.source and tok.tk.token_to_id("<|channel|>") is not None
        return cls("harmony" if harmony else "hf", tok, tmpl, _eos_ids(d))

    def detok(self):
        return HFDetok(self.tokenizer) if isinstance(self.tokenizer, HFTokenizer) else Detok(self.tokenizer)

    def default_stops(self):
        """stop strings for the STOP setting 'auto': the G1 turn separator; none for models with their own format"""
        return ["\n\nUser:"] if self.kind == "g1" else []

    def template_kwargs(self, thinking, reasoning_effort=None):
        """extra template variables. Harmony has an effort level (low / medium / high) in its system message: a
        request's reasoning_effort is passed through, else thinking on / off maps to medium / low. The model
        writes an analysis message at every level (it is returned as reasoning); opening the final channel in
        the prompt to skip it was tried and made the model run on without ending its turn."""
        if self.kind != "harmony":
            return {}
        eff = str(reasoning_effort).lower() if reasoning_effort is not None else ""
        if eff not in ("low", "medium", "high"):
            eff = "medium" if thinking else "low"
        return {"reasoning_effort": eff}

    def parser(self, prefix, tools, cont=False):
        if self.kind == "harmony":
            return HarmonyParser(tools, cont=cont)
        if cont:
            return StreamParser("", tools, reasoning=False, lstrip=False)
        return StreamParser(prefix, tools)
