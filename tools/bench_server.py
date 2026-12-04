#!/usr/bin/env python3
"""Throughput of a running server under concurrent load (stdlib only).

For each concurrency level C: C clients send chat requests back to back for --seconds (each a different prompt,
max_tokens --max-tokens, sampled), then the level reports
  total completion tokens / wall time, requests finished, time to first token (median / p95), per-request tok/s (median)
and the engine's own view from /api/status while loaded (decoding / prefilling / parked / waiting rows, MTP tokens
per step, VRAM at start).

  python tools/bench_server.py [--url http://localhost:8000] [--c 1,8,32,64,128] [--seconds 30] [--max-tokens 200]
                               [--prompt-tokens 0] [--greedy] [--thinking]
--prompt-tokens N pads every prompt with about N tokens of text (prefill load).
"""
import argparse, json, random, threading, time, urllib.request

TOPICS = ["日本の四季について説明してください。", "Explain how a refrigerator works.", "Pythonで二分探索を実装し、計算量を説明してください。",
          "What were the main causes of the French Revolution?", "次の英文を日本語に翻訳してください。\nThe committee decided to postpone the vote until next week.",
          "東京から大阪への移動手段を比較してください。", "Write a short story about a lighthouse keeper.", "機械学習における過学習とは何ですか？対策も教えてください。",
          "Summarise the plot of Romeo and Juliet in five sentences.", "健康的な朝食のメニューを三つ提案してください。", "Explain the difference between TCP and UDP.",
          "江戸時代の文化について教えてください。", "How does photosynthesis work?", "Rustの所有権について初心者向けに説明してください。",
          "Describe the water cycle for a ten year old.", "効果的な時間管理の方法を五つ挙げてください。"]
FILL = "これは負荷試験のための埋め草の文章です。The quick brown fox jumps over the lazy dog. "


def get(url):
    with urllib.request.urlopen(url, timeout=30) as r:
        return json.loads(r.read())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8000"); ap.add_argument("--c", default="1,8,32,64")
    ap.add_argument("--seconds", type=float, default=30); ap.add_argument("--max-tokens", type=int, default=200)
    ap.add_argument("--prompt-tokens", type=int, default=0); ap.add_argument("--greedy", action="store_true")
    ap.add_argument("--thinking", action="store_true"); ap.add_argument("--key", default="")
    a = ap.parse_args()
    st = get(a.url + "/api/status")
    info = st.get("info") or {}
    print(f"model {info.get('model')}  quant {info.get('quant')}  tp {info.get('tp')}  replicas {info.get('replicas', 1)}  "
          f"decode rows {info.get('decode_slots')}  prefill rows {info.get('prefill_slots')}  state {info.get('state_dtype')}  "
          f"mtp {bool(info.get('mtp'))}  VRAM rank0 {info.get('vram_gb', 0):.1f} GB", flush=True)
    pad = ""
    if a.prompt_tokens:
        n = get_tokens(a, FILL)
        pad = FILL * max(1, a.prompt_tokens // max(n, 1)) + "\n\n"
    hdr = {"Content-Type": "application/json"}
    if a.key:
        hdr["Authorization"] = "Bearer " + a.key
    print(f"{'clients':>8}{'tok/s':>9}{'requests':>9}{'TTFT p50':>10}{'p95':>8}{'req tok/s':>10}{'prompt':>8}   engine (decoding/prefilling/parked/waiting, MTP tok/step)")
    for C in [int(x) for x in a.c.split(",") if x]:
        stop_at = time.time() + a.seconds
        res, lock, seen = [], threading.Lock(), []

        def client(i):
            rng = random.Random(i * 7919 + C)
            while time.time() < stop_at:
                body = {"messages": [{"role": "user", "content": pad + rng.choice(TOPICS) + f" (#{rng.randint(0, 10 ** 6)})"}],
                        "max_tokens": a.max_tokens, "thinking": a.thinking}
                if a.greedy:
                    body["temperature"] = 0
                else:
                    body.update(temperature=0.7, top_p=0.9)
                t0 = time.time()
                try:
                    req = urllib.request.Request(a.url + "/v1/chat/completions", data=json.dumps(body).encode(), headers=hdr)
                    with urllib.request.urlopen(req, timeout=900) as r:
                        d = json.loads(r.read())
                except Exception as e:
                    with lock:
                        res.append(("err", str(e)[:100]))
                    time.sleep(0.2)
                    continue
                with lock:
                    res.append((time.time(), d["usage"]["completion_tokens"], d["rwkv"]["ttft_s"], d["rwkv"]["tok_s"], d["usage"]["prompt_tokens"]))

        def watch():
            while time.time() < stop_at:
                time.sleep(1.0)
                try:
                    s = get(a.url + "/api/status").get("stats") or {}
                    seen.append(s)
                except Exception:
                    pass
        t0 = time.time()
        ths = [threading.Thread(target=client, args=(i,)) for i in range(C)] + [threading.Thread(target=watch)]
        for t in ths: t.start()
        for t in ths: t.join()
        wall = time.time() - t0                                   # includes the requests still running at the deadline
        ok = [r for r in res if r[0] != "err"]
        errs = [r for r in res if r[0] == "err"]
        toks = sum(r[1] for r in ok)
        tt = sorted(r[2] for r in ok if r[2] is not None)
        rs = sorted(r[3] for r in ok if r[3])
        mid = seen[len(seen) // 3:] or seen or [{}]
        avg = lambda k: sum((s.get(k) or 0) for s in mid) / len(mid)
        mt = [s.get("mtp_tok_per_step") for s in mid if s.get("mtp_tok_per_step")]
        pq = lambda v, q: v[min(len(v) - 1, int(len(v) * q))] if v else float("nan")
        print(f"{C:>8}{toks / wall:>9.0f}{len(ok):>9}{pq(tt, 0.5):>9.2f}s{pq(tt, 0.95):>7.2f}s{pq(rs, 0.5):>10.1f}"
              f"{(sum(r[4] for r in ok) / max(1, len(ok))):>8.0f}   {avg('decoding'):.0f}/{avg('prefilling'):.0f}/{avg('parked'):.0f}/{avg('waiting'):.0f}"
              f"  engine tok/s {avg('tok_s'):.0f}  busy decode {avg('busy_decode') * 100:.0f}% prefill {avg('busy_prefill') * 100:.0f}%"
              f" ({avg('prefill_passes_s'):.0f} passes/s)" + (f"  MTP {sum(mt) / len(mt):.2f}" if mt else "")
              + (f"   ERRORS {len(errs)}: {errs[0][1]}" if errs else ""), flush=True)


def get_tokens(a, text):
    req = urllib.request.Request(a.url + "/api/tokenize", data=json.dumps({"text": text}).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read())["tokens"]


if __name__ == "__main__":
    main()
