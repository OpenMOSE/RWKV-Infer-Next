<p align="center"><img src="logo.png" alt="RWKV-Infer-Next — tensor parallel · MTP" width="720"></p>

# RWKV-Infer-Next

An inference server for RWKV-7 text models, built for multi-GPU throughput: tensor parallelism, continuous
batching on CUDA graphs, int6 weights and MTP speculative decoding, behind an OpenAI-compatible API with a WebUI.

- **Models**: Hugging Face style model folders (`model.safetensors.index.json` + shards, `config.json`,
  `chat_template.jinja`), a single `.safetensors`, or a plain RWKV-7 `.pth`. Loaded lazily, one tensor at a time.
- **Other architectures**: `cxa07X` models, i.e. a Llama-family model whose attention layers were replaced by an
  RWKV-7 time-mix (e.g. `llm-jp-4.1-8b-thinking-cxa07X-RWKV`), with the model's own tokenizer (`tokenizer.json`) and
  Harmony chat format. See [cxa07X models](#cxa07x-models).
- **Chat templates**: the model's own `chat_template.jinja` (or `tokenizer_config.json`'s `chat_template`), rendered byte-for-byte like transformers'
  `apply_chat_template` (checked against transformers itself). A built-in RWKV-7 G1 template is used for checkpoints
  without one.
- **Thinking**: per request (`thinking`, `chat_template_kwargs.thinking` / `enable_thinking`, `reasoning_effort`) or
  by default; the reasoning is returned in `reasoning_content` (or inline as `<think>…</think>`).
- **Tool calls**: OpenAI `tools` / `tool_choice`, `tool_calls` in responses (streamed too), `role: tool` results, parallel calls.
- **Tensor parallel**: time-mix split by heads, channel-mix by FFN columns, two all-reduces per layer.
- **Continuous batching**: a slot pool of recurrent states, chunked prefill interleaved with decoding, one CUDA graph replay per decode step.
- **Quantisation**: int6 (default), int8, fp8 or bf16, weight-only. Quantised block by block on the GPU, so the bf16 model never has to fit.
  Under int6 / int8 the head is int8 and the embedding table per-row int8; the LoRA projections stay bf16.
  fp8 stores E4M3 bytes and, for many rows, uses the GPU's native FP8 GEMM. See [FP8](#fp8).
- **Replicas**: `REPLICAS` independent copies of the model, one per GPU (or per TP group), behind one API.
- **Separate prefill and decode batches**: `PREFILL_BATCH` extra rows where prompts are prefilled while the decode batch is full.
- **MTP speculative decoding**: optional sidecar; the whole speculative step is one CUDA graph per GPU. The output distribution is unchanged.
- **WebUI**: chat (conversations, search, export/import, edit & resend, regenerate, collapsible reasoning, presets) and a
  settings / status page that edits `.env` and restarts the engine.
- **No rwkvfla**: every kernel (WKV recurrence, int6 / int8 GEMM) is in `rwkv_next/kernels/` (Triton, standard `tl.*` only).

## Quick start

```bash
pip install -r requirements.txt          # torch (CUDA), triton, fastapi, uvicorn, jinja2, safetensors, huggingface_hub, tokenizers

# one command: download the model from Hugging Face (once), fetch its MTP sidecar, serve on :8000
python -m rwkv_next --model RWKV/RWKV7-G1l-2.9B-20261031 --tp 1                    # one GPU (5.1 GB)
python -m rwkv_next --model RWKV/RWKV7-G1l-7.2B-20261031 --tp 1                    # one 16 GB GPU (9.4 GB)
python -m rwkv_next --model RWKV/RWKV7-G1l-13.3B-20261031 --tp 1 --max-batch 16    # one 16 GB GPU (14.6 GB)
python -m rwkv_next --model RWKV/RWKV7-G1l-13.3B-20261031 --tp 2                   # two GPUs (~9.5 GB each)

# WebUI: http://localhost:8000/ui     API: http://localhost:8000/v1/chat/completions
python -m rwkv_next --stop               # stop the server started from this directory (PID file)
```

| Option | Meaning |
|---|---|
| `--model` | a Hugging Face repository id (`org/name`, optionally `@revision`) or a local folder / file |
| `--tp`, `--devices` | the number of GPUs, and which ones |
| `--quant` | `int6` (default), `int8`, `fp8`, `bf16` |
| `--replicas` | independent copies of the model, each on its own `--tp` GPUs |
| `--prefill-batch`, `--state-dtype`, `--state-log` | rows reserved for prefill; how the WKV state is stored (`fp32`, `bf16`); delta log length (tokens) |
| `--mtp` | `auto` (default), `off`, or a path / repository |
| `--mtp-force` | use a sidecar trained for another model: the closest one of the same width (for new releases of a 7B / 13B model without their own sidecar) |
| `--host`, `--port`, `--max-batch` | |

The options are shortcuts for `RWKV_*` settings. Everything can also live in `.env`: `cp .env.example .env`, or the WebUI's Settings page.
- **Models** are downloaded once into the Hugging Face cache (`HF_HOME`). `HF_TOKEN` is used for gated repositories, and `HF_HUB_OFFLINE=1` uses only the cache.
- **MTP sidecars** come from the model folder (`mtp/`) or, when it has none, from `RWKV_MTP_REPO` (default [OpenMOSE/RWKV7-MTP-Exp](https://huggingface.co/OpenMOSE/RWKV7-MTP-Exp)). Only the folder for the loaded model is downloaded. Without a matching sidecar, the engine runs without MTP.

```bash
curl http://localhost:8000/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "messages": [{"role": "user", "content": "What is the weather in Tokyo?"}],
  "tools": [{"type": "function", "function": {"name": "get_weather",
             "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}],
  "thinking": false
}'
```

## API

| Endpoint | |
|---|---|
| `POST /v1/chat/completions` | messages (system / user / assistant with `tool_calls` / tool), `tools`, `tool_choice` (`auto`, `none`, a named function), `stream`, `temperature`, `top_p`, `top_k`, `min_p`, `presence_penalty`, `frequency_penalty`, `penalty_decay`, `max_tokens`, `stop`, thinking switches, `continue_final_message` (write on from the end of a final assistant message) |
| `POST /v1/completions` | raw prompt completion (no template, no default stop) |
| `GET /v1/models` | the loaded model |
| `GET /api/status` | engine state, speed, slots, chat template, MTP |
| `GET /api/settings` | the settings schema and values (secrets blanked) |
| `PUT /api/settings`, `POST /api/engine/restart`, `POST /api/engine/stop`, `GET /api/files` | change settings / control the engine / file picker (localhost only unless `RWKV_ALLOW_REMOTE_SETTINGS=1`) |
| `POST /api/tokenize` | token count of a text or of rendered `messages` (`return_prompt: true` also returns the prompt) |

With `RWKV_API_KEY` set, `/v1/*`, `/api/tokenize` and `GET /api/settings` need `Authorization: Bearer <key>` (the WebUI asks
for the key once and keeps it in the browser). `/api/status` stays open for health checks. Engine-side failures of a
non-streaming request return HTTP 503; a streamed request ends with an `error` event.

Responses carry `rwkv: {ttft_s, tok_s, thinking}` next to `usage`.

**Thinking** is on when the request asks for it in any of these forms, else `RWKV_THINKING_DEFAULT` applies:
`"thinking": true`, `"chat_template_kwargs": {"thinking": true}` or `{"enable_thinking": true}`, `"reasoning_effort": "low|medium|high"`
(`"none"` turns it off). With the G1 template the assistant turn starts with `Assistant: <think` (on) or
`Assistant: <think></think>\n` (off). Reasoning from earlier assistant turns is not sent back to the model.

**Tool calls**: the template lists the tools and asks for a fenced ```` ```json {"name": ..., "arguments": {...}} ``` ```` block;
the parser also accepts `<tool_call>{...}</tool_call>` and a bare JSON object. Only functions that were offered become
`tool_calls` (arguments as a JSON string, `finish_reason: "tool_calls"`); anything else stays content. While streaming, a
block is held back until it is complete, so it never leaks into `content`.

## Settings

Every setting is `RWKV_<NAME>` in `.env` (or the process environment, which wins and shows as locked in the UI). The WebUI
writes `.env`; settings marked *restart* apply at the next engine restart (the HTTP server stays up), `HOST` / `PORT` when the
server process is restarted, the others immediately.

| Group | Keys |
|---|---|
| Model | `MODEL_PATH`, `MODEL_NAME`, `QUANT` (int6 / int8 / fp8 / bf16), `INT6_KEEP_INT8` (att / ffn), `QUANT_GROUP_K`, `FP8_NATIVE` (auto / rows / off), `FP8_ACT_TERMS` (2 / 1) |
| Parallelism | `TP`, `REPLICAS`, `DEVICES` |
| Engine | `MAX_BATCH` (decode rows), `PREFILL_BATCH` (prefill rows), `STATE_DTYPE` (fp32 / bf16), `STATE_LOG` (delta log tokens, 0 = off), `GRAPH_BATCH_SIZES` (list with ranges, `auto` or `all`), `COMPILE`, `PREFILL_CHUNK`, `PREFILL_CHUNK_BUSY`, `PREFILL_INTERVAL_MS`, `MAX_PROMPT_TOKENS` |
| MTP | `MTP_PATH` (`auto` / path / HF repo / empty or `off`), `MTP_REPO` (sidecar repository for `auto`, default `OpenMOSE/RWKV7-MTP-Exp`), `MTP_FORCE` (use the closest sidecar of another model), `MTP_K` (drafts by batch size, e.g. `4:3,16:2,0:0`), `MTP_DRAFT_VOCAB` |
| Chat | `CHAT_TEMPLATE` (`auto` / `builtin` / path), `THINKING_DEFAULT`, `REASONING_FORMAT` (separate / inline), `SYSTEM_PROMPT`, `STOP` |
| Sampling defaults | `TEMPERATURE`, `TOP_P`, `TOP_K`, `MIN_P`, `PRESENCE_PENALTY`, `FREQUENCY_PENALTY`, `PENALTY_DECAY`, `MAX_TOKENS` |
| Server | `HOST`, `PORT`, `API_KEY`, `ALLOW_REMOTE_SETTINGS` |

## MTP sidecars

Full specification (drafter architecture, sidecar format, runtime protocol, measurements): [docs/mtp.md](docs/mtp.md).

An MTP sidecar is a small drafter (one gated sliding-window attention block: ~250M parameters for a 4096-wide model,
~100M for the 2560-wide 2.9B) trained for ONE base model.

**Published sidecars:** [OpenMOSE/RWKV7-MTP-Exp](https://huggingface.co/OpenMOSE/RWKV7-MTP-Exp) has sidecars, each
trained for 1.0B tokens, for these base models. They are picked automatically with `MTP_PATH=auto`.

| Base model | One 16 GB GPU, int6: no MTP → MTP | Two GPUs (TP2): no MTP → MTP |
|---|---|---|
| `RWKV/RWKV7-G1l-2.9B-20261031` | 240 → 436–443 tok/s (1.8–1.9×) | 205 → 382–403 tok/s (one GPU is faster) |
| `RWKV/RWKV7-G1l-7.2B-20261031` | 119 → 243–249 tok/s (2.0–2.1×) | 141 → 269–275 tok/s (1.9–2.0×) |
| `RWKV/RWKV7-G1l-13.3B-20261031` | 64 → 143 tok/s (2.2×, `--max-batch 16`) | 78 → 162 tok/s (2.1×) |

Single stream, mean of 6 chat prompts, greedy and sampled ([docs/mtp.md §6](docs/mtp.md#6-measured)). A sidecar repository is one folder per base model plus an `index.json`
(`rwkv_next/hub.py`).

**New models without their own sidecar:** `--mtp-force` / `RWKV_MTP_FORCE=1` picks the sidecar of the same width whose base model has the closest layer count. A layer-count mismatch only warns, and the tapped layers move to the same relative depth. A forced sidecar never changes the output, only the speed, and the speed-up depends on how close the new model is to the one the sidecar was trained on. A poorly matching sidecar can be slower than no MTP. Measured: the 7.2B sidecar forced onto the 13.3B model gave 66 tok/s against 78 tok/s without MTP.

**Packaging your own:** ship it next to the model:

```bash
python tools/export_mtp.py --sidecar mtp-....pt --model /path/to/RWKV7-G1l-7.2B-20261031
# -> /path/to/RWKV7-G1l-7.2B-20261031/mtp/mtp.safetensors + mtp.json
```

With `RWKV_MTP_PATH=auto` (the default) the engine uses `mtp/` (or a `*.mtp.safetensors` / `*.mtp.pt`) found in the model
folder. The exported meta records the base model's layer count, and a sidecar made for another model is refused
(a 7B sidecar would otherwise load on a 13B of the same width and only produce useless drafts).

## cxa07X models

A model folder whose `config.json` has `model_type` `llmjp_rwkv7x` (Llama embeddings, RMSNorm, SwiGLU MLP and RoPE;
every attention layer replaced by the cxa07X time-mix: GQA heads, a causal depthwise conv on r / k / v, the RWKV-7
state recurrence) is loaded by `rwkv_next/model_cxa.py`. It runs in the same engine: slot pool, continuous batching,
CUDA graphs, int6 / int8 / bf16, tensor parallel (`TP` must divide the key/value head count and the MLP width).

```bash
python -m rwkv_next --model /path/to/llm-jp-4.1-8b-thinking-cxa07X-RWKV --tp 1
```

- **Tokenizer**: the folder's `tokenizer.json` (Hugging Face `tokenizers`); generation ends at the model's
  `eos_token_id`s (`<|return|>`, `<|call|>`), not at token 0.
- **Chat format**: the folder's Harmony template. `analysis` messages are returned as `reasoning_content`, `final`
  as `content`, calls to `functions.NAME` as `tool_calls`. The model writes an analysis message at every effort
  level, so reasoning is returned with thinking off too; `reasoning_effort` (`low` / `medium` / `high`) is passed to
  the template, and thinking on / off without it means `medium` / `low`.
- **MTP**: supported with a sidecar trained for the model (`--mtp /path/to/sidecar`, or `mtp/` in the model
  folder). The drafter reads the raw embedding, the hidden after the final RMSNorm and the output of the sidecar's
  fuse layers; the sidecar repository `RWKV_MTP_REPO` is not searched for this architecture.
- The default stop string `\n\nUser:` only applies to RWKV-7 G1 models (`STOP=auto`).

Measured on one Radeon Pro W7900 (ROCm), llm-jp-4.1-8b-thinking-cxa07X-RWKV, 2026-12-01:

| | weights | single stream | vs bf16 on 5,062 tokens of Japanese / English text |
|---|---|---|---|
| bf16 | 17.7 GB | — | CE 2.575 |
| int8 | 9.4 GB | — | ΔCE −0.001, KL 0.002, top-1 agreement 97.9% |
| int6, `INT6_KEEP_INT8=att` | 7.9 GB | — | ΔCE +0.001, KL 0.005, top-1 agreement 96.3% |
| int6 | 7.5 GB | 50 tok/s | ΔCE +0.006, KL 0.008, top-1 agreement 95.1% |

16 concurrent requests: 382 tok/s in total (int6). `tools/test_cxa.py` compares the engine with the model's own
transformers implementation (prefill, chunked prefill, eager and graph decode; `--tp 2`, `--quant`).

With the MTP sidecar `mtp-f2` (trained for 150M tokens), same GPU, int6, sampled (temperature 0.7, top-p 0.9),
total tok/s by number of concurrent requests, 2026-12-02:

| concurrent requests | 1 | 2 | 4 | 8 | 16 |
|---|---|---|---|---|---|
| no MTP | 48 | 64 | 145 | 184 | 350 |
| MTP, `MTP_K=4:3,16:2,0:0` (default) | 64 | 78 | 149 | 219–227 | 277–281 |

MTP is slower at 16 concurrent requests on this GPU; `RWKV_MTP_K=4:3,8:2,0:0` keeps it to batches of 8 or fewer.
Single stream by K: 1 → 56–59 tok/s, 2 → 54–55, 3 → 56–64, 4 → 46.
`tools/test_cxa_mtp.py` checks the main-model side and the drafter against the sidecar bundle's end-to-end vectors.

**AMD / ROCm**: the int6 kernel's `tl.dot` form is slow on Radeon (M = 2: 29 ms for the 32 layers against 18 ms at
M = 1), so on ROCm the reduction form is used up to M = 4 (20 ms at M = 2, 24 ms at M = 4);
`RWKV_INT6_RED_MAX_M` overrides the threshold (1 on CUDA).

## FP8

`QUANT=fp8` stores every large matrix as E4M3 bytes (`torch.float8_e4m3fn` encoding) with one power-of-two scale per
output column: 1.00 byte per weight. An FP8 checkpoint is stored exactly (subnormals aside). Two kernels read it:

- **few rows** (single stream, small batches: the step is weight-bandwidth bound): `kernels/fp8_gemm.py`, a Triton
  kernel that decodes the bytes in registers and multiplies in bf16. Activations stay bf16.
- **many rows** (large decode batches, prefill: compute bound): `kernels/fp8_native.py`, cuBLASLt's native
  E4M3 x E4M3 tensor-core GEMM. It needs the activations in FP8 too. With `FP8_ACT_TERMS=2` (default) each bf16
  activation is split into two FP8 values, which holds it exactly; `1` uses one value, faster and less accurate.
  `FP8_NATIVE=auto` switches above 64 rows. Needs a GPU and CUDA with FP8 GEMM kernels (checked
  at start; without them the Triton kernel is used throughout).

Measured on RTX 5080 16 GB, llm-jp-4.1-8b-thinking-cxa07X-RWKV, 2026-12-02.

Quality against bf16 (teacher-forced decoding of 8 x 1024 tokens of Japanese / English text, `tools/eval_quality.py`):

| | weights | KL(bf16 ‖ q) | top-1 agreement | ΔCE |
|---|---|---|---|---|
| int8 | 9.38 GB | 0.0018 | 97.9% | −0.000 |
| int6 | 7.53 GB | 0.0083 | 95.4% | +0.006 |
| fp8, bf16 activations | 9.15 GB | 0.0145 | 93.6% | +0.004 |
| fp8, native GEMM, 2 activation terms | 9.15 GB | 0.0149 | 93.4% | +0.005 |
| fp8, native GEMM, 1 activation term | 9.15 GB | 0.0234 | 91.4% | +0.011 |

E4M3 has 3 mantissa bits, so its error is 2.6% of each weight; int8 with group scales is closer to bf16 at the same
size, and int6 is closer at 82% of the size. What fp8 adds is the native GEMM for many rows.

Decode step, one GPU, `tools/test_tp.py --bench` (ms per step / tokens per second by batch size; fp32 state unless noted):

| rows | 1 | 16 | 32 | 64 | 128 (bf16 state) |
|---|---|---|---|---|---|
| int8 | 11.8 / 85 | 19.5 / 819 | 26.9 / 1188 | 50.7 / 1261 | — |
| int6 | 10.2 / 98 | 14.7 / 1091 | 21.8 / 1465 | 38.1 / 1679 | — |
| fp8 | 11.3 / 88 | 13.4 / 1195 | 17.1 / 1877 | 25.7 / 2489 | 30.6 / 4182 (native, 2 terms); 28.5 / 4488 (1 term) |

The int8 and int6 rows were measured before the in-place state update below (it took fp8 at 64 rows from 40.6 to
31.1 ms; the rest of fp8's gain is its kernel), so they are not a like-for-like comparison at large batch sizes.

Prefill, one GPU, one prompt of 1024 tokens: 4,342 tok/s with the Triton kernel, 6,306 with the native GEMM
(2 terms), 8,280 (1 term).

Server, two GPUs as two replicas (`QUANT=fp8 REPLICAS=2 MAX_BATCH=48 PREFILL_BATCH=8 GRAPH_BATCH_SIZES=auto
PREFILL_CHUNK=1024 PREFILL_CHUNK_BUSY=1024`, MTP on, sampled, prompts of ~100 tokens, 200 new tokens,
`tools/bench_server.py`):

| concurrent requests | 1 | 8 | 32 | 96 | 128 |
|---|---|---|---|---|---|
| total tok/s | 130 | 841 | 1824 | 2885 | 2932 |
| time to first token, median | 0.06 s | 0.07 s | 0.09 s | 0.19 s | 0.98 s |

15.0 GB of each 16 GB GPU is used at 48 + 8 rows; 56 + 8 rows ran out of memory under load.

**What limits the batch size**: this model's WKV state is 68.6 MB per row (32 layers x 32 heads x 128 x 128 fp32),
and every decode step reads and writes all of it. `STATE_DTYPE=bf16` halves that (twice the rows, less traffic), but
the state is then rounded once per token and the error builds up with the context: KL against the fp32 state 0.0018
over 1024 tokens, 0.0087 over 4096 (0.0167 in the last quarter). fp32 is the default.

**Delta log** (`STATE_LOG=8`, after the DeltaLog of BlinkDL's Albatross): the last tokens' state updates are kept
in a per-row log, a step reads the state and the log, and a row's state is rewritten only when its log is full. That
is less state traffic per step, a rollback of a speculative step that costs nothing, and a bf16 state that is rounded
once per 8 tokens instead of every token. The log costs 10.5 MB per row here.

| 2 x 4096 tokens against bf16, fp8 weights | state MB / row | KL | KL, last quarter | top-1 |
|---|---|---|---|---|
| fp32 state | 68.6 | 0.0110 | 0.0109 | 94.3% |
| bf16 state | 35.0 | 0.0183 | 0.0256 | 93.3% |
| bf16 state, `STATE_LOG=8` | 45.5 | 0.0111 | 0.0109 | 94.2% |

| decode, one GPU, ms per step / tok/s | 16 rows | 32 | 64 | 96 | 112 |
|---|---|---|---|---|---|
| fp32 state | 13.4 / 1195 | 17.1 / 1871 | 25.7 / 2493 | — | — |
| fp32 state, `STATE_LOG=8` | 13.6 / 1181 | 16.5 / 1942 | 23.6 / 2712 | — | — |
| bf16 state, `STATE_LOG=8` | 12.7 / 1257 | 15.0 / 2133 | 20.6 / 3102 | 25.3 / 3788 | 27.6 / 4053 |

So the delta log by itself is worth 8% at 64 rows (and costs 1% at 16); what it mainly buys is a bf16 state without
the drift, i.e. more rows on the same GPU. Server with `STATE_DTYPE=bf16 STATE_LOG=8 MAX_BATCH=72 PREFILL_BATCH=8`
(two replicas, otherwise as above; 15.2 GB per GPU, 88 + 8 rows did not fit):

| concurrent requests | 1 | 8 | 32 | 96 | 144 | 192 |
|---|---|---|---|---|---|---|
| total tok/s | 127 | 827 | 1841 | 3176 | 3706 | 3652 |
| time to first token, median | 0.07 s | 0.09 s | 0.10 s | 0.19 s | 0.25 s | 1.29 s |

With MTP at 1 to 16 rows the delta log changed nothing measurable (single stream 138 -> 142 tok/s per request): those
steps are bound by the GEMMs and the drafter, not by the state. Speculating at 32 rows (`MTP_K=4:3,32:2,0:0`) was
slower than not (1,039 against 1,293 tok/s on one GPU).

**Two GPUs without a fast interconnect**: two replicas serve about twice the batch throughput of `TP=2` (decode at
64 rows per GPU: 2 x 2,489 tok/s against 2,248 for TP2 at 64 rows and 2,741 at 192). TP is for models that need more
than one GPU and for single-stream speed (105 against 84 tok/s, both measured before the split-K change).

## Architecture

Details: [docs/architecture.md](docs/architecture.md)

```
front process (HTTP, WebUI, tokenizer, chat template, output parser; no CUDA)
  │  multiprocessing queues (requests / token batches)
rank 0 (scheduler, sampler, MTP drafter, its model shard)
  │  shared-memory command channel: every model call of rank 0 is replayed by the other ranks, in order
ranks 1..N-1 (model shards)
  └─ NCCL all-reduce (2 per layer, inside the CUDA graphs)
```

- State pool layout: decoding rows at `[0, nd)`, rows in prefill take slots from the top, so graph padding only touches free slots.
- A speculative step is one CUDA graph per rank: draft → NCCL broadcast of the drafts → verify (compiled) → in-graph
  sampling at every position → broadcast of the accepted counts → rollback (WKV replay of the kept steps) → drafter commit.
  Workers never sync with the host; rank 0 once per step.
- Ranks stay in lockstep (rank 0 syncs every step to sample). Letting one rank run many steps ahead through a mix of
  graphed and eager collectives was seen to hang NCCL's shared-memory transport.

## Measured (2 PCIe GPUs without P2P, G1 7.2B, 2026-11-07)

| Decode tok/s | B=1 | B=4 | B=16 | B=32 | B=64 |
|---|---|---|---|---|---|
| int6, TP1 | 114 | 407 | 1319 | 2155 | — |
| int6, TP2 | **142** | **500** | **1453** | 2103 | **2608** |
| bf16, TP2 | 86 | 292 | 979 | 1652 | 2266 |

- int6 + MTP, single stream: see [MTP sidecars](#mtp-sidecars) (G1l 7.2B with the 1.0B-token sidecar: 269–275 tok/s on TP2, plain ~141).
- int6 quality vs bf16 on G1 7.2B: ΔCE +0.008, top-1 agreement 94.6% (int8: +0.001, 98.0%). `INT6_KEEP_INT8=att`: +0.003.
- All-reduce over host shared memory costs 24–53 µs here; with NVLink / P2P, TP scales much better.
- Prefill is compute bound: ~4.8K tok/s per GPU on the 7B.

## Tests

```bash
python tools/test_wkv7.py                                   # WKV kernel vs an fp64 reference (plain, varlen, compiled, rollback replay, in-place step)
python tools/test_fp8.py [--bench]                          # FP8 format, Triton kernel, native cuBLASLt GEMM (no model needed)
python tools/eval_quality.py --ckpt <model> --ref bf16:tp2 --configs fp8,int8,int6   # CE / KL / top-1 vs a reference config, by decoding
python tools/bench_server.py --c 1,8,32,96                  # throughput and time to first token of a running server under load
python tools/test_template.py --model <model folder>         # template == transformers (text + token ids), output parser (streamed)
python tools/test_tp.py --ckpt <model> --check               # graphs vs eager, TP2 vs TP1 (+ an external reference with RWKV_REF_HARNESS)
python tools/test_engine.py --ckpt <model> [--mtp <sidecar> --chat]   # scheduler: batched vs solo, MTP vs plain
python tools/test_quality.py --ckpt <model> --windows <npz>  # quantisation CE / KL / top-1 vs bf16
python tools/test_cxa.py --ckpt <cxa07X model folder>        # cxa07X engine model vs its transformers implementation
python tools/test_cxa_mtp.py --ckpt <cxa07X model folder> --mtp <sidecar bundle>   # cxa07X + MTP vs the bundle's e2e vectors
python tools/test_client.py                                  # virtual OpenAI client against a running server
```

`tools/test_client.py` reports model-behaviour checks (e.g. "follows the system prompt") as WARN, separately from engine failures.

## Notes

- NCCL over shared memory needs `NCCL_CUMEM_ENABLE=0` (set automatically), otherwise the first all-reduce hangs (NCCL 2.30).
- Supported checkpoints: plain RWKV-7 (`blocks.*`, `emb`, `head`, optionally prefixed `rwkv7.` / `rwkv.` / `model.` / `llm.`) and cxa07X model folders (`layers.N.self_attn.*`, see above).
- ROCm (AMD): CUDA graphs, torch.compile, the Triton kernels and tensor parallel (RCCL) were run on two Radeon Pro W7900.
- The LoRA projections stay bf16 under int6 / int8: int8 LoRA measured ΔCE +0.024 (the decay / gate LoRAs are sensitive).
