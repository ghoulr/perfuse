# Solo 35B HTTP SSE Benchmark Harness

Reusable, zero-dependency OpenAI HTTP SSE benchmark client and deterministic prompt suite for comparing single-stream serving latency and throughput across Perfuse and external engines (such as Seppia) on identical prompts and HTTP boundaries.

## Files

- `http_sse_bench.py`: Standard-library Python 3 client for `/v1/chat/completions` and `/v1/completions` SSE streams.
- `prompts/solo_35b.json`: Deterministic 3-case single-stream suite (`short_chat`, `code_gen`, `long_input`).

### Prompt Suite (`solo-35b-v1`)

Prompt token counts below are server-reported (`usage.prompt_tokens`) under the Qwen4 chat template with thinking disabled (`--thinking-mode off`):

| Case ID | Category | Prompt Tokens | `max_tokens` | Notes |
| --- | --- | ---: | ---: | --- |
| `short_chat` | Short dialogue | 62 | 128 | Concise 5-bullet technical answer |
| `code_gen` | Code generation | 94 | 256 | Self-contained LRU cache + self-test |
| `long_input` | Long prompt (>2051 QSA) | 6,368 | 192 | 64 deterministic worker telemetry records; exercises Qwen4 QSA sparse attention and chunked prefill |

## Metrics & Definitions

Each case runs `--warmup` unmeasured iterations (default `1`) followed by `--runs` measured iterations (default `3`):

- `ttft_ms`: Request send to arrival of the first non-empty content/reasoning token delta (ignoring empty role-only SSE frames).
- `total_ms`: Request send to `data: [DONE]` (or stream close).
- `decode_ms`: `total_ms - ttft_ms`.
- `post_ttft_tok_s`: `(completion_tokens - 1) / (decode_ms / 1000)` when at least 2 non-empty delta chunks are received, `completion_tokens > 1`, and `decode_ms > 0` (returns `null` for a single-chunk flush to avoid dividing by trailing `[DONE]` latency). Uses server-reported `usage.completion_tokens` when `stream_options.include_usage` is returned (`token_count_source: "usage"`, unit `tok/s`), otherwise falls back to non-empty SSE delta chunk count (`"sse_chunks"`, unit `chk/s`, with `tokens_per_chunk: null`). When a server emits multiple tokens per SSE chunk (e.g., speculative decoding/MTP), `post_ttft_tok_s` is an estimate because the first chunk already contains >1 token; interpret it alongside `tokens_per_chunk`.
- `e2e_tok_s`: `completion_tokens / (total_ms / 1000)`.
- `itl_p50` / `itl_p95` / `itl_max`: Inter-chunk arrival latency (ms) between consecutive non-empty SSE delta chunks. `tokens_per_chunk` is reported alongside ITL so multi-token speculative/MTP flushes are visible.
- `det`: Whether all measured runs produced the identical SHA-256 over `[reasoning_text, content_text]`. Runs fail fast if `prompt_tokens` or `token_count_source` changes across runs.

## Usage

Run against any local OpenAI-compatible SSE server. To measure cold prompts across repeated runs, disable prefix caching on the server (and pass `--cache-prompt false` when supported by the server):

```bash
python3 benchmarks/http_sse_bench.py \
  --base-url http://127.0.0.1:38491 \
  --model qwen4-35b-a3b \
  --suite benchmarks/prompts/solo_35b.json \
  --warmup 1 \
  --runs 3 \
  --temperature 0.0 \
  --top-p 1.0 \
  --seed 42 \
  --thinking-mode off \
  --record-vram \
  --gpu-index 0 \
  --label perfuse-solo-nodraft \
  --output /path/to/external/report.json
```

Useful flags:

- `--endpoint {chat,completions}`: Target `/v1/chat/completions` (default) or `/v1/completions`.
- `--cases short_chat,code_gen`: Run a subset of cases.
- `--thinking-mode {omit,off,on}`: Omit thinking fields, or send both `enable_thinking` and `chat_template_kwargs.enable_thinking`.
- `--cache-prompt {omit,false,true}`: Optional request-level `cache_prompt` flag (for servers supporting it, e.g., Seppia v0.8.4+).
- `--extra-body '{"key": "value"}'`: Merge arbitrary JSON fields into every request payload.

Always wrap GPU benchmark runs on shared hosts with `flock /tmp/perfuse-4090.lock` and store raw logs, JSON reports, and third-party binaries/weights outside the repository.

---

## 1. Same-Weight Seppia EXL3 Audit (Incompatible)

Target Perfuse weight boundary:

- GPU: Single NVIDIA RTX 4090 (24 GiB, `sm_89`, driver 620.85.02 / CUDA UMD 13.5).
- Model snapshot: `Mia-AiLab/Qwen4-35B-A3B-EXL3-v3-24GB` (revision `04ded2908c602d49e37ab292fa0abfb89f98d8be`, EXL3 `mul1` codebook, `bits=4.04`, `head_bits=6`, `mtp_bits=4`, mixed bitrates `{2.0625: 128 PLE shards, 4: 31498, 5: 250, 6: 11}`).
- Evaluated binary: Seppia `v0.8.3` official Linux CUDA 13.4 release (`seppia-linux-x86_64-cu134.tar.gz`, SHA-256 verified against official `SHA256SUMS.txt`, BUSL-1.1 local evaluation only). Seppia `v0.8.4` (`6aad20fa`, tag `v0.8.4`) had no official GitHub Release binary at evaluation time and was source-audited.

### Findings

- `seppia plan` (header-only estimator) reported `GPU Memory Plan: FEASIBLE` for both `--drafter none` and `--drafter mtp`, masking the tensor-level loader failures below.
- `seppia serve` on `v0.8.3` failed immediately at layer 0 under both `--quant exl3-dense=native` and `--quant exl3-dense=q8_0`:
  `../src/models/common/exl3_host.cpp:38: check failed (is_supported_exl3_bits(bits)): exl3 load: unsupported bitrate 5 for model.language_model.layers.0.linear_attn.in_proj_qkv`
- Source inspection of `v0.8.4` (`6aad20fa`) confirms `04ded290` hits four checkpoint-loading incompatibilities blocking both no-draft and MTP serving, plus one MTP-specific limitation:
  1. **5-bit EXL3 unsupported**: `src/models/common/exl3_host.h` only allows `{2, 3, 4, 6, 8}` bits (`src/models/qwen4/load.cpp` `q8_0` transcode allows only 4-bit/8-bit), whereas `04ded290` has 250 5-bit EXL3 tensors (`linear_attn` and `shared_expert`).
  2. **`mul1` codebook unsupported on Qwen4 EXL3**: `src/models/qwen4/load.cpp` and `src/kernels/common/format_predicates.h` require `Exl3Codebook::mcg`, whereas `04ded290` uses `mul1`.
  3. **Per-expert `.suh` unsupported** (upstream issue #543): `04ded290` stores distinct `.suh` vectors per tensor/expert (`experts.0.gate_proj.suh != up_proj.suh != experts.1.gate_proj.suh`), while Seppia requires byte-identical `gate_proj.suh`/`up_proj.suh` across all 256 experts in a layer.
  4. **EXL3-quantized PLE unsupported**: `04ded290` stores PLE tables in `ngram_embedding.safetensors` as 128 2.0625-bpw `.trellis` shards, whereas `src/models/qwen4/ple.cpp` only discovers unquantized `shard_N.weight` tensors.
  5. **EXL3-quantized MTP disabled (blocks native MTP variant only)**: `src/models/qwen4/load.cpp` sets `exl3_mtp_disabled = true` when `mtp.*.trellis` tensors are present (`04ded290` has 3,131 EXL3 MTP tensors). Additionally, upstream issue #553 documents a 4K+ prefill crash with Qwen4 EXL3 + `--drafter none` in `v0.8.3`/`v0.8.4`.

**Conclusion:** Same-weight Seppia vs. Perfuse comparison on `04ded290` is blocked by upstream Seppia EXL3 incompatibilities.

---

## 2. Seppia Official GGUF Daily-Use Reference (Different Checkpoint — Not Same-Weight)

> **Boundary Warning:** The measurements below use Seppia's officially recommended public GGUF checkpoint (`unsloth/Qwen4-35B-A3B-GGUF` `UD-IQ4_XS`), **not** Perfuse's `Mia-AiLab/Qwen4-35B-A3B-EXL3-v3-24GB` (`04ded290`). Treat these numbers strictly as a same-GPU, same-prompt, same-HTTP-boundary reference for Seppia's daily-use configuration — **do not** report ratios against Perfuse EXL3 as same-weight speedups.

### Locked Configuration

- Engine: Seppia `v0.8.3` official Linux CUDA 13.4 binary (`decode_graph=ON`, `l2_hints=ON`, `moe_mma=ON`, `reuse=none reused=0`, `reasoning_chars=0`).
- Checkpoint: `unsloth/Qwen4-35B-A3B-GGUF` (revision `3260a77d6f04ad2a5b227b1915b6a1d148140fad`), `UD-IQ4_XS` 2-shard GGUF (`19.11 GiB` main + `10.73 GiB` IQ4_NL PLE shard in pinned UVA host RAM, built-in MTP-2 Q4; `dense=q5_k`, `expert=iq4_xs/q4_k`).
- Hardware: Single RTX 4090 (24 GiB, `sm_89`), serialized via `flock /tmp/perfuse-4090.lock` per run.
- Common server flags:
  `--host 127.0.0.1 --port 38491 --model-id qwen4-35b-a3b --max-batch 1 --ctx 32768 --vision off --cache-isolation off --checkpoint-slots 0 --kv-host-budget off --kv-disk off --default-effort off --temperature 0 --top-p 1`
- Common client flags:
  `--suite benchmarks/prompts/solo_35b.json --warmup 1 --runs 3 --temperature 0.0 --top-p 1.0 --seed 42 --thinking-mode off --record-vram --gpu-index 0`

### Measured Results (3-Run Medians after 1 Warmup)

Measurement provenance: HTTP latency, throughput, ITL, and `tok/chk` are measured client-side by `http_sse_bench.py`; `VRAM (MiB)` is taken from suite-level `nvidia-smi` before/after snapshots (`--record-vram --gpu-index 0`, reflecting steady server residency, with `bf16` + MTP `long_input` showing the post-suite snapshot after elastic KV growth); `Accept/rnd` is taken from Seppia's `[seppia:perf]` server log lines (constant across all 3 measured runs per case).

#### A. No-Draft Greedy (`--drafter none`)

| KV | Case | In / Out | TTFT (ms) | Post-TTFT (tok/s) | E2E (tok/s) | Total (ms) | ITL p50 / p95 / max (ms) | tok/chk | VRAM (MiB) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| `bf16` | `short_chat` | 62 / 128 | 22.8 | 245.6 | 237.1 | 539.8 | 4.07 / 4.14 / 8.05 | 1.02 | 22,800 |
| `bf16` | `code_gen` | 94 / 256 | 34.4 | 247.2 | 240.1 | 1066.2 | 4.06 / 12.04 / 12.30 | 1.20 | 22,800 |
| `bf16` | `long_input` | 6368 / 192 | 316.5 | 230.7 | 167.8 | 1144.6 | 4.35 / 8.68 / 8.82 | 1.22 | 22,800 |
| `int8` | `short_chat` | 62 / 128 | 22.9 | 245.7 | 237.1 | 539.8 | 4.07 / 4.14 / 8.05 | 1.02 | 22,740 |
| `int8` | `code_gen` | 94 / 256 | 34.6 | 247.1 | 240.0 | 1066.7 | 4.06 / 12.04 / 12.22 | 1.20 | 22,740 |
| `int8` | `long_input` | 6368 / 192 | 308.0 | 231.7 | 169.5 | 1132.5 | 4.33 / 8.63 / 8.73 | 1.20 | 22,740 |

#### B. Native MTP Greedy (`--drafter mtp`, built-in `MTP-2 q4`)

| KV | Case | In / Out | TTFT (ms) | Post-TTFT (tok/s) | E2E (tok/s) | Total (ms) | ITL p50 / p95 / max (ms) | tok/chk | Accept/rnd | VRAM (MiB) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| `bf16` | `short_chat` | 62 / 128 | 23.2 | 361.9 | 342.2 | 374.1 | 5.75 / 6.85 / 7.04 | 2.10 | 1.12 | 23,622 |
| `bf16` | `code_gen` | 94 / 256 | 34.7 | 590.5 | 548.7 | 466.6 | 7.35 / 8.27 / 13.51 | 4.27 | 3.25 | 23,622 |
| `bf16` | `long_input` | 6368 / 192 | 362.9 | 545.2 | 269.2 | 713.3 | 7.99 / 9.03 / 10.33 | 4.17 | 3.24 | 23,472* |
| `int8` | `short_chat` | 62 / 128 | 22.9 | 377.7 | 356.4 | 359.2 | 5.50 / 6.91 / 7.75 | 2.13 | 1.15 | 23,618 |
| `int8` | `code_gen` | 94 / 256 | 34.9 | 580.0 | 539.4 | 474.6 | 6.99 / 8.33 / 9.43 | 3.94 | 2.98 | 23,618 |
| `int8` | `long_input` | 6368 / 192 | 318.5 | 570.6 | 293.9 | 653.2 | 7.62 / 8.90 / 10.04 | 4.27 | 3.34 | 23,626 |

\*Under `kv=bf16` + `--drafter mtp`, `long_input` triggered elastic KV growth (`kv-grow 128 -> 640 pages`) and shrank resident MoE cache slots from `256/256` to `248/256` (8 experts spilled to pinned host RAM), explaining the higher TTFT (`362.9 ms` vs. `318.5 ms` with `kv=int8`, which stayed `256/256` resident).

### Weight, KV, and Output Consistency Notes

- **Weight & storage differences vs. Perfuse EXL3 (`04ded290`)**: GGUF `UD-IQ4_XS` (`dense=q5_k`, `expert=iq4_xs/q4_k`, `IQ4_NL` PLE in UVA pinned host RAM, built-in `MTP-2 q4`) differs in quantization scheme, effective bitrates, expert/PLE memory footprint (`16.25 GiB` experts + `10.73 GiB` host PLE vs. EXL3 `15.15 GiB` experts + `9.84 GiB` EXL3 PLE), and kernel math from EXL3 `mul1`.
- **KV differences**: `kv=bf16` matches unquantized 16-bit KV precision (comparable to Perfuse's current FP16 KV) while `kv=int8` is Seppia's recommended 4090 daily setting (keeping all 256 experts resident under 6K+ MTP). Greedy output hashes differ between `kv=bf16` and `kv=int8`.
- **Determinism & speculative parity**: All 4 configurations achieved 3/3 identical output SHA-256 hashes internally (`det=yes`, `reasoning_chars=0`, `finish_reason=length`). Within the same KV format, `short_chat` matched byte-for-byte between `--drafter none` and `--drafter mtp`, while `code_gen` and `long_input` diverged in output hash under MTP batch verification (`spec_graph` + `wide_suffix`). No task-accuracy/perplexity suite was executed in this run; quality parity between `UD-IQ4_XS` and `EXL3-v3-24GB` is not claimed here.
