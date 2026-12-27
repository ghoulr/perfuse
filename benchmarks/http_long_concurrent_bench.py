#!/usr/bin/env python3
"""Long-context and multi-request concurrency OpenAI HTTP SSE benchmark client.

Measures TTFT, per-request and aggregate decode throughput, inter-chunk TPOT
(P50/P95/P99), effective prefill throughput, passkey needle recall, output
determinism hashes, and optional GPU VRAM / host RAM peak usage using only the
Python 3 standard library.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import http.client
import json
import math
import re
import statistics
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlparse


SYSTEM_PROMPT = (
    "You are a precise technical analyst. Follow the user instructions exactly, "
    "stay concise, and answer in plain text without unnecessary preamble."
)

# Realistic, varied engineering prose blocks used to assemble deterministic
# long-context documents without degenerate exact-line repetition.
PROSE_BLOCKS: tuple[str, ...] = (
    (
        "The regional scheduler reconciles active inference queues across worker pools "
        "by balancing prefill chunk budgets against steady decode latency targets. "
        "When incoming prompt lengths rise sharply, separating long prefill bursts from "
        "interactive token streams prevents head-of-line stalls and keeps tail latency "
        "predictable for concurrent clients."
    ),
    (
        "Paged key-value caches divide sequence state into fixed-size memory blocks so "
        "long contexts allocate capacity incrementally rather than reserving contiguous "
        "slabs up front. Block tables remap logical token offsets to physical storage "
        "slots, eliminating external fragmentation when heterogeneous requests arrive "
        "and depart asynchronously."
    ),
    (
        "Prefix caching hashes completed prompt blocks along deterministic boundaries so "
        "subsequent turns or shared system documents skip redundant attention projection "
        "work. Cache eviction follows a reference-counted least-recently-used policy "
        "that reclaims cold blocks before admitting newly arriving long prompts."
    ),
    (
        "Asynchronous execution pipelines decouple host scheduling from device compute "
        "by staging request metadata, sampling parameters, and block table updates in "
        "pinned staging buffers. Keeping token sampling and stopping checks resident on "
        "the accelerator removes unnecessary synchronization barriers between steps."
    ),
    (
        "Quantized weight formats compress linear projection layers so large mixture-of-"
        "experts checkpoints fit inside tight accelerator memory envelopes without "
        "spilling hot weights over peripheral interconnects. Dequantization fused into "
        "matrix kernels preserves memory bandwidth efficiency during small-batch decode."
    ),
    (
        "Multi-token speculative decoding proposes short candidate continuations with a "
        "lightweight drafting head and verifies them in a single target-model forward "
        "pass. Acceptance length varies with prompt entropy and domain structure, making "
        "deterministic greedy benchmarks essential for comparing runtime throughput."
    ),
    (
        "Observability pipelines capture monotonic timestamps at request dispatch, first "
        "emitted content chunk, every intermediate server-sent event boundary, and final "
        "stream termination. Recording raw chunk intervals alongside usage counters "
        "distinguishes true compute stalls from client buffering or multi-token flushes."
    ),
    (
        "Network ingress handlers stream chunked HTTP responses incrementally so clients "
        "receive each generated token as soon as the detokenizer emits valid UTF-8 text. "
        "Proper handling of carriage returns, multi-line data frames, and terminal usage "
        "payloads ensures accurate accounting across OpenAI-compatible inference servers."
    ),
    (
        "Capacity planning for ultra-long contexts tracks both static model footprint "
        "and dynamic key-value growth across concurrent streams. Under mixed workloads, "
        "monitoring peak device memory and host RAM headroom reveals allocator spikes "
        "that point-in-time snapshots before and after a benchmark run would otherwise miss."
    ),
    (
        "Hybrid attention architectures interleave sliding-window or linear-recurrence "
        "layers with periodic full-attention layers to bound state growth across hundreds "
        "of thousands of tokens. Evaluating needle retrieval at varied document depths "
        "verifies that long-range recall remains intact under heavy batch concurrency."
    ),
    (
        "Deterministic verification suites anchor random seeds, temperature, and top-p "
        "settings while hashing normalized response channels. Comparing SHA-256 digests "
        "across repeated invocations detects subtle numeric drift introduced by batching "
        "order changes, parallel reductions, or asynchronous cache reuse."
    ),
    (
        "Load generators isolate cold prefill behavior by prepending unique request salts "
        "at the very beginning of each prompt, guaranteeing cache misses at block zero. "
        "Conversely, shared-prefix benchmarks hold the leading document constant while "
        "varying only the trailing query so engines demonstrate prefix-sharing efficiency."
    ),
    (
        "Storage subsystems serving checkpoint weights prioritize sequential throughput "
        "and minimal page-cache pollution during model startup. Memory-mapped tensor "
        "loaders validate header checksums and alignment constraints before dispatching "
        "asynchronous host-to-device transfers across available PCIe lanes."
    ),
    (
        "Admission control monitors active token occupancy in the shared block pool and "
        "defers new prefill admissions whenever free blocks dip below the safety watermark. "
        "Graceful backpressure avoids mid-generation preemption thrashing and preserves "
        "consistent inter-token latency for sequences already in the decode phase."
    ),
    (
        "Continuous batching folds newly tokenized requests into the active iteration loop "
        "on every scheduler tick without waiting for older sequences to finish. Chunked "
        "prefill splits massive inputs into bounded slices so active decode streams "
        "continue emitting tokens at regular intervals while long prompts ingest."
    ),
    (
        "Host memory pressure often rises during long-context stress tests when concurrent "
        "connections serialize multi-megabyte JSON payloads or spill evicted cache blocks "
        "to pinned CPU pools. Sampling operating system memory counters throughout the run "
        "quantifies peak host overhead alongside accelerator utilization."
    ),
)


def parse_needle_depth(raw: str) -> str | float:
    text = raw.strip().lower()
    if text == "spread":
        return "spread"
    try:
        val = float(text)
    except ValueError as exc:
        raise ValueError(f"--needle-depth must be 'spread' or a float in [0.0, 1.0], got {raw!r}") from exc
    if not (0.0 <= val <= 1.0):
        raise ValueError(f"--needle-depth must be within [0.0, 1.0], got {val}")
    return val


def resolve_needle_depths(depth_spec: str | float, concurrency: int, shared_prefix: bool) -> list[float]:
    if isinstance(depth_spec, float):
        return [depth_spec] * concurrency
    # "spread": distribute depths from 0.10 to 0.90 across concurrent requests.
    # When --shared-prefix is enabled, keep a single shared depth so the prefix remains identical.
    if shared_prefix or concurrency == 1:
        return [0.5] * concurrency
    return [round(0.1 + 0.8 * idx / (concurrency - 1), 4) for idx in range(concurrency)]


def make_passkey(seed: int, salt_key: str) -> str:
    digest = hashlib.sha256(f"passkey:{seed}:{salt_key}".encode("utf-8")).hexdigest().upper()
    return f"PK-{digest[:4]}-{digest[4:8]}"


def make_filler_text(target_chars: int, doc_tag: int) -> str:
    """Deterministically build realistic filler prose of approximately target_chars."""
    if target_chars <= 0:
        return ""
    blocks = PROSE_BLOCKS
    n_blocks = len(blocks)
    parts: list[str] = []
    total = 0
    sec = 0
    while total < target_chars:
        block = blocks[(sec + doc_tag) % n_blocks]
        entry = f"[Section {sec + 1:05d}] {block}\n\n"
        parts.append(entry)
        total += len(entry)
        sec += 1
    text = "".join(parts)
    if len(text) > target_chars:
        cut = text.rfind(" ", 0, target_chars)
        if cut < target_chars // 2:
            cut = target_chars
        text = text[:cut].rstrip()
    return text


def insert_needle(filler: str, needle_line: str, depth: float) -> str:
    if not filler:
        return needle_line
    raw_pos = int(round(len(filler) * depth))
    if raw_pos <= 0:
        return f"{needle_line}\n\n{filler}"
    if raw_pos >= len(filler):
        return f"{filler}\n\n{needle_line}"
    # Snap to nearest paragraph boundary or space so words are never split.
    para = filler.find("\n\n", raw_pos)
    if para != -1 and (para - raw_pos) <= 256:
        pos = para + 2
        return f"{filler[:pos]}{needle_line}\n\n{filler[pos:]}"
    space = filler.find(" ", raw_pos)
    pos = space + 1 if space != -1 else raw_pos
    return f"{filler[:pos]}\n\n{needle_line}\n\n{filler[pos:]}"


def build_synthetic_prompt(
    target_prompt_tokens: int,
    chars_per_token: float,
    seed: int,
    phase: str,
    run_idx: int,
    req_idx: int,
    shared_prefix: bool,
    needle_enabled: bool,
    needle_depth: float,
) -> dict[str, Any]:
    """Build one deterministic long-context prompt and its expected passkey metadata."""
    if shared_prefix:
        header = "[Archive Corpus: shared-prefix benchmark document]\n\n"
        passkey_salt = "shared"
        doc_tag = seed & 0xFFFF
        tail_tag = f"Request #{req_idx + 1}"
    else:
        salt_input = f"salt:{seed}:{phase}:{run_idx}:{req_idx}"
        salt_hex = hashlib.sha256(salt_input.encode("utf-8")).hexdigest()[:16]
        header = f"[Session Salt: phase={phase} run={run_idx} req={req_idx} id={salt_hex}]\n\n"
        passkey_salt = f"{phase}:{run_idx}:{req_idx}"
        doc_tag = (seed + run_idx * 131 + req_idx * 17) & 0xFFFF
        tail_tag = f"Request #{req_idx + 1}"

    passkey: str | None = None
    needle_line = ""
    if needle_enabled:
        passkey = make_passkey(seed, passkey_salt)
        needle_line = (
            f"[ARCHIVAL RECORD] The secret verification passkey for this document is: "
            f"{passkey}. Remember this exact passkey."
        )
        suffix = (
            f"\n\nTask ({tail_tag}):\n"
            "1. On the first line, output the exact verification passkey embedded in the "
            "document above (format: PK-XXXX-XXXX).\n"
            "2. Then write a short technical continuation summarizing the main operational "
            "themes of the document."
        )
    else:
        suffix = (
            f"\n\nTask ({tail_tag}):\n"
            "Write a concise technical continuation summarizing the key operational themes "
            "covered in the document above."
        )

    overhead_chars = len(SYSTEM_PROMPT) + len(header) + len(needle_line) + len(suffix) + 64
    target_chars = int(round(target_prompt_tokens * chars_per_token))
    filler_chars = max(0, target_chars - overhead_chars)
    filler = make_filler_text(filler_chars, doc_tag=doc_tag)

    body_text = insert_needle(filler, needle_line, needle_depth) if needle_enabled else filler
    user_content = f"{header}{body_text}{suffix}"
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]
    return {
        "messages": messages,
        "needle_passkey": passkey,
        "needle_depth": needle_depth if needle_enabled else None,
        "estimated_prompt_chars": len(SYSTEM_PROMPT) + len(user_content),
    }


def verify_needle_recall(passkey: str | None, content_text: str) -> bool | None:
    """Strictly verify exact passkey recall in response content without false positives."""
    if passkey is None:
        return None
    pattern = rf"(?<![A-Za-z0-9-]){re.escape(passkey)}(?![A-Za-z0-9-])"
    return re.search(pattern, content_text) is not None


def open_connection(base_url: str, timeout: float) -> tuple[http.client.HTTPConnection, str]:
    parsed = urlparse(base_url)
    if parsed.scheme not in ("http", "https"):
        raise ValueError(f"Unsupported URL scheme: {parsed.scheme!r}")
    if not parsed.hostname:
        raise ValueError(f"Invalid --base-url: {base_url!r}")
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    conn_cls = http.client.HTTPSConnection if parsed.scheme == "https" else http.client.HTTPConnection
    conn = conn_cls(parsed.hostname, port, timeout=timeout)
    prefix = parsed.path.rstrip("/")
    return conn, prefix


def extract_delta_text(chunk: dict[str, Any], endpoint: str) -> tuple[str, str]:
    """Return (content_piece, reasoning_piece) from one SSE JSON payload."""
    choices = chunk.get("choices")
    if not isinstance(choices, list) or not choices:
        return "", ""
    choice = choices[0]
    if not isinstance(choice, dict):
        return "", ""
    if endpoint == "completions":
        text = choice.get("text")
        return (text if isinstance(text, str) else ""), ""
    delta = choice.get("delta")
    if not isinstance(delta, dict):
        return "", ""
    content = delta.get("content")
    reasoning = delta.get("reasoning_content")
    if reasoning is None:
        reasoning = delta.get("reasoning")
    return (
        content if isinstance(content, str) else "",
        reasoning if isinstance(reasoning, str) else "",
    )


def extract_cached_tokens(usage: dict[str, Any] | None) -> int | None:
    if not isinstance(usage, dict):
        return None
    details = usage.get("prompt_tokens_details")
    if isinstance(details, dict) and isinstance(details.get("cached_tokens"), int):
        return details["cached_tokens"]
    for key in ("cached_tokens", "prompt_cache_hit_tokens"):
        if isinstance(usage.get(key), int):
            return usage[key]
    return None


def build_request_body(
    messages: list[dict[str, str]],
    model: str,
    endpoint: str,
    max_tokens: int,
    temperature: float,
    top_p: float,
    seed: int | None,
    thinking_mode: str,
    cache_prompt: str,
    extra_body: dict[str, Any],
) -> dict[str, Any]:
    body: dict[str, Any] = {
        "model": model,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": top_p,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if endpoint == "chat":
        body["messages"] = messages
    else:
        body["prompt"] = "\n\n".join(f"{m['role']}: {m['content']}" for m in messages)

    if seed is not None:
        body["seed"] = int(seed)
    if thinking_mode != "omit":
        enable_thinking = thinking_mode == "on"
        body["enable_thinking"] = enable_thinking
        body["chat_template_kwargs"] = {"enable_thinking": enable_thinking}
    if cache_prompt != "omit":
        body["cache_prompt"] = cache_prompt == "true"

    body.update(extra_body)
    return body


def percentile(values: list[float], pct: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    rank = (pct / 100.0) * (len(ordered) - 1)
    lo = math.floor(rank)
    hi = math.ceil(rank)
    if lo == hi:
        return ordered[lo]
    frac = rank - lo
    return ordered[lo] + (ordered[hi] - ordered[lo]) * frac


def summarize_intervals(intervals_ms: list[float]) -> dict[str, float | int | None]:
    if not intervals_ms:
        return {
            "count": 0,
            "min_ms": None,
            "p50_ms": None,
            "mean_ms": None,
            "p95_ms": None,
            "p99_ms": None,
            "max_ms": None,
        }
    p50 = percentile(intervals_ms, 50.0)
    p95 = percentile(intervals_ms, 95.0)
    p99 = percentile(intervals_ms, 99.0)
    return {
        "count": len(intervals_ms),
        "min_ms": round(min(intervals_ms), 3),
        "p50_ms": round(p50, 3) if p50 is not None else None,
        "mean_ms": round(statistics.mean(intervals_ms), 3),
        "p95_ms": round(p95, 3) if p95 is not None else None,
        "p99_ms": round(p99, 3) if p99 is not None else None,
        "max_ms": round(max(intervals_ms), 3),
    }


def summarize_values(values: list[float], digits: int = 3) -> dict[str, float | None]:
    if not values:
        return {"min": None, "median": None, "mean": None, "max": None}
    return {
        "min": round(min(values), digits),
        "median": round(statistics.median(values), digits),
        "mean": round(statistics.mean(values), digits),
        "max": round(max(values), digits),
    }


def run_sse_request(
    base_url: str,
    endpoint: str,
    body: dict[str, Any],
    api_key: str | None,
    timeout: float,
    barrier: threading.Barrier | None = None,
) -> dict[str, Any]:
    """Execute one streaming SSE request and return metrics plus monotonic timestamps."""
    path_suffix = "/v1/chat/completions" if endpoint == "chat" else "/v1/completions"
    payload_bytes = json.dumps(body, ensure_ascii=False).encode("utf-8")
    headers = {
        "Content-Type": "application/json",
        "Accept": "text/event-stream",
        "Connection": "close",
    }
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    if barrier is not None:
        barrier.wait()

    conn, prefix = open_connection(base_url, timeout)
    first_event_t: float | None = None
    first_token_t: float | None = None
    token_times: list[float] = []
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    sse_events = 0
    finish_reason: str | None = None
    usage: dict[str, Any] | None = None
    saw_done = False

    def handle_sse_event(event_name: str | None, data_lines: list[str], now: float) -> bool:
        nonlocal first_event_t, first_token_t
        nonlocal sse_events, finish_reason, usage, saw_done
        data_str = "\n".join(data_lines).strip()
        if event_name == "error":
            raise RuntimeError(f"SSE error event received: {data_str[:400] or '<empty>'}")
        if not data_str:
            return False
        if data_str == "[DONE]":
            saw_done = True
            return True

        chunk = json.loads(data_str)
        if not isinstance(chunk, dict):
            raise RuntimeError(f"SSE payload must be a JSON object, got {type(chunk).__name__}")
        if chunk.get("error") is not None:
            raise RuntimeError(f"SSE stream returned error payload: {json.dumps(chunk['error'])[:400]}")

        sse_events += 1
        if first_event_t is None:
            first_event_t = now

        if isinstance(chunk.get("usage"), dict):
            usage = chunk["usage"]
        choices = chunk.get("choices")
        if isinstance(choices, list) and choices and isinstance(choices[0], dict):
            fr = choices[0].get("finish_reason")
            if isinstance(fr, str) and fr.strip():
                finish_reason = fr.strip()
        c_piece, r_piece = extract_delta_text(chunk, endpoint)
        if c_piece or r_piece:
            if first_token_t is None:
                first_token_t = now
            token_times.append(now)
            if c_piece:
                content_parts.append(c_piece)
            if r_piece:
                reasoning_parts.append(r_piece)
        return False

    try:
        t0 = time.perf_counter()
        conn.request("POST", f"{prefix}{path_suffix}", body=payload_bytes, headers=headers)
        resp = conn.getresponse()
        if resp.status != 200:
            err_body = resp.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"POST {path_suffix} failed with HTTP {resp.status}: {err_body[:500]}")

        event_name: str | None = None
        data_lines: list[str] = []
        while True:
            raw_line = resp.readline()
            if not raw_line:
                if event_name is not None or data_lines:
                    handle_sse_event(event_name, data_lines, time.perf_counter())
                break
            line = raw_line.decode("utf-8", errors="replace").rstrip("\r\n")
            if not line:
                done = handle_sse_event(event_name, data_lines, time.perf_counter())
                event_name = None
                data_lines = []
                if done:
                    break
                continue
            if line.startswith(":"):
                continue
            if line.startswith("event:"):
                event_name = line[6:].strip()
            elif line.startswith("data:"):
                val = line[5:]
                if val.startswith(" "):
                    val = val[1:]
                data_lines.append(val)

        t_end = time.perf_counter()
    finally:
        conn.close()

    if first_token_t is None:
        raise RuntimeError(
            f"Stream finished without any token delta (sse_events={sse_events}, finish_reason={finish_reason})"
        )
    if not saw_done and finish_reason is None:
        raise RuntimeError(
            f"SSE stream truncated before finish_reason or [DONE] (sse_events={sse_events}, token_chunks={len(token_times)})"
        )

    last_token_t = token_times[-1]
    total_ms = (t_end - t0) * 1000.0
    ttft_ms = (first_token_t - t0) * 1000.0
    decode_ms = max(0.0, (t_end - first_token_t) * 1000.0)
    intervals_ms = [(b - a) * 1000.0 for a, b in zip(token_times, token_times[1:])]

    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    token_count_source = "sse_chunks"
    if isinstance(usage, dict):
        if isinstance(usage.get("prompt_tokens"), int):
            prompt_tokens = usage["prompt_tokens"]
        if isinstance(usage.get("completion_tokens"), int):
            completion_tokens = usage["completion_tokens"]
            token_count_source = "usage"
    cached_tokens = extract_cached_tokens(usage)

    token_chunks = len(token_times)
    effective_completion_tokens = completion_tokens if completion_tokens is not None else token_chunks
    decode_tok_s = (
        (effective_completion_tokens - 1) / (decode_ms / 1000.0)
        if token_chunks >= 2 and effective_completion_tokens > 1 and decode_ms > 0.0
        else None
    )

    reasoning_text = "".join(reasoning_parts)
    content_text = "".join(content_parts)
    channel_payload = json.dumps([reasoning_text, content_text], ensure_ascii=False)
    output_sha256 = hashlib.sha256(channel_payload.encode("utf-8")).hexdigest()

    return {
        "saw_done": saw_done,
        "finish_reason": finish_reason,
        "sse_events": sse_events,
        "prompt_tokens": prompt_tokens,
        "cached_tokens": cached_tokens,
        "completion_tokens": effective_completion_tokens,
        "token_count_source": token_count_source,
        "token_chunks": token_chunks,
        "ttft_ms": round(ttft_ms, 3),
        "decode_ms": round(decode_ms, 3),
        "total_ms": round(total_ms, 3),
        "decode_tok_s": round(decode_tok_s, 2) if decode_tok_s is not None else None,
        "tpot_ms": summarize_intervals(intervals_ms),
        "output_chars": len(reasoning_text) + len(content_text),
        "content_chars": len(content_text),
        "reasoning_chars": len(reasoning_text),
        "output_sha256": output_sha256,
        "usage": usage,
        # Internal fields stripped before JSON serialization.
        "_t0": t0,
        "_first_token_t": first_token_t,
        "_last_token_t": last_token_t,
        "_t_end": t_end,
        "_intervals_ms": intervals_ms,
        "_content_text": content_text,
    }


def calibrate_chars_per_token(
    base_url: str,
    endpoint: str,
    model: str,
    initial_cpt: float,
    args: argparse.Namespace,
    extra_body: dict[str, Any],
) -> float:
    """Send one short probe request to measure exact chars-per-token on the server."""
    probe_tokens = min(2048, max(256, args.prompt_tokens))
    prompt_spec = build_synthetic_prompt(
        target_prompt_tokens=probe_tokens,
        chars_per_token=initial_cpt,
        seed=args.seed,
        phase="calibrate",
        run_idx=0,
        req_idx=0,
        shared_prefix=False,
        needle_enabled=args.needle,
        needle_depth=0.5,
    )
    body = build_request_body(
        messages=prompt_spec["messages"],
        model=model,
        endpoint=endpoint,
        max_tokens=1,
        temperature=args.temperature,
        top_p=args.top_p,
        seed=args.seed,
        thinking_mode=args.thinking_mode,
        cache_prompt=args.cache_prompt,
        extra_body=extra_body,
    )
    res = run_sse_request(base_url, endpoint, body, args.api_key, args.timeout)
    actual_tokens = res["prompt_tokens"]
    if not isinstance(actual_tokens, int) or actual_tokens <= 0:
        raise RuntimeError(
            "Server did not return positive usage.prompt_tokens during --calibrate probe"
        )
    calibrated = prompt_spec["estimated_prompt_chars"] / float(actual_tokens)
    return round(calibrated, 4)


def read_host_ram_mib() -> tuple[float, float]:
    """Read (used_mib, total_mib) from /proc/meminfo."""
    meminfo: dict[str, int] = {}
    with open("/proc/meminfo", encoding="utf-8") as fh:
        for line in fh:
            if ":" not in line:
                continue
            key, rest = line.split(":", 1)
            fields = rest.strip().split()
            if fields and fields[0].isdigit():
                meminfo[key] = int(fields[0])
    if "MemTotal" not in meminfo:
        raise RuntimeError("Could not parse MemTotal from /proc/meminfo")
    total_kb = meminfo["MemTotal"]
    if "MemAvailable" in meminfo:
        avail_kb = meminfo["MemAvailable"]
    else:
        avail_kb = meminfo.get("MemFree", 0) + meminfo.get("Buffers", 0) + meminfo.get("Cached", 0)
    used_kb = max(0, total_kb - avail_kb)
    return round(used_kb / 1024.0, 2), round(total_kb / 1024.0, 2)


def query_gpu_memory_mib(gpu_index: int) -> tuple[int, int]:
    """Return (memory_used_mib, memory_total_mib) from nvidia-smi."""
    out = subprocess.check_output(
        [
            "nvidia-smi",
            "-i",
            str(gpu_index),
            "--query-gpu=memory.used,memory.total",
            "--format=csv,noheader,nounits",
        ],
        text=True,
        timeout=5,
    ).strip()
    if not out:
        raise RuntimeError(f"nvidia-smi returned empty output for GPU {gpu_index}")
    parts = [p.strip() for p in out.splitlines()[0].split(",")]
    if len(parts) < 2:
        raise RuntimeError(f"Unexpected nvidia-smi output for GPU {gpu_index}: {out!r}")
    return int(parts[0]), int(parts[1])


class ResourceMonitor:
    """Background thread polling GPU VRAM and host RAM peaks at a fixed interval."""

    def __init__(self, gpu_index: int, interval_ms: int = 200) -> None:
        self.gpu_index = gpu_index
        self.interval_s = max(0.02, interval_ms / 1000.0)
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._error: BaseException | None = None

        vram_used, vram_total = query_gpu_memory_mib(gpu_index)
        ram_used, ram_total = read_host_ram_mib()
        self.baseline_vram_mib = vram_used
        self.vram_total_mib = vram_total
        self.peak_vram_mib = vram_used
        self.baseline_ram_mib = ram_used
        self.ram_total_mib = ram_total
        self.peak_ram_mib = ram_used
        self.samples = 1

    def _sample_once(self) -> None:
        vram_used, _ = query_gpu_memory_mib(self.gpu_index)
        ram_used, _ = read_host_ram_mib()
        with self._lock:
            if vram_used > self.peak_vram_mib:
                self.peak_vram_mib = vram_used
            if ram_used > self.peak_ram_mib:
                self.peak_ram_mib = ram_used
            self.samples += 1

    def _run(self) -> None:
        while not self._stop.wait(self.interval_s):
            try:
                self._sample_once()
            except BaseException as exc:  # pragma: no cover - surfaced on stop()
                self._error = exc
                return

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, name="resource-monitor", daemon=True)
        self._thread.start()

    def close(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)

    def stop(self) -> dict[str, Any]:
        self.close()
        if self._error is not None:
            raise RuntimeError(f"Resource monitor failed: {self._error}") from self._error
        self._sample_once()
        return {
            "gpu_index": self.gpu_index,
            "interval_ms": int(round(self.interval_s * 1000)),
            "samples": self.samples,
            "vram_total_mib": self.vram_total_mib,
            "vram_baseline_mib": self.baseline_vram_mib,
            "vram_peak_mib": self.peak_vram_mib,
            "vram_delta_peak_mib": self.peak_vram_mib - self.baseline_vram_mib,
            "host_ram_total_mib": self.ram_total_mib,
            "host_ram_baseline_mib": self.baseline_ram_mib,
            "host_ram_peak_mib": self.peak_ram_mib,
            "host_ram_delta_peak_mib": round(self.peak_ram_mib - self.baseline_ram_mib, 2),
        }


def execute_concurrent_batch(
    phase: str,
    run_idx: int,
    args: argparse.Namespace,
    model: str,
    chars_per_token: float,
    needle_depths: list[float],
    extra_body: dict[str, Any],
) -> dict[str, Any]:
    """Launch args.concurrency simultaneous SSE requests and aggregate batch metrics."""
    concurrency = args.concurrency
    prompts = [
        build_synthetic_prompt(
            target_prompt_tokens=args.prompt_tokens,
            chars_per_token=chars_per_token,
            seed=args.seed,
            phase=phase,
            run_idx=run_idx,
            req_idx=req_idx,
            shared_prefix=args.shared_prefix,
            needle_enabled=args.needle,
            needle_depth=needle_depths[req_idx],
        )
        for req_idx in range(concurrency)
    ]
    bodies = [
        build_request_body(
            messages=spec["messages"],
            model=model,
            endpoint=args.endpoint,
            max_tokens=args.max_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            seed=args.seed,
            thinking_mode=args.thinking_mode,
            cache_prompt=args.cache_prompt,
            extra_body=extra_body,
        )
        for spec in prompts
    ]

    barrier = threading.Barrier(concurrency, timeout=30.0) if concurrency > 1 else None

    def worker(req_idx: int) -> dict[str, Any]:
        res = run_sse_request(
            base_url=args.base_url,
            endpoint=args.endpoint,
            body=bodies[req_idx],
            api_key=args.api_key,
            timeout=args.timeout,
            barrier=barrier,
        )
        spec = prompts[req_idx]
        recalled = verify_needle_recall(spec["needle_passkey"], res["_content_text"])
        res["request_index"] = req_idx
        res["needle_depth"] = spec["needle_depth"]
        res["needle_passkey"] = spec["needle_passkey"]
        res["needle_recalled"] = recalled
        return res

    if concurrency == 1:
        raw_results = [worker(0)]
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
            futures = [pool.submit(worker, idx) for idx in range(concurrency)]
            raw_results = [fut.result() for fut in futures]

    return summarize_run(phase, run_idx, raw_results)


def summarize_run(phase: str, run_idx: int, raw_results: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute batch-level metrics from completed concurrent request results."""
    batch_t0 = min(r["_t0"] for r in raw_results)
    batch_t_end = max(r["_t_end"] for r in raw_results)
    earliest_first_t = min(r["_first_token_t"] for r in raw_results)
    latest_last_t = max(r["_last_token_t"] for r in raw_results)

    wall_ms = max(0.0, (batch_t_end - batch_t0) * 1000.0)
    wall_decode_ms = max(0.0, (latest_last_t - earliest_first_t) * 1000.0)

    prompt_counts = [r["prompt_tokens"] for r in raw_results if r["prompt_tokens"] is not None]
    total_prompt_tokens = sum(prompt_counts) if len(prompt_counts) == len(raw_results) else None

    cached_counts = [r["cached_tokens"] for r in raw_results if r["cached_tokens"] is not None]
    total_cached_tokens = sum(cached_counts) if cached_counts else None

    total_completion_tokens = sum(r["completion_tokens"] for r in raw_results)
    sources = sorted({r["token_count_source"] for r in raw_results})
    token_count_source = sources[0] if len(sources) == 1 else "mixed"

    ttft_vals = [float(r["ttft_ms"]) for r in raw_results]
    decode_vals = [float(r["decode_tok_s"]) for r in raw_results if r["decode_tok_s"] is not None]
    all_intervals_ms = [iv for r in raw_results for iv in r["_intervals_ms"]]

    agg_decode_wall_tok_s = (
        round(total_completion_tokens / (wall_decode_ms / 1000.0), 2)
        if wall_decode_ms > 0.0 and total_completion_tokens > 0
        else None
    )
    agg_decode_sum_tok_s = (
        round(sum(decode_vals), 2) if len(decode_vals) == len(raw_results) and decode_vals else None
    )
    max_ttft_ms = max(ttft_vals) if ttft_vals else 0.0
    effective_prefill_tok_s = (
        round(total_prompt_tokens / (max_ttft_ms / 1000.0), 2)
        if total_prompt_tokens is not None and max_ttft_ms > 0.0
        else None
    )

    needle_checks = [r["needle_recalled"] for r in raw_results if r["needle_recalled"] is not None]
    needle_total = len(needle_checks)
    needle_passed = sum(1 for ok in needle_checks if ok)
    needle_recall_rate = round(needle_passed / needle_total, 4) if needle_total > 0 else None

    clean_requests: list[dict[str, Any]] = []
    for r in raw_results:
        clean = {k: v for k, v in r.items() if not k.startswith("_")}
        clean["start_offset_ms"] = round((r["_t0"] - batch_t0) * 1000.0, 3)
        clean["first_token_offset_ms"] = round((r["_first_token_t"] - batch_t0) * 1000.0, 3)
        clean["end_offset_ms"] = round((r["_t_end"] - batch_t0) * 1000.0, 3)
        clean_requests.append(clean)

    return {
        "phase": phase,
        "run_index": run_idx,
        "concurrency": len(raw_results),
        "wall_ms": round(wall_ms, 3),
        "wall_decode_ms": round(wall_decode_ms, 3),
        "total_prompt_tokens": total_prompt_tokens,
        "prompt_tokens_per_req": summarize_values([float(p) for p in prompt_counts], digits=1),
        "total_cached_tokens": total_cached_tokens,
        "total_completion_tokens": total_completion_tokens,
        "token_count_source": token_count_source,
        "ttft_ms": summarize_values(ttft_vals, digits=3),
        "decode_tok_s": summarize_values(decode_vals, digits=2),
        "tpot_ms": summarize_intervals(all_intervals_ms),
        "agg_decode_wall_tok_s": agg_decode_wall_tok_s,
        "agg_decode_sum_tok_s": agg_decode_sum_tok_s,
        "effective_prefill_tok_s": effective_prefill_tok_s,
        "needle_passed": needle_passed if needle_total > 0 else None,
        "needle_total": needle_total if needle_total > 0 else None,
        "needle_recall_rate": needle_recall_rate,
        "output_sha256": [r["output_sha256"] for r in clean_requests],
        "requests": clean_requests,
    }


def summarize_all_runs(
    runs: list[dict[str, Any]],
    *,
    identical_prompts: bool = True,
) -> dict[str, Any]:
    """Aggregate measured runs into top-level report summary metrics."""
    def med(key: str, digits: int = 3) -> float | None:
        vals = [float(r[key]) for r in runs if r.get(key) is not None]
        return round(statistics.median(vals), digits) if vals else None

    all_ttft = [float(req["ttft_ms"]) for r in runs for req in r["requests"]]
    all_decode = [
        float(req["decode_tok_s"])
        for r in runs
        for req in r["requests"]
        if req["decode_tok_s"] is not None
    ]
    all_prompt = [
        int(req["prompt_tokens"])
        for r in runs
        for req in r["requests"]
        if req["prompt_tokens"] is not None
    ]
    all_cached = [
        int(req["cached_tokens"])
        for r in runs
        for req in r["requests"]
        if req["cached_tokens"] is not None
    ]
    all_completion = [int(req["completion_tokens"]) for r in runs for req in r["requests"]]

    tpot_p50_vals = [float(r["tpot_ms"]["p50_ms"]) for r in runs if r["tpot_ms"]["p50_ms"] is not None]
    tpot_p95_vals = [float(r["tpot_ms"]["p95_ms"]) for r in runs if r["tpot_ms"]["p95_ms"] is not None]
    tpot_p99_vals = [float(r["tpot_ms"]["p99_ms"]) for r in runs if r["tpot_ms"]["p99_ms"] is not None]

    needle_passed = sum(r["needle_passed"] for r in runs if r["needle_passed"] is not None)
    needle_total = sum(r["needle_total"] for r in runs if r["needle_total"] is not None)

    sources = sorted({r["token_count_source"] for r in runs})
    hashes_by_run = [r["output_sha256"] for r in runs]
    unique_hashes = sorted({h for run_hashes in hashes_by_run for h in run_hashes})

    return {
        "runs": len(runs),
        "concurrency": runs[0]["concurrency"],
        "token_count_source": sources[0] if len(sources) == 1 else "mixed",
        "wall_ms_median": med("wall_ms", digits=3),
        "wall_decode_ms_median": med("wall_decode_ms", digits=3),
        "prompt_tokens_total_median": med("total_prompt_tokens", digits=1),
        "prompt_tokens_per_req": summarize_values([float(p) for p in all_prompt], digits=1),
        "cached_tokens_total_median": med("total_cached_tokens", digits=1) if all_cached else None,
        "completion_tokens_total_median": med("total_completion_tokens", digits=1),
        "completion_tokens_per_req": summarize_values([float(c) for c in all_completion], digits=1),
        "ttft_ms": summarize_values(all_ttft, digits=3),
        "decode_tok_s": summarize_values(all_decode, digits=2),
        "tpot_ms": {
            "p50_ms": round(statistics.median(tpot_p50_vals), 3) if tpot_p50_vals else None,
            "p95_ms": round(statistics.median(tpot_p95_vals), 3) if tpot_p95_vals else None,
            "p99_ms": round(statistics.median(tpot_p99_vals), 3) if tpot_p99_vals else None,
        },
        "agg_decode_wall_tok_s_median": med("agg_decode_wall_tok_s", digits=2),
        "agg_decode_sum_tok_s_median": med("agg_decode_sum_tok_s", digits=2),
        "effective_prefill_tok_s_median": med("effective_prefill_tok_s", digits=2),
        "needle_passed": needle_passed if needle_total > 0 else None,
        "needle_total": needle_total if needle_total > 0 else None,
        "needle_recall_rate": round(needle_passed / needle_total, 4) if needle_total > 0 else None,
        "output_sha256_by_run": hashes_by_run,
        "output_sha256_unique": unique_hashes,
        "deterministic_across_runs": (
            len({tuple(h) for h in hashes_by_run}) == 1
            if identical_prompts and len(runs) > 1
            else None
        ),
    }


def fmt(val: float | int | None, digits: int = 1) -> str:
    if val is None:
        return "-"
    if isinstance(val, int):
        return str(val)
    return f"{val:.{digits}f}"


def print_run_line(run: dict[str, Any], total: int) -> None:
    unit = "tok/s" if run["token_count_source"] == "usage" else "chk/s"
    needle_str = (
        f" needle={run['needle_passed']}/{run['needle_total']}"
        if run["needle_total"] is not None
        else ""
    )
    cache_str = (
        f" cached={run['total_cached_tokens']}"
        if run["total_cached_tokens"] is not None
        else ""
    )
    print(
        f"  [{run['phase']} {run['run_index']}/{total}] "
        f"wall={fmt(run['wall_ms'], 1)}ms "
        f"in={fmt(run['total_prompt_tokens'], 0)}{cache_str} "
        f"out={run['total_completion_tokens']} "
        f"ttft(min/med/max)={fmt(run['ttft_ms']['min'], 1)}/{fmt(run['ttft_ms']['median'], 1)}/{fmt(run['ttft_ms']['max'], 1)}ms "
        f"dec(med)={fmt(run['decode_tok_s']['median'], 1)}{unit} "
        f"agg_dec(wall/sum)={fmt(run['agg_decode_wall_tok_s'], 1)}/{fmt(run['agg_decode_sum_tok_s'], 1)}{unit} "
        f"prefill={fmt(run['effective_prefill_tok_s'], 1)}tok/s "
        f"tpot(p50/p95/p99)={fmt(run['tpot_ms']['p50_ms'], 2)}/{fmt(run['tpot_ms']['p95_ms'], 2)}/{fmt(run['tpot_ms']['p99_ms'], 2)}ms"
        f"{needle_str}",
        flush=True,
    )


def print_final_summary(summary: dict[str, Any], resources: dict[str, Any] | None) -> None:
    unit = "tok/s" if summary["token_count_source"] == "usage" else "chk/s"
    print("\nSummary")
    print("-------")
    print(f"Concurrency / Runs           : {summary['concurrency']} / {summary['runs']}")
    print(f"Wall time (median)           : {fmt(summary['wall_ms_median'], 1)} ms")
    print(
        f"Tokens (prompt / completion) : "
        f"{fmt(summary['prompt_tokens_total_median'], 0)} / {fmt(summary['completion_tokens_total_median'], 0)}"
        + (
            f" (cached: {fmt(summary['cached_tokens_total_median'], 0)})"
            if summary["cached_tokens_total_median"] is not None
            else ""
        )
    )
    print(
        f"Per-req TTFT min/med/max     : "
        f"{fmt(summary['ttft_ms']['min'], 1)} / {fmt(summary['ttft_ms']['median'], 1)} / {fmt(summary['ttft_ms']['max'], 1)} ms"
    )
    print(
        f"Per-req decode min/med/max   : "
        f"{fmt(summary['decode_tok_s']['min'], 1)} / {fmt(summary['decode_tok_s']['median'], 1)} / {fmt(summary['decode_tok_s']['max'], 1)} {unit}"
    )
    print(
        f"Inter-chunk TPOT P50/P95/P99 : "
        f"{fmt(summary['tpot_ms']['p50_ms'], 2)} / {fmt(summary['tpot_ms']['p95_ms'], 2)} / {fmt(summary['tpot_ms']['p99_ms'], 2)} ms"
    )
    print(
        f"Agg decode (wall / sum)      : "
        f"{fmt(summary['agg_decode_wall_tok_s_median'], 1)} / {fmt(summary['agg_decode_sum_tok_s_median'], 1)} {unit}"
    )
    print(f"Effective prefill throughput : {fmt(summary['effective_prefill_tok_s_median'], 1)} tok/s")
    if summary["needle_total"] is not None:
        pct = 100.0 * summary["needle_recall_rate"]
        print(f"Needle recall                : {summary['needle_passed']}/{summary['needle_total']} ({pct:.1f}%)")
    short_hashes = [h[:12] for h in summary["output_sha256_unique"][:8]]
    more = f" (+{len(summary['output_sha256_unique']) - 8} more)" if len(summary["output_sha256_unique"]) > 8 else ""
    print(f"Output SHA-256 (unique={len(summary['output_sha256_unique'])})   : {', '.join(short_hashes)}{more}")
    if resources is not None:
        print(
            f"Peak VRAM                    : {resources['vram_peak_mib']} MiB "
            f"(baseline {resources['vram_baseline_mib']} MiB, delta +{resources['vram_delta_peak_mib']} MiB)"
        )
        print(
            f"Peak Host RAM                : {resources['host_ram_peak_mib']:.1f} MiB "
            f"(baseline {resources['host_ram_baseline_mib']:.1f} MiB, delta +{resources['host_ram_delta_peak_mib']:.1f} MiB)"
        )


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Long-context and multi-request concurrency OpenAI HTTP SSE benchmark client."
    )
    parser.add_argument("--base-url", default="http://127.0.0.1:8000", help="Server base URL")
    parser.add_argument("--model", default="qwen4-35b-a3b", help="Model id (default: qwen4-35b-a3b)")
    parser.add_argument("--endpoint", choices=("chat", "completions"), default="chat", help="OpenAI endpoint")
    parser.add_argument(
        "--concurrency",
        type=int,
        default=1,
        help="Number of simultaneous SSE requests per batch (e.g. 1, 4, 8, 16)",
    )
    parser.add_argument(
        "--prompt-tokens",
        type=int,
        default=32768,
        help="Target prompt length in tokens (e.g. 32768, 131072, 262144, 524288, 1048576)",
    )
    parser.add_argument(
        "--shared-prefix",
        action="store_true",
        help="Share one long document prefix across concurrent requests instead of adding unique salt headers",
    )
    parser.add_argument(
        "--calibrate",
        action="store_true",
        help="Send a short 1-token probe to calibrate chars-per-token from server usage.prompt_tokens",
    )
    parser.add_argument(
        "--chars-per-token",
        type=float,
        default=4.0,
        help="Approximate characters per token for synthetic prompt sizing (default: 4.0)",
    )
    parser.add_argument("--max-tokens", type=int, default=128, help="Max completion tokens per request")
    parser.add_argument(
        "--needle",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Embed a unique passkey needle and verify exact recall (default: enabled)",
    )
    parser.add_argument(
        "--needle-depth",
        default="0.5",
        help="Needle depth in [0.0, 1.0] or 'spread' across concurrent requests (default: 0.5)",
    )
    parser.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature (default: 0.0)")
    parser.add_argument("--top-p", type=float, default=1.0, help="Sampling top_p (default: 1.0)")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic seed for prompts and sampling")
    parser.add_argument(
        "--thinking-mode",
        choices=("off", "on", "omit"),
        default="off",
        help="Control enable_thinking / chat_template_kwargs fields (default: off)",
    )
    parser.add_argument(
        "--cache-prompt",
        choices=("omit", "false", "true"),
        default="omit",
        help="Optional cache_prompt boolean in request body",
    )
    parser.add_argument("--extra-body", default=None, help="Optional JSON object merged into each request body")
    parser.add_argument("--api-key", default=None, help="Optional Bearer API key")
    parser.add_argument("--timeout", type=float, default=600.0, help="HTTP socket timeout in seconds")
    parser.add_argument("--runs", type=int, default=1, help="Number of measured concurrent batches (default: 1)")
    parser.add_argument("--warmup", type=int, default=0, help="Number of warmup batches before measuring (default: 0)")
    parser.add_argument(
        "--record-resources",
        action="store_true",
        help="Poll nvidia-smi VRAM peak and /proc/meminfo host RAM peak in the background",
    )
    parser.add_argument("--gpu-index", type=int, default=0, help="GPU index queried when --record-resources is set")
    parser.add_argument(
        "--resource-interval-ms",
        type=int,
        default=200,
        help="Background resource polling interval in ms (default: 200)",
    )
    parser.add_argument("--label", default="", help="Optional run label stored in JSON report")
    parser.add_argument("--output", type=Path, default=None, help="Optional path to save JSON report")
    return parser.parse_args(argv)


def main(argv: list[str]) -> int:
    args = parse_args(argv)
    if args.concurrency < 1:
        raise ValueError("--concurrency must be >= 1")
    if args.prompt_tokens < 64:
        raise ValueError("--prompt-tokens must be >= 64")
    if args.max_tokens < 1:
        raise ValueError("--max-tokens must be >= 1")
    if args.runs < 1 or args.warmup < 0:
        raise ValueError("--runs must be >= 1 and --warmup must be >= 0")
    if args.chars_per_token <= 0.0:
        raise ValueError("--chars-per-token must be > 0")

    depth_spec = parse_needle_depth(args.needle_depth)
    needle_depths = resolve_needle_depths(depth_spec, args.concurrency, args.shared_prefix)

    extra_body = json.loads(args.extra_body) if args.extra_body else {}
    if not isinstance(extra_body, dict):
        raise ValueError("--extra-body must decode to a JSON object")
    effective_model = str(extra_body.get("model", args.model))

    chars_per_token = args.chars_per_token
    calibrated = False
    if args.calibrate:
        chars_per_token = calibrate_chars_per_token(
            base_url=args.base_url,
            endpoint=args.endpoint,
            model=effective_model,
            initial_cpt=chars_per_token,
            args=args,
            extra_body=extra_body,
        )
        calibrated = True

    print(
        f"Benchmarking model={effective_model} endpoint={args.endpoint} url={args.base_url} "
        f"concurrency={args.concurrency} target_prompt_tokens={args.prompt_tokens} "
        f"max_tokens={args.max_tokens} shared_prefix={args.shared_prefix} "
        f"needle={args.needle} depth={args.needle_depth} runs={args.runs} warmup={args.warmup} "
        f"thinking={args.thinking_mode} chars_per_token={chars_per_token}",
        flush=True,
    )

    monitor = (
        ResourceMonitor(gpu_index=args.gpu_index, interval_ms=args.resource_interval_ms)
        if args.record_resources
        else None
    )
    if monitor is not None:
        monitor.start()

    warmups: list[dict[str, Any]] = []
    measured: list[dict[str, Any]] = []
    resources: dict[str, Any] | None = None
    try:
        for w_idx in range(1, args.warmup + 1):
            res = execute_concurrent_batch(
                phase="warmup",
                run_idx=w_idx,
                args=args,
                model=effective_model,
                chars_per_token=chars_per_token,
                needle_depths=needle_depths,
                extra_body=extra_body,
            )
            warmups.append(res)
            print_run_line(res, args.warmup)

        for r_idx in range(1, args.runs + 1):
            res = execute_concurrent_batch(
                phase="run",
                run_idx=r_idx,
                args=args,
                model=effective_model,
                chars_per_token=chars_per_token,
                needle_depths=needle_depths,
                extra_body=extra_body,
            )
            measured.append(res)
            print_run_line(res, args.runs)
        if monitor is not None:
            resources = monitor.stop()
    finally:
        if monitor is not None and resources is None:
            monitor.close()

    summary = summarize_all_runs(measured, identical_prompts=args.shared_prefix)
    print_final_summary(summary, resources)

    report = {
        "schema_version": 1,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "label": args.label,
        "base_url": args.base_url,
        "endpoint": args.endpoint,
        "model": effective_model,
        "config": {
            "concurrency": args.concurrency,
            "target_prompt_tokens": args.prompt_tokens,
            "max_tokens": args.max_tokens,
            "shared_prefix": args.shared_prefix,
            "needle": args.needle,
            "needle_depth": args.needle_depth,
            "resolved_needle_depths": needle_depths if args.needle else None,
            "temperature": args.temperature,
            "top_p": args.top_p,
            "seed": args.seed,
            "thinking_mode": args.thinking_mode,
            "cache_prompt": args.cache_prompt,
            "runs": args.runs,
            "warmup": args.warmup,
            "chars_per_token": chars_per_token,
            "calibrated": calibrated,
        },
        "resources": resources,
        "summary": summary,
        "warmups": warmups,
        "runs": measured,
    }
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"\nSaved JSON report to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
