#!/usr/bin/env python3
"""Reusable single-stream OpenAI HTTP SSE benchmark client.

Measures TTFT, post-TTFT decode throughput, end-to-end duration, and
inter-chunk latency (ITL) against any OpenAI-compatible streaming server
(e.g., Perfuse or Seppia) using only the Python standard library.
"""

from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import math
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlparse


REGIONS = ("us-west-1", "us-east-1", "eu-central-1", "ap-northeast-1")


def expand_template(spec: dict[str, Any]) -> str:
    """Deterministically expand a structured long-input prompt template."""
    parts = [spec.get("prefix", "")]
    entry_fmt = spec["entry"]
    count = int(spec["repeat_count"])
    for idx in range(1, count + 1):
        # Deterministic pseudo-varying metrics so each shard is distinct and
        # the top outliers are unambiguous without storing redundant boilerplate.
        p50 = 18 + ((idx * 17) % 35)
        p95 = p50 + 25 + ((idx * 31) % 90)
        if idx == 19:
            p95 = 248
        elif idx == 43:
            p95 = 231
        elif idx == 58:
            p95 = 219
        queue = 2 + ((idx * 13) % 24)
        if idx == 31:
            queue = 84
        elif idx == 52:
            queue = 71
        kv_util = 42 + ((idx * 7) % 53)
        if idx in (19, 43, 58):
            kv_util = 91 + (idx % 6)
        parts.append(
            entry_fmt.format(
                idx=idx,
                region=REGIONS[(idx - 1) % len(REGIONS)],
                batch=1 if idx % 3 else 2,
                chunk=2048 if idx % 2 else 4096,
                p50=p50,
                p95=p95,
                queue=queue,
                kv_util=kv_util,
                retries=(idx * 3) % 5,
                pool=f"p{(idx - 1) % 8}",
                reqs=120 + (idx * 19) % 200,
                stalls=(idx * 5) % 11,
                evictions=(idx * 2) % 9,
            )
        )
    parts.append(spec.get("suffix", ""))
    return "".join(parts)


def materialize_messages(raw_messages: list[dict[str, Any]]) -> list[dict[str, str]]:
    messages: list[dict[str, str]] = []
    for msg in raw_messages:
        if "template" in msg:
            content = expand_template(msg["template"])
        else:
            content = str(msg["content"])
        messages.append({"role": str(msg["role"]), "content": content})
    return messages


def load_suite(path: Path, selected_cases: list[str] | None) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    suite = json.loads(path.read_text(encoding="utf-8"))
    cases = list(suite["cases"])
    if selected_cases:
        wanted = set(selected_cases)
        cases = [c for c in cases if c["id"] in wanted]
        missing = wanted - {c["id"] for c in cases}
        if missing:
            raise ValueError(f"Unknown case id(s) in --cases: {sorted(missing)}")
    if not cases:
        raise ValueError("Benchmark suite has no selected cases")
    for case in cases:
        if "messages" in case:
            case["messages"] = materialize_messages(case["messages"])
    return suite, cases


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


def resolve_model_id(base_url: str, api_key: str | None, timeout: float) -> str:
    conn, prefix = open_connection(base_url, timeout)
    try:
        headers = {"Accept": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        conn.request("GET", f"{prefix}/v1/models", headers=headers)
        resp = conn.getresponse()
        body = resp.read().decode("utf-8", errors="replace")
        if resp.status != 200:
            raise RuntimeError(f"GET /v1/models failed with HTTP {resp.status}: {body[:300]}")
        payload = json.loads(body)
        data = payload.get("data") or []
        if not data or not isinstance(data[0], dict) or not data[0].get("id"):
            raise RuntimeError(f"GET /v1/models returned no model ids: {body[:300]}")
        return str(data[0]["id"])
    finally:
        conn.close()


def query_gpu_memory_mib(gpu_index: int) -> dict[str, Any]:
    out = subprocess.check_output(
        [
            "nvidia-smi",
            "-i",
            str(gpu_index),
            "--query-gpu=index,name,driver_version,memory.total,memory.used,memory.free",
            "--format=csv,noheader,nounits",
        ],
        text=True,
        timeout=5,
    ).strip()
    if not out:
        raise RuntimeError(f"nvidia-smi returned empty output for GPU {gpu_index}")
    parts = [p.strip() for p in out.splitlines()[0].split(",")]
    if len(parts) < 6:
        raise RuntimeError(f"Unexpected nvidia-smi CSV output for GPU {gpu_index}: {out!r}")
    return {
        "gpu_index": int(parts[0]),
        "gpu_name": parts[1],
        "driver_version": parts[2],
        "memory_total_mib": int(parts[3]),
        "memory_used_mib": int(parts[4]),
        "memory_free_mib": int(parts[5]),
    }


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
            "median_ms": None,
            "mean_ms": None,
            "p95_ms": None,
            "p99_ms": None,
            "max_ms": None,
        }
    p95 = percentile(intervals_ms, 95.0)
    p99 = percentile(intervals_ms, 99.0)
    return {
        "count": len(intervals_ms),
        "min_ms": round(min(intervals_ms), 3),
        "median_ms": round(statistics.median(intervals_ms), 3),
        "mean_ms": round(statistics.mean(intervals_ms), 3),
        "p95_ms": round(p95, 3) if p95 is not None else None,
        "p99_ms": round(p99, 3) if p99 is not None else None,
        "max_ms": round(max(intervals_ms), 3),
    }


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


def build_request_body(
    case: dict[str, Any],
    model: str,
    args: argparse.Namespace,
    suite_defaults: dict[str, Any],
    extra_body: dict[str, Any],
) -> dict[str, Any]:
    max_tokens = args.max_tokens if args.max_tokens is not None else int(case.get("max_tokens", 128))
    temperature = (
        args.temperature
        if args.temperature is not None
        else float(suite_defaults.get("temperature", 0.0))
    )
    top_p = args.top_p if args.top_p is not None else float(suite_defaults.get("top_p", 1.0))

    body: dict[str, Any] = {
        "model": model,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": top_p,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if args.endpoint == "chat":
        body["messages"] = case["messages"]
    else:
        body["prompt"] = "\n\n".join(
            f"{m['role']}: {m['content']}" for m in case["messages"]
        )

    seed = args.seed if args.seed is not None else suite_defaults.get("seed")
    if seed is not None:
        body["seed"] = int(seed)
    if args.top_k is not None:
        body["top_k"] = int(args.top_k)
    if args.thinking_mode != "omit":
        enable_thinking = args.thinking_mode == "on"
        body["enable_thinking"] = enable_thinking
        body["chat_template_kwargs"] = {"enable_thinking": enable_thinking}
    if args.cache_prompt != "omit":
        body["cache_prompt"] = args.cache_prompt == "true"

    body.update(extra_body)
    return body


def effective_thinking_mode(body: dict[str, Any]) -> Any:
    """Derive effective thinking_mode from the final request body (top-level wins)."""
    kwargs = body.get("chat_template_kwargs")
    kwargs_dict = kwargs if isinstance(kwargs, dict) else {}

    val = body.get("enable_thinking")
    if val is None:
        val = kwargs_dict.get("enable_thinking")
    if val is not None:
        return ("on" if val else "off") if isinstance(val, bool) else val

    effort = body.get("reasoning_effort")
    if effort is None:
        effort = kwargs_dict.get("reasoning_effort")
    if isinstance(effort, str) and effort.strip():
        return "off" if effort.strip().lower() == "off" else "on"
    return "omit"


def effective_cache_prompt(body: dict[str, Any]) -> Any:
    """Derive effective cache_prompt state from the final request body."""
    if "cache_prompt" not in body:
        return "omit"
    val = body["cache_prompt"]
    if isinstance(val, bool):
        return "true" if val else "false"
    return val


def run_sse_request(
    base_url: str,
    endpoint: str,
    body: dict[str, Any],
    api_key: str | None,
    timeout: float,
) -> dict[str, Any]:
    path_suffix = "/v1/chat/completions" if endpoint == "chat" else "/v1/completions"
    payload_bytes = json.dumps(body, ensure_ascii=False).encode("utf-8")
    headers = {
        "Content-Type": "application/json",
        "Accept": "text/event-stream",
        "Connection": "close",
    }
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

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
            # Use HTTPResponse.readline() so Transfer-Encoding: chunked SSE frames
            # are transparently dechunked without waiting for the stream to close.
            raw_line = resp.readline()
            if not raw_line:
                if event_name is not None or data_lines:
                    handle_sse_event(event_name, data_lines, time.perf_counter())
                break
            line = raw_line.decode("utf-8", errors="replace").rstrip("\r\n")
            if not line:
                # Timestamp when the full SSE event boundary arrives, not on its first data: line.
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

    total_ms = (t_end - t0) * 1000.0
    ttft_ms = (first_token_t - t0) * 1000.0
    first_event_ms = (first_event_t - t0) * 1000.0 if first_event_t is not None else ttft_ms
    decode_ms = max(0.0, (t_end - first_token_t) * 1000.0)
    intervals_ms = [(b - a) * 1000.0 for a, b in zip(token_times, token_times[1:])]

    prompt_tokens = None
    completion_tokens = None
    token_count_source = "sse_chunks"
    if isinstance(usage, dict):
        if isinstance(usage.get("prompt_tokens"), int):
            prompt_tokens = usage["prompt_tokens"]
        if isinstance(usage.get("completion_tokens"), int):
            completion_tokens = usage["completion_tokens"]
            token_count_source = "usage"

    token_chunks = len(token_times)
    effective_completion_tokens = completion_tokens if completion_tokens is not None else token_chunks
    # Require at least 2 non-empty delta chunks so a single multi-token flush does not
    # divide by the tiny trailing wait before [DONE] and inflate decode throughput.
    post_ttft_tok_s = (
        (effective_completion_tokens - 1) / (decode_ms / 1000.0)
        if token_chunks >= 2 and effective_completion_tokens > 1 and decode_ms > 0.0
        else None
    )
    e2e_tok_s = (
        effective_completion_tokens / (total_ms / 1000.0)
        if effective_completion_tokens > 0 and total_ms > 0.0
        else None
    )
    tokens_per_chunk = (
        completion_tokens / token_chunks
        if completion_tokens is not None and token_chunks > 0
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
        "completion_tokens": effective_completion_tokens,
        "token_count_source": token_count_source,
        "token_chunks": token_chunks,
        "content_chunks": len(content_parts),
        "reasoning_chunks": len(reasoning_parts),
        "tokens_per_chunk": round(tokens_per_chunk, 3) if tokens_per_chunk is not None else None,
        "first_event_ms": round(first_event_ms, 3),
        "ttft_ms": round(ttft_ms, 3),
        "decode_ms": round(decode_ms, 3),
        "total_ms": round(total_ms, 3),
        "post_ttft_tok_s": round(post_ttft_tok_s, 2) if post_ttft_tok_s is not None else None,
        "e2e_tok_s": round(e2e_tok_s, 2) if e2e_tok_s is not None else None,
        "itl_ms": summarize_intervals(intervals_ms),
        "output_chars": len(reasoning_text) + len(content_text),
        "content_chars": len(content_text),
        "reasoning_chars": len(reasoning_text),
        "output_sha256": output_sha256,
        "usage": usage,
    }


def agg_metric(runs: list[dict[str, Any]], key: str) -> dict[str, float | None]:
    vals = [float(r[key]) for r in runs if r.get(key) is not None]
    if not vals:
        return {"median": None, "mean": None, "min": None, "max": None}
    return {
        "median": round(statistics.median(vals), 3),
        "mean": round(statistics.mean(vals), 3),
        "min": round(min(vals), 3),
        "max": round(max(vals), 3),
    }


def agg_itl(runs: list[dict[str, Any]], subkey: str) -> float | None:
    vals = [float(r["itl_ms"][subkey]) for r in runs if r["itl_ms"].get(subkey) is not None]
    return round(statistics.median(vals), 3) if vals else None


def summarize_case(case_id: str, runs: list[dict[str, Any]]) -> dict[str, Any]:
    sources = sorted({r["token_count_source"] for r in runs})
    if len(sources) != 1:
        raise RuntimeError(
            f"Inconsistent token_count_source across runs for case {case_id!r}: {sources}"
        )
    prompt_tokens_all = [r["prompt_tokens"] for r in runs]
    unique_prompt_tokens = {p for p in prompt_tokens_all}
    if len(unique_prompt_tokens) != 1:
        raise RuntimeError(
            f"Inconsistent prompt_tokens across runs for case {case_id!r}: {prompt_tokens_all}"
        )

    hashes = sorted({r["output_sha256"] for r in runs})
    comp_tokens = [r["completion_tokens"] for r in runs if r["completion_tokens"] is not None]
    tpc_vals = [r["tokens_per_chunk"] for r in runs if r["tokens_per_chunk"] is not None]
    return {
        "case_id": case_id,
        "runs": len(runs),
        "prompt_tokens": prompt_tokens_all[0],
        "completion_tokens_median": round(statistics.median(comp_tokens), 1) if comp_tokens else None,
        "token_count_source": sources[0],
        "tokens_per_chunk_median": round(statistics.median(tpc_vals), 3) if tpc_vals else None,
        "ttft_ms": agg_metric(runs, "ttft_ms"),
        "post_ttft_tok_s": agg_metric(runs, "post_ttft_tok_s"),
        "e2e_tok_s": agg_metric(runs, "e2e_tok_s"),
        "total_ms": agg_metric(runs, "total_ms"),
        "itl_median_ms": agg_itl(runs, "median_ms"),
        "itl_p95_ms": agg_itl(runs, "p95_ms"),
        "itl_max_ms": agg_itl(runs, "max_ms"),
        "deterministic_output": len(hashes) == 1,
        "output_sha256_unique": hashes,
    }


def fmt(val: float | int | None, digits: int = 1) -> str:
    if val is None:
        return "-"
    if isinstance(val, int):
        return str(val)
    return f"{val:.{digits}f}"


def print_summary_table(summaries: list[dict[str, Any]]) -> None:
    header = (
        f"{'case':<12} {'in_tok':>6} {'out':>7} {'ttft_ms':>9} "
        f"{'post_rate':>9} {'e2e_rate':>8} {'unit':>5} {'total_ms':>9} "
        f"{'itl_p50':>8} {'itl_p95':>8} {'tok/chk':>7} {'det':>4}"
    )
    print(header)
    print("-" * len(header))
    for s in summaries:
        unit = "tok/s" if s["token_count_source"] == "usage" else "chk/s"
        print(
            f"{s['case_id']:<12} "
            f"{fmt(s['prompt_tokens'], 0):>6} "
            f"{fmt(s['completion_tokens_median'], 0):>7} "
            f"{fmt(s['ttft_ms']['median'], 1):>9} "
            f"{fmt(s['post_ttft_tok_s']['median'], 1):>9} "
            f"{fmt(s['e2e_tok_s']['median'], 1):>8} "
            f"{unit:>5} "
            f"{fmt(s['total_ms']['median'], 1):>9} "
            f"{fmt(s['itl_median_ms'], 2):>8} "
            f"{fmt(s['itl_p95_ms'], 2):>8} "
            f"{fmt(s['tokens_per_chunk_median'], 2):>7} "
            f"{'yes' if s['deterministic_output'] else 'no':>4}"
        )


def parse_args(argv: list[str]) -> argparse.Namespace:
    default_suite = Path(__file__).resolve().parent / "prompts" / "solo_35b.json"
    parser = argparse.ArgumentParser(
        description="Single-stream OpenAI HTTP SSE benchmark client for Perfuse / Seppia."
    )
    parser.add_argument("--base-url", default="http://127.0.0.1:8000", help="Server base URL")
    parser.add_argument("--model", default=None, help="Model id (default: auto-detect via /v1/models)")
    parser.add_argument("--endpoint", choices=("chat", "completions"), default="chat")
    parser.add_argument("--suite", type=Path, default=default_suite, help="Prompt suite JSON path")
    parser.add_argument("--cases", default=None, help="Comma-separated subset of case IDs")
    parser.add_argument("--warmup", type=int, default=1, help="Warmup iterations per case")
    parser.add_argument("--runs", type=int, default=3, help="Measured iterations per case")
    parser.add_argument("--max-tokens", type=int, default=None, help="Override max_tokens for all cases")
    parser.add_argument("--temperature", type=float, default=None, help="Override sampling temperature")
    parser.add_argument("--top-p", type=float, default=None, help="Override sampling top_p")
    parser.add_argument("--top-k", type=int, default=None, help="Optional top_k sampling parameter")
    parser.add_argument("--seed", type=int, default=None, help="Override sampling seed")
    parser.add_argument(
        "--thinking-mode",
        choices=("omit", "off", "on"),
        default="omit",
        help="Control enable_thinking / chat_template_kwargs fields in request body",
    )
    parser.add_argument(
        "--cache-prompt",
        choices=("omit", "false", "true"),
        default="omit",
        help="Optional cache_prompt boolean in request body (supported by Seppia v0.8.4+)",
    )
    parser.add_argument(
        "--extra-body",
        default=None,
        help="Optional JSON object merged into each request body",
    )
    parser.add_argument("--api-key", default=None, help="Optional Bearer API key")
    parser.add_argument("--timeout", type=float, default=300.0, help="HTTP socket timeout in seconds")
    parser.add_argument("--label", default="", help="Optional run label stored in JSON output")
    parser.add_argument("--record-vram", action="store_true", help="Record nvidia-smi memory snapshots")
    parser.add_argument("--gpu-index", type=int, default=0, help="GPU index queried when --record-vram is set")
    parser.add_argument("--output", type=Path, default=None, help="Optional path to save JSON report")
    return parser.parse_args(argv)


def main(argv: list[str]) -> int:
    args = parse_args(argv)
    if args.warmup < 0 or args.runs <= 0:
        raise ValueError("--warmup must be >= 0 and --runs must be >= 1")
    extra_body = json.loads(args.extra_body) if args.extra_body else {}
    if not isinstance(extra_body, dict):
        raise ValueError("--extra-body must decode to a JSON object")

    selected = [c.strip() for c in args.cases.split(",") if c.strip()] if args.cases else None
    suite, cases = load_suite(args.suite, selected)
    suite_defaults = suite.get("defaults", {})
    if "model" in extra_body:
        model = extra_body["model"]
    else:
        model = args.model or resolve_model_id(args.base_url, args.api_key, args.timeout)

    first_body = build_request_body(cases[0], model, args, suite_defaults, extra_body)
    effective_model = first_body.get("model")
    effective_thinking = effective_thinking_mode(first_body)
    effective_cache = effective_cache_prompt(first_body)

    vram_before = query_gpu_memory_mib(args.gpu_index) if args.record_vram else None
    case_results: list[dict[str, Any]] = []
    summaries: list[dict[str, Any]] = []

    print(
        f"Benchmarking model={effective_model} endpoint={args.endpoint} url={args.base_url} "
        f"warmup={args.warmup} runs={args.runs} thinking={effective_thinking} "
        f"cache_prompt={effective_cache}",
        flush=True,
    )

    for case_idx, case in enumerate(cases):
        case_id = case["id"]
        body = (
            first_body
            if case_idx == 0
            else build_request_body(case, model, args, suite_defaults, extra_body)
        )
        warmups: list[dict[str, Any]] = []
        measured: list[dict[str, Any]] = []

        for phase, total, bucket in (
            ("warmup", args.warmup, warmups),
            ("run", args.runs, measured),
        ):
            for idx in range(1, total + 1):
                res = run_sse_request(args.base_url, args.endpoint, body, args.api_key, args.timeout)
                bucket.append(res)
                unit = "tok/s" if res["token_count_source"] == "usage" else "chk/s"
                extra = (
                    f" itl_p50={res['itl_ms']['median_ms']}ms "
                    f"itl_p95={res['itl_ms']['p95_ms']}ms finish={res['finish_reason']}"
                    if phase == "run"
                    else ""
                )
                print(
                    f"  [{case_id}] {phase} {idx}/{total}: "
                    f"ttft={res['ttft_ms']}ms post={res['post_ttft_tok_s']}{unit} "
                    f"out={res['completion_tokens']} total={res['total_ms']}ms{extra}",
                    flush=True,
                )

        summary = summarize_case(case_id, measured)
        summaries.append(summary)
        case_results.append(
            {
                "case_id": case_id,
                "category": case.get("category"),
                "request_sha256": hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest(),
                "request_params": {
                    "max_tokens": (
                        body["max_completion_tokens"]
                        if body.get("max_completion_tokens") is not None
                        else body.get("max_tokens")
                    ),
                    "temperature": body.get("temperature"),
                    "top_p": body.get("top_p"),
                    "seed": body.get("seed"),
                    "top_k": body.get("top_k"),
                    "thinking_mode": effective_thinking_mode(body),
                    "cache_prompt": effective_cache_prompt(body),
                },
                "warmups": warmups,
                "runs": measured,
                "summary": summary,
            }
        )

    vram_after = query_gpu_memory_mib(args.gpu_index) if args.record_vram else None
    print()
    print_summary_table(summaries)

    report = {
        "schema_version": 1,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "label": args.label,
        "suite_name": suite.get("name"),
        "base_url": args.base_url,
        "endpoint": args.endpoint,
        "model": effective_model,
        "warmup": args.warmup,
        "runs": args.runs,
        "thinking_mode": effective_thinking,
        "cache_prompt": effective_cache,
        "vram_before": vram_before,
        "vram_after": vram_after,
        "cases": case_results,
    }
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"\nSaved JSON report to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
