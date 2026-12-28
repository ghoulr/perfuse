#!/usr/bin/env python3
"""Release one finite batch of chat requests and validate complete SSE replies."""

import argparse
import concurrent.futures
import hashlib
import json
import threading
import time
from pathlib import Path

from http_long_concurrent_bench import run_sse_request


def peak_window_overlap(windows):
    """Peak simultaneous count of half-open [start, end) client-observed windows.

    Measures overlapping client receive windows from first token to stream end,
    not exact server-side batch membership.
    """
    events = []
    for start, end in windows:
        if end < start:
            raise ValueError(f"Invalid window: end ({end}) < start ({start})")
        if end > start:
            events.append((start, 1))
            events.append((end, -1))
    events.sort()
    active = 0
    peak = 0
    for _, delta in events:
        active += delta
        if active > peak:
            peak = active
    return peak


def run_batch(base_url, requests, timeout, expected_finish="stop"):
    if not requests:
        raise ValueError("Empty batch")
    released = []
    barrier = threading.Barrier(len(requests), action=lambda: released.append(time.perf_counter()), timeout=60)

    def send(body):
        payload = dict(body, stream=True, stream_options={**(body.get("stream_options") or {}), "include_usage": True})
        return run_sse_request(base_url, "chat", payload, None, timeout, barrier)

    with concurrent.futures.ThreadPoolExecutor(max_workers=len(requests)) as pool:
        results = list(pool.map(send, requests))

    rows = []
    for index, (body, result) in enumerate(zip(requests, results)):
        if not result["saw_done"] or result["finish_reason"] != expected_finish or result["token_count_source"] != "usage":
            raise RuntimeError(f"Request {index} incomplete or unexpected finish: {result['finish_reason']}")
        limit = body.get("max_completion_tokens")
        if limit is None:
            limit = body.get("max_tokens")
        if expected_finish == "length" and result["completion_tokens"] != limit:
            raise RuntimeError(f"Request {index} token count mismatch")
        fmt = body.get("response_format") or {}
        if fmt.get("type") == "json_schema":
            import jsonschema

            schema = fmt["json_schema"]["schema"]
            jsonschema.validate(json.loads(result["_content_text"]), schema)
        row = {k: v for k, v in result.items() if not k.startswith("_")}
        row["start_s"] = result["_t0"] - released[0]
        row["first_token_s"] = result["_first_token_t"] - released[0]
        row["end_s"] = result["_t_end"] - released[0]
        rows.append(row)

    wall = max(row["end_s"] for row in rows)
    completion_tokens = sum(row["completion_tokens"] for row in rows)
    return {
        "batch_sha256": hashlib.sha256(json.dumps(requests, sort_keys=True).encode()).hexdigest(),
        "requests": len(rows),
        "completion_tokens": completion_tokens,
        "wall_s": wall,
        "requests_per_s": len(rows) / wall,
        "output_tokens_per_s": completion_tokens / wall,
        "last_start_s": max(row["start_s"] for row in rows),
        "last_first_token_s": max(row["first_token_s"] for row in rows),
        "first_end_s": min(row["end_s"] for row in rows),
        "peak_output_window_overlap": peak_window_overlap(
            (row["first_token_s"], row["end_s"]) for row in rows
        ),
        "rows": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("requests", type=Path, help="JSONL file with one chat request body per line")
    parser.add_argument("--base-url", required=True, help="Server URL without /v1")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--timeout", type=float, default=600)
    parser.add_argument("--expect-finish", choices=["stop", "length"], default="stop")
    args = parser.parse_args()
    with args.requests.open() as source:
        batch = run_batch(args.base_url, [json.loads(line) for line in source], args.timeout, args.expect_finish)
    args.output.write_text(json.dumps(batch, indent=2))
    print({key: value for key, value in batch.items() if key != "rows"})


if __name__ == "__main__":
    main()
