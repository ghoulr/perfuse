"""Compare deterministic, uncached SSE runs of the same requests across engines."""

import argparse
import json
import statistics
from pathlib import Path


def measure(case):
    runs = case["runs"]
    for run in runs:
        if not run["saw_done"] or run["finish_reason"] not in ("length", "stop"):
            raise ValueError("Incomplete SSE response")
        if run["token_count_source"] != "usage" or run["prompt_tokens"] is None or run["completion_tokens"] < 2:
            raise ValueError("Need server token counts and at least two generated tokens")
        if run["post_ttft_tok_s"] is None or run["decode_ms"] <= 0:
            raise ValueError("Need at least two non-empty SSE chunks and a positive decode duration")
        if run["usage"]["prompt_tokens_details"]["cached_tokens"] != 0:
            raise ValueError("Prefix cache hit during an uncached comparison")
    outputs = {(r["prompt_tokens"], r["completion_tokens"], r["output_sha256"]) for r in runs}
    if len(outputs) != 1:
        raise ValueError(f'Unstable output for {case["case_id"]}')
    prompt, count, digest = outputs.pop()
    return prompt, count, digest, statistics.median(r["decode_ms"] for r in runs)


def compare(paths):
    groups = {}
    for path in paths:
        report = json.loads(path.read_text())
        label = report["label"]
        if not label:
            raise ValueError(f"Missing --label in {path}")
        group = groups.setdefault(label, {})
        for case in report["cases"]:
            key = case["case_id"]
            if key in group:
                raise ValueError(f"Duplicate case {key} for {label}")
            if not case.get("request_sha256"):
                raise ValueError(f"Missing request digest in {path}. Rerun http_sse_bench.py")
            signature = (report["endpoint"], case["request_sha256"], len(case["warmups"]), len(case["runs"]))
            group[key] = signature, measure(case)

    if len(groups) < 2:
        raise ValueError("Provide reports for at least two distinct labels")
    cases = next(iter(groups.values())).keys()
    if any(group.keys() != cases for group in groups.values()):
        raise ValueError("Case sets differ between labels")
    matched = []
    identical = []
    print("Case (decode tok/s)", *groups, sep="\t")
    for key in cases:
        if len({group[key][0] for group in groups.values()}) != 1:
            raise ValueError(f"Request, warmup or run count differs for {key}")
        rows = [group[key][1] for group in groups.values()]
        if len({row[:2] for row in rows}) != 1:
            print(f"{key} (excluded)", *(f"{p} -> {n}" for p, n, _, _ in rows), sep="\t")
            continue
        matched.append(key)
        if len({row[2] for row in rows}) == 1:
            identical.append(key)
        print(key, *(f"{1000 * (n - 1) / ms:.2f}" for _, n, _, ms in rows), sep="\t")

    if not matched:
        raise ValueError("No cases with matching input and output lengths")
    for title, keys in (("Same lengths", matched), ("Same output", identical)):
        if keys:
            rates = []
            for group in groups.values():
                rows = [group[key][1] for key in keys]
                rate = 1000 * sum(n - 1 for _, n, _, _ in rows) / sum(ms for _, _, _, ms in rows)
                rates.append(f"{rate:.2f}")
            print(f"{title} ({len(keys)})", *rates, sep="\t")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", type=Path, nargs="+", help="Labeled http_sse_bench.py JSON files")
    compare(parser.parse_args().reports)
