"""Compare deterministic, uncached SSE runs of the same requests across engines."""

import argparse
import json
import statistics
from pathlib import Path


def measure(key, runs, *, blood):
    for run in runs:
        if (not blood and not run["saw_done"]) or run["finish_reason"] not in ("length", "stop"):
            raise ValueError("Incomplete SSE response")
        if (not blood and run["token_count_source"] != "usage") or run["prompt_tokens"] is None or run["completion_tokens"] < 2:
            raise ValueError("Need server token counts and at least two generated tokens")
        if (run["token_chunks"] < 2 if blood else run["post_ttft_tok_s"] is None) or run["decode_ms"] <= 0:
            raise ValueError("Need at least two non-empty SSE chunks and a positive decode duration")
        cached = run["cached_tokens"] if blood else run["usage"]["prompt_tokens_details"]["cached_tokens"]
        if cached != 0:
            raise ValueError("Prefix cache hit during an uncached comparison")
    outputs = {(r["prompt_tokens"], r["completion_tokens"], r["output_sha256"]) for r in runs}
    if len(outputs) != 1:
        raise ValueError(f'Unstable output for {key}')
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
        blood = isinstance(report["cases"], dict)
        cases = report["cases"].items() if blood else ((c["case_id"], c) for c in report["cases"])
        for key, case in cases:
            if key in group:
                raise ValueError(f"Duplicate case {key} for {label}")
            runs = case["runs"]
            if blood:
                # The Blood client requires [DONE] and server usage before writing a row.
                digests = {batch["batch_sha256"] for batch in runs}
                if len(digests) != 1 or any(len(batch["rows"]) != 1 for batch in runs):
                    raise ValueError(f"Expected repeated solo requests for {key}")
                digest, warmup = digests.pop(), report["warmup"]
                runs = [batch["rows"][0] for batch in runs]
            else:
                digest, warmup = case.get("request_sha256"), len(case["warmups"])
            if not digest:
                raise ValueError(f"Missing request digest in {path}. Rerun perfuse-bench solo")
            signature = (report["endpoint"], digest, warmup, len(runs))
            group[key] = signature, measure(key, runs, blood=blood)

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
    parser.add_argument("reports", type=Path, nargs="+", help="Labeled solo JSON reports")
    compare(parser.parse_args().reports)
