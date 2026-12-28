#!/usr/bin/env python3
"""Measure reuse of new text prefixes after filling the checkpoint pool."""

import argparse
import json
import random
import string
from pathlib import Path

from http_batch_bench import run_batch


def batches(model, control, seed):
    def request(key, repetitions, turn):
        system = key + " " + " Study the operating procedures and follow the instructions carefully." * repetitions
        return {
            "model": model,
            "enable_thinking": False,
            "max_tokens": 1,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": turn + " Suggest a color for a new bike."},
            ],
        }

    rng = random.Random(seed)

    def key():
        return "".join(rng.choices(string.ascii_uppercase, k=16))

    # Keep the measured prompts identical with and without pressure.
    for i in range(5):
        batch = [request(key(), 1, "Request") for _ in range(32)]
        if not control:
            yield f"fill{i}", batch
    prefixes = [key() for _ in range(12)]
    yield "seed", [request(k, 260, "Seed") for k in prefixes]
    yield "churn", [request(key(), 263, "Churn") for _ in prefixes]
    yield "probe", [request(k, 260, "Followup") for k in prefixes]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--model", default="qwen4-35b-a3b")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--control", action="store_true", help="Skip the initial 160 short requests")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    results = {}
    for name, requests in batches(args.model, args.control, args.seed):
        result = run_batch(args.base_url, requests, 180, "length")
        results[name] = result
        prompt = sum(row["prompt_tokens"] for row in result["rows"])
        cached = sum(row["cached_tokens"] for row in result["rows"])
        print(f"{name}  {result['wall_s']:.3f}s  cached {cached}/{prompt}")
    args.output.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
