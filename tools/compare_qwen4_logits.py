"""Score teacher-forced Qwen4 assistant logits in token order, without loading the full trace."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def targets(path):
    for sample in json.loads(path.read_text()):
        start, end, tokens = sample["start"], sample["end"], sample["tokens"]
        if not 1 <= start < end <= len(tokens) or min(tokens) < 0 or max(tokens) >= 248320:
            raise ValueError("Invalid Qwen4 token trace")
        yield from enumerate(tokens[start:end], start=start + 1)


def log_probs(logits):
    x = logits.astype(np.float64)
    x -= x.max()
    return x - np.log(np.exp(x).sum())


def summarize(rows):
    kl, agree, ref, test = np.mean(rows, axis=0)
    return {
        "tokens": len(rows),
        "kl_nats": kl,
        "top1_agreement": agree,
        "ref_ppl": np.exp(ref),
        "test_ppl": np.exp(test),
    }


def compare(trace, reference, candidate):
    labels = list(targets(trace))
    if not labels:
        raise ValueError("Empty trace")
    logits = [
        np.memmap(path, mode="r", dtype="<f2").reshape(len(labels), 248320) for path in (reference, candidate)
    ]
    buckets = {key: [] for key in ("all", "1-512", "513-2048", "2049-4096", ">2051")}
    for i, (position, token) in enumerate(labels):
        ref, test = (log_probs(matrix[i]) for matrix in logits)
        if not (np.isfinite(ref).all() and np.isfinite(test).all()):
            raise ValueError(f"Non-finite log probabilities at row {i}")
        row = (np.exp(ref) @ (ref - test), ref.argmax() == test.argmax(), -ref[token], -test[token])
        buckets["all"].append(row)
        if position <= 4096:
            key = "1-512" if position <= 512 else "513-2048" if position <= 2048 else "2049-4096"
            buckets[key].append(row)
        if position > 2051:
            buckets[">2051"].append(row)
    return {
        "trace_sha256": hashlib.sha256(trace.read_bytes()).hexdigest(),
        "scores": {k: summarize(rows) for k, rows in buckets.items() if rows},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.trace, args.reference, args.candidate), indent=2, allow_nan=False))
