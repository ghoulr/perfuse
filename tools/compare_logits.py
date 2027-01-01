#!/usr/bin/env python3
"""Compare complete teacher-forced distributions, in nats, one position at a time."""

import argparse
import json
import math
import struct


def read_header(stream):
    header = json.loads(stream.readline())
    tokens, vocab, dtype = header["tokens"], header["vocab_size"], header["dtype"]
    if type(vocab) is not int or vocab <= 0 or dtype not in ("fp16", "bf16", "fp32"):
        raise ValueError("Invalid vocabulary size or logits dtype")
    if not isinstance(tokens, list) or len(tokens) < 2 or any(
        type(t) is not int or not 0 <= t < vocab for t in tokens
    ):
        raise ValueError("Expected at least two in-vocabulary token IDs")
    return tokens, vocab, dtype


def read_distribution(stream, position, vocab, dtype):
    size = vocab * (4 if dtype == "fp32" else 2)
    row = stream.read(8 + size)
    if len(row) != 8 + size:
        raise ValueError(f"Truncated row at position {position}")
    index, sampled = struct.unpack_from("<II", row)
    if index != position:
        raise ValueError(f"Expected position {position}, got {index}")

    if dtype == "bf16":
        # BF16 occupies the high half of an IEEE binary32 word.
        data = bytearray(4 * vocab)
        data[2::4], data[3::4] = row[8::2], row[9::2]
    else:
        data = row[8:]
    fmt = "e" if dtype == "fp16" else "f"
    logits = struct.unpack(f"<{vocab}{fmt}", data)
    if not all(map(math.isfinite, logits)):
        raise ValueError(f"Non-finite logits at position {position}")
    peak = max(logits)
    if sampled >= vocab or logits[sampled] != peak:
        raise ValueError(f"Greedy sample disagrees with logits at position {position}")
    log_z = math.log(math.fsum(math.exp(x - peak) for x in logits))
    return logits.index(peak), [x - peak - log_z for x in logits]


def compare(reference, candidate):
    tokens, vocab, ref_dtype = read_header(reference)
    other, width, cand_dtype = read_header(candidate)
    if tokens != other or vocab != width:
        raise ValueError("Token sequence or vocabulary size mismatch")

    rows = []
    for i, target in enumerate(tokens[1:], 1):
        ref_top, p = read_distribution(reference, i, vocab, ref_dtype)
        cand_top, q = read_distribution(candidate, i, vocab, cand_dtype)
        kl = math.fsum(math.exp(a) * (a - b) for a, b in zip(p, q))
        rows.append(dict(position=i, target=target, ref_logp=p[target], cand_logp=q[target],
                         ref_top1=ref_top, cand_top1=cand_top, kl=max(0.0, kl)))
    if reference.read(1) or candidate.read(1):
        raise ValueError("Trailing data after last position")
    return dict(vocab_size=vocab, positions=len(rows), rows=rows,
                mean_kl=math.fsum(r["kl"] for r in rows) / len(rows),
                max_kl=max(r["kl"] for r in rows),
                top1_agreement=sum(r["ref_top1"] == r["cand_top1"] for r in rows) / len(rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference")
    parser.add_argument("candidate")
    parser.add_argument("--max-kl", type=float, help="Fail if any position exceeds this KL")
    parser.add_argument("--min-top1", type=float, default=0, help="Minimum top-1 agreement in [0,1]")
    args = parser.parse_args()
    if args.max_kl is not None and not 0 <= args.max_kl < math.inf:
        parser.error("--max-kl must be finite and non-negative")
    if not 0 <= args.min_top1 <= 1:
        parser.error("--min-top1 must be in [0,1]")
    with open(args.reference, "rb") as ref, open(args.candidate, "rb") as cand:
        result = compare(ref, cand)
    print(json.dumps(result, allow_nan=False))
    return int((args.max_kl is not None and result["max_kl"] > args.max_kl)
               or result["top1_agreement"] < args.min_top1)


if __name__ == "__main__":
    raise SystemExit(main())
