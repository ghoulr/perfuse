#!/usr/bin/env python3
"""Time OpenAI-compatible transcriptions without logging audio or transcript text."""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import time
import wave
from pathlib import Path

from http_sse_bench import open_connection, percentile

MAX_UPLOAD_BYTES = 32 * 1024 * 1024
MIN_AUDIO_SAMPLES = 160


def upload(wav: bytes, model: str) -> tuple[str, bytes]:
    digest = hashlib.sha256(wav).hexdigest()
    boundary = "perfuse-" + digest[:24]
    fields = {"model": model, "language": "auto", "response_format": "json"}
    parts = [
        f'--{boundary}\r\nContent-Disposition: form-data; name="{key}"\r\n\r\n{value}\r\n'.encode()
        for key, value in fields.items()
    ]
    parts.extend(
        [
            f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="audio.wav"\r\n'
            "Content-Type: audio/wav\r\n\r\n".encode(),
            wav,
            f"\r\n--{boundary}--\r\n".encode(),
        ]
    )
    return f"multipart/form-data; boundary={boundary}", b"".join(parts)


def transcribe(base_url: str, content_type: str, body: bytes) -> tuple[float, str]:
    conn, prefix = open_connection(base_url, 120.0)
    try:
        start = time.perf_counter_ns()
        conn.request("POST", prefix + "/v1/audio/transcriptions", body, {"Content-Type": content_type})
        response = conn.getresponse()
        raw = response.read()
        ms = (time.perf_counter_ns() - start) / 1e6
        if response.status != 200:
            raise RuntimeError(f"Unexpected HTTP status {response.status}")
        text = json.loads(raw)["text"]
        if not isinstance(text, str):
            raise ValueError("Expected a transcription string")
        return ms, text
    finally:
        conn.close()


def measure(base_url: str, model: str, path: Path, warmup: int, runs: int) -> dict:
    with wave.open(str(path), "rb") as audio:
        if (audio.getnchannels(), audio.getsampwidth(), audio.getframerate()) != (1, 2, 16000):
            raise ValueError("Expected mono PCM16 WAV at 16 kHz")
        frames = audio.getnframes()
        if frames < MIN_AUDIO_SAMPLES:
            raise ValueError("Expected at least 10 ms (160 samples) of audio")
        seconds = frames / audio.getframerate()
    wav = path.read_bytes()
    content_type, body = upload(wav, model)
    if len(body) > MAX_UPLOAD_BYTES:
        raise ValueError(f"Upload body ({len(body)} bytes) exceeds {MAX_UPLOAD_BYTES}-byte server limit")
    payload = (content_type, body)
    for _ in range(warmup):
        transcribe(base_url, *payload)
    latencies, digests = [], []
    for _ in range(runs):
        ms, text = transcribe(base_url, *payload)
        latencies.append(round(ms, 3))
        digests.append(hashlib.sha256(text.encode()).hexdigest())
    return {
        "seconds": seconds,
        "audio_sha256": hashlib.sha256(wav).hexdigest(),
        "text_sha256": sorted(set(digests)),
        "latency_ms": latencies,
        "median_ms": statistics.median(latencies),
        "p95_ms": percentile(latencies, 95),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--model", default="cohere-transcribe-2.0")
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--runs", type=int, default=10)
    parser.add_argument("wav", type=Path, nargs="+")
    args = parser.parse_args()
    if args.warmup < 0 or args.runs < 1:
        parser.error("--warmup must be nonnegative and --runs must be positive")
    results = [measure(args.base_url, args.model, path, args.warmup, args.runs) for path in args.wav]
    report = {"model": args.model, "warmup": args.warmup, "runs": args.runs, "results": results}
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
