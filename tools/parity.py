#!/usr/bin/env python3
"""Check generation parity on a fresh, otherwise idle Perfuse HTTP server."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from itertools import zip_longest
from pathlib import Path
from threading import Barrier

from verify import ERRORS, builtin_cases, check_response, exercise, post, request, require, write_report


# Solid red 96x96 RGB PNG.
IMAGE = {"type": "image_url", "image_url": {"url": (
    "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAGAAAABgCAIAAABt+uBvAAAAiklEQVR42u3QMQ0AAAjAsPk3"
    "DQ44uZpUQZvioECQIEGCBAkSJAhBggQJEiRIkCAECRIkSJAgQYJQIEiQIEGCBAkShCBBggQJEiRIEIIECRIkSJAgQQgS"
    "JEiQIEGCBAlCkCBBggQJEiQIQYIECRIkSJAgBAkSJEiQIEGCBCFIkCBBggQJEoQgQYIeLWwZ3g4lE9hgAAAAAElFTkSuQmCC"
)}}
GREEDY = dict(seed=42, temperature=0, top_k=0, top_p=1, presence_penalty=0,
              frequency_penalty=0, repetition_penalty=1, max_tokens=64)
PENALTIES = dict(presence_penalty=0.2, frequency_penalty=0.1, repetition_penalty=1.05)


def cases(args):
    builtins = builtin_cases(1)
    schema = builtins["structured"]["request"]
    # A prior turn beyond 256 tokens gives recurrent models a replayable checkpoint.
    catalog = {"type": "text", "text": "Reference numbers: " + " ".join(f"{i:04}" for i in range(128))}
    for name, parts, sampling in (("image", [IMAGE, catalog], PENALTIES), ("text", [catalog], {})):
        messages = [{"role": "user", "content": parts}, {"role": "assistant", "content": "OK."},
                    *schema["messages"]]
        for model in [args.model, *args.lora]:
            yield model, name, {"request": {**schema, "messages": messages, **sampling},
                                "json": builtins["structured"]["json"], "cache": True}
    for model in [args.model, *args.lora]:
        yield model, "completion", builtins["completion"]
    prompt = {"type": "text", "text": "What color fills the image? Return only a JSON object "
              "with the single key color and a lowercase English color name."}
    yield args.model, "sample", {
        "request": {"messages": [{"role": "user", "content": [IMAGE, prompt]}],
                    "response_format": {"type": "json_object"}, "temperature": 0.5,
                    "top_k": 20, "top_p": 0.95, **PENALTIES},
        "json": {"color": "red"},
    }
    tool = builtins["tools"]
    tool["request"]["messages"].insert(0, {
        "role": "system",
        "content": "You are a code lookup service. Respond with the exact tool output, with no explanation or punctuation.",
    })
    yield args.model, "tools", tool


def stream_response(raw, body):
    frames = raw.replace("\r\n", "\n").split("\n\n")
    require(frames[-2:] == ["data: [DONE]", ""], "Missing final SSE [DONE]")
    events = []
    for frame in frames[:-2]:
        require(frame.startswith("data: "), "Malformed SSE frame")
        event = json.loads(frame[6:])
        require(event["model"] == body["model"], f"Wrong SSE model: {event['model']}")
        events.append(event)
    require(events, "Empty SSE response")
    usage = events.pop()
    require(usage["choices"] == [] and usage["usage"], "Missing final SSE usage")
    choice = {"finish_reason": None, "text": ""}
    message = {"content": ""}
    calls = []
    for event in events:
        require(event["id"] == usage["id"], "Inconsistent SSE request ID")
        require(event["usage"] is None and choice["finish_reason"] is None, "Unexpected SSE event order")
        chunk, = event["choices"]
        choice["finish_reason"] = chunk["finish_reason"]
        if "messages" not in body:
            choice["text"] += chunk["text"]
            continue
        delta = chunk["delta"]
        if "role" in delta:
            message["role"] = delta["role"]
        for key in ("content", "reasoning_content"):
            if key in delta:
                message[key] = message.get(key, "") + delta[key]
        for part in delta.get("tool_calls", []):
            require(part["index"] == 0, "Unexpected SSE tool index")
            if "id" in part:
                calls.append({"id": part["id"], "type": part["type"],
                              "function": {"name": part["function"]["name"], "arguments": ""}})
            require(len(calls) == 1, "Expected one SSE tool header before arguments")
            calls[0]["function"]["arguments"] += part["function"]["arguments"]
    if "messages" in body:
        if calls:
            message.update(tool_calls=calls, content=message["content"] or None)
        choice["message"] = message
    return {"model": usage["model"], "usage": usage["usage"], "choices": [choice]}


def counters(args):
    health = request(args, "/health")
    require(health["status"] == "ok", "Unhealthy server")
    if "mtp_stats" not in health:
        return (0, 0, 0), 0
    stats = health["mtp_stats"]
    if not isinstance(stats, dict):
        return None
    values = stats.get("rounds"), stats.get("drafted_tokens"), stats.get("accepted_tokens")
    peak = stats.get("max_drafts_seen")
    if not all(type(n) is int and 0 <= n < 2**64 for n in values):
        return None
    if "max_drafts_seen" in stats and not (type(peak) is int and 0 <= peak < 2**32):
        return None
    return values, peak


def check_speculation(args, before, result):
    # Keep valid responses for tool follow-ups and token comparisons even when counters fail.
    after = counters(args)
    if before is None or after is None:
        result["error"] = "Invalid /health mtp_stats"
        return
    initial, old_peak = before
    final, peak = after
    rounds, drafted, accepted = (b - a for a, b in zip(initial, final))
    result.update(rounds=rounds, drafted=drafted, accepted=accepted)
    # Inline chains can exceed the one-step proposal limit.
    limit = peak if peak is not None else 2**32 - 1
    valid = 0 <= rounds <= drafted <= rounds * limit and 0 <= accepted <= drafted
    if peak is not None and old_peak is not None and peak != old_peak:
        valid = valid and rounds > 0 and old_peak < peak <= drafted - rounds + 1
    if not valid:
        result["error"] = "Inconsistent speculation counters"
    elif args.speculation == "on" and not rounds:
        result["error"] = "No speculative rounds"
    elif args.speculation == "off" and drafted:
        result["error"] = "Unexpected speculative decoding"


def compare(reference, turn):
    if "token_ids" in turn:
        for i, (left, right) in enumerate(zip_longest(reference["token_ids"], turn["token_ids"])):
            require(left == right, f"token_ids[{i}]: expected {left}, got {right}")
    for key, value in turn["signature"].items():
        require(reference["signature"][key] == value, f"Mismatch: {key}")


def run_case(args, job, phase, reference=None, barrier=None):
    model, name, case = job
    stream = phase == "stream"
    body = {**GREEDY, **case["request"], "model": model, "stream": stream, "return_token_ids": not stream}
    if stream:
        body["stream_options"] = {"include_usage": True}
    turns = []
    result = {"model": model, "case": name, "phase": phase, "turns": turns}

    def generate(args, body, run, tool=False):
        turn = {}
        run.append(turn)
        if barrier is None:
            before = counters(args)
        response = post(args, body)
        if stream:
            response = stream_response(response, body)
        message, signature, cached = check_response(body, response, tool)
        turn.update(signature=signature, cached_tokens=cached)
        if not stream:
            turn["token_ids"] = response["choices"][0]["token_ids"]
        if barrier is None:
            check_speculation(args, before, turn)
        if args.cache == "off" or (phase == "cold" and case.get("cache")):
            require(cached == 0, f"Unexpected prefix hit: {cached} tokens")
        elif phase == "warm" and case.get("cache"):
            require(cached * 2 >= signature["prompt_tokens"], f"Insufficient prefix hit: {cached} tokens")
        return message

    if barrier:
        barrier.wait()
    index = 0
    try:
        exercise(args, case, body, turns, generate)
        if reference is not None and "error" not in reference:
            for index, (expected, actual) in enumerate(zip(reference["turns"], turns, strict=True), 1):
                compare(expected, actual)
    except ERRORS as error:
        result["turn"] = index or len(turns)
        result["error"] = str(error)
    return result


def check_errors(args, results):
    chat = {"model": args.model, "messages": [{"role": "user", "content": "hello"}]}
    for name, body, status in [
        ("unknown model", {"model": "__missing__", "prompt": "hello"}, 404),
        ("stream token IDs", {**chat, "return_token_ids": True, "stream": True}, 400),
        ("missing schema", {**chat, "response_format": {"type": "json_schema"}}, 400),
        ("missing tools", {**chat, "tool_choice": "required"}, 400),
        ("invalid penalty", {**chat, "frequency_penalty": 3}, 400),
    ]:
        result = {"case": name, "phase": "negative"}
        results.append(result)
        try:
            error = post(args, body, status)["error"]
            code = "not_found" if status == 404 else "invalid_request"
            require(error["type"] == "invalid_request_error" and error["code"] == code and error["message"],
                    "Invalid error response")
        except ERRORS as error:
            result["error"] = str(error)


def run(args, results):
    ids = [m["id"] for m in request(args, "/v1/models")["data"]]
    for model in [args.model, *args.lora]:
        require(ids.count(model) == 1, f"Expected model exactly once: {model}")
    check_errors(args, results)
    jobs = list(cases(args))
    references = []
    for job in jobs:
        cold = run_case(args, job, "cold")
        references.append(cold)
        results.extend([cold, run_case(args, job, "warm", cold)])
    with ThreadPoolExecutor(max_workers=len(jobs)) as pool:
        for offset in range(2):
            before = counters(args)
            barrier = Barrier(len(jobs))
            futures = [pool.submit(run_case, args, job, ("mixed", "stream")[(i + offset) % 2], ref, barrier)
                       for i, (job, ref) in enumerate(zip(jobs, references))]
            results.extend(f.result() for f in futures)
            batch = {"phase": "batch", "index": offset}
            results.append(batch)
            check_speculation(args, before, batch)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--model", required=True)
    parser.add_argument("--lora", action="extend", nargs="+", default=[], help="Additional adapter aliases")
    parser.add_argument("--cache", choices=("on", "off"), required=True)
    parser.add_argument("--speculation", choices=("on", "off"), required=True)
    parser.add_argument("--timeout", type=float, default=180)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if len(set([args.model, *args.lora])) != len(args.lora) + 1:
        parser.error("Model and adapter aliases must be distinct")
    results = []
    report = {"cache": args.cache, "speculation": args.speculation, "status": "failed", "results": results}
    try:
        run(args, results)
        if not any("error" in item for row in results for item in [row, *row.get("turns", [])]):
            report["status"] = "passed"
    except ERRORS as error:
        report["error"] = str(error)
    return write_report(report, args.output)


if __name__ == "__main__":
    raise SystemExit(main())
