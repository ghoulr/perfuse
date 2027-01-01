#!/usr/bin/env python3
"""Check greedy generation, prefix reuse and model behavior over Perfuse HTTP."""

import argparse
import hashlib
import json
import re
import time
from contextlib import closing
from http.client import HTTPException, HTTPConnection, HTTPSConnection
from pathlib import Path
from urllib.parse import urlsplit


PROMPTS = Path(__file__).resolve().parents[1] / "benchmarks" / "prompts"


def long_case(min_tokens):
    # Keep the original seed-42 verification fixture independent of the benchmark client.
    system = 'You are a precise technical analyst. Follow the user instructions exactly, stay concise, and answer in plain text without unnecessary preamble.'
    header = '[Session Salt: phase=verify run=0 req=0 id=326a2dd33e2159bf]\n\n'
    key = 'PK-9DB3-9139'
    needle = f'[ARCHIVAL RECORD] The secret verification passkey for this document is: {key}. Remember this exact passkey.'
    suffix = ('\n\nTask (Request #1):\n1. On the first line, output the exact verification passkey embedded in the document above (format: PK-XXXX-XXXX).\n'
              '2. Then write a short technical continuation summarizing the main operational themes of the document.')
    size = max(0, min_tokens * 6 - len(system + header + needle + suffix) - 64)
    blocks = (PROMPTS / "long.txt").read_text(encoding="utf-8").splitlines()
    parts = []
    length = 0
    while length < size:
        i = len(parts)
        part = f"[Section {i + 1:05d}] {blocks[(i + 42) % len(blocks)]}\n\n"
        parts.append(part)
        length += len(part)
    text = "".join(parts)
    if len(text) > size:
        cut = text.rfind(" ", 0, size)
        text = text[:size if cut < size // 2 else cut].rstrip()
    mid = round(len(text) / 2)
    para = text.find("\n\n", mid, mid + 258)
    if not text:
        body = needle
    elif para >= 0:
        body = text[:para + 2] + needle + "\n\n" + text[para + 2:]
    else:
        pos = text.find(" ", mid) + 1 or mid
        body = text[:pos] + "\n\n" + needle + "\n\n" + text[pos:]
    messages = [{"role": "system", "content": system}, {"role": "user", "content": header + body + suffix}]
    return {"request": {"messages": messages, "max_tokens": 96}, "needle": key, "cache": True}


def require(condition, error):
    if not condition:
        raise ValueError(error)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def builtin_cases(min_tokens):
    suite = json.loads((PROMPTS / "solo_35b.json").read_text(encoding="utf-8"))
    chat, = (case for case in suite["cases"] if case["id"] == "short_chat")
    schema = {
        "type": "object", "properties": {"city": {"type": "string", "enum": ["Tokyo", "Paris"]}},
        "required": ["city"], "additionalProperties": False,
    }
    return {
        "long": long_case(min_tokens),
        "completion": {"request": {"prompt": "France: Paris\nJapan: Tokyo\nItaly:", "max_tokens": 16}},
        "chat": {"request": {"messages": chat["messages"], "max_tokens": chat["max_tokens"]}},
        "structured": {
            "request": {
                "messages": [{"role": "user", "content": "Return the capital of Japan as JSON with key city."}],
                "response_format": {"type": "json_schema", "json_schema": {
                    "name": "capital", "strict": True, "schema": schema,
                }},
            },
            "json": {"city": "Tokyo"},
        },
        "tools": {
            "request": {
                "messages": [{"role": "user", "content": "Look up the station code for Tokyo using lookup. "
                              "Reply with only the exact code returned by the tool."}],
                "tools": [{"type": "function", "function": {"name": "lookup", "parameters": schema}}],
                "tool_choice": "required",
            },
            "tool_result": "TYO-7429",
        },
    }


def custom_cases(path):
    cases = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        case = json.loads(line)
        name = case.pop("id")
        require(isinstance(name, str) and name and name not in cases, "Invalid or duplicate case id")
        require(case.keys() <= {"request", "expected_text", "cache"}, f"{name}: unknown case field")
        require(isinstance(case["expected_text"], str) and case["expected_text"].strip(),
                f"{name}: expected_text must be nonempty")
        require(isinstance(case.get("cache", False), bool), f"{name}: cache must be boolean")
        cases[name] = case
    require(cases, "Empty suite")
    return cases


def request(args, path, body=None, status=200):
    url = urlsplit(args.base_url)
    require(url.scheme in ("http", "https") and url.hostname, "Invalid base URL")
    connect = HTTPSConnection if url.scheme == "https" else HTTPConnection
    prefix = url.path.rstrip("/")
    with closing(connect(url.hostname, url.port, timeout=args.timeout)) as conn:
        if body is None:
            conn.request("GET", prefix + path)
        else:
            conn.request("POST", prefix + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
        response = conn.getresponse()
        require(response.status == status, f"{path}: HTTP {response.status}, expected {status}")
        data = response.read().decode("utf-8")
        if status == 200 and body and body.get("stream"):
            require(response.headers.get_content_type() == "text/event-stream", "Expected SSE response")
            return data
        return json.loads(data)


def post(args, body, status=200):
    endpoint = "chat/completions" if "messages" in body else "completions"
    return request(args, f"/v1/{endpoint}", body, status)


def check_text(text):
    require(isinstance(text, str) and text.strip(), "Empty or invalid output")
    require(not re.search(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f\ud800-\udfff\ufffd]", text),
            "Invalid character in output")
    require(not re.search(r"(.{1,64})\1{7,}", text, re.DOTALL), "Repetitive output")


def check_response(body, response, tool):
    require(response["model"] == body["model"], f"Wrong response model: {response['model']}")
    choice, = response["choices"]
    reason = choice["finish_reason"]
    usage = response["usage"]
    prompt, count = usage["prompt_tokens"], usage["completion_tokens"]
    cached = usage["prompt_tokens_details"]["cached_tokens"]
    require(type(prompt) is int and prompt > 0 and type(cached) is int and 0 <= cached <= prompt,
            "Invalid prompt or cached token count")
    limit = body.get("max_completion_tokens")
    if limit is None:
        limit = body["max_tokens"]
    require(type(count) is int and 0 < count <= limit and type(usage["total_tokens"]) is int
            and usage["total_tokens"] == prompt + count, "Inconsistent token count")
    if not body["stream"]:
        ids = choice["token_ids"]
        require(isinstance(ids, list) and ids and all(type(i) is int and 0 <= i < 2**32 for i in ids),
                "Invalid token_ids")
        # EOS may be counted in usage without a corresponding Token event.
        valid_counts = (len(ids),) if reason == "length" else (len(ids), len(ids) + 1)
        require(count in valid_counts, "Inconsistent token count")
    complete = reason == "stop" or (reason == "length" and count == limit)
    require(reason == "tool_calls" if tool else complete, f"Unexpected finish_reason: {reason}")
    message = choice["message"] if "messages" in body else {"content": choice["text"]}
    require("messages" not in body or message["role"] == "assistant", "Expected assistant role")
    text = message["content"]
    if not tool or text not in (None, ""):
        check_text(text)
    if message.get("reasoning_content"):
        check_text(message["reasoning_content"])
    calls = message.get("tool_calls", [])
    require(len(calls) == int(tool), "Unexpected tool call count")
    # Call IDs are generated by the server and can differ on every request.
    signature = {
        "prompt_tokens": prompt, "completion_tokens": count, "finish_reason": reason,
        "output_sha256": digest([text, message.get("reasoning_content"), [c["function"] for c in calls]]),
    }
    if not body["stream"]:
        signature["token_ids_sha256"] = digest(ids)
    return message, signature, cached


def generate(args, body, run, tool=False):
    start = time.monotonic()
    response = post(args, body)
    elapsed = time.monotonic() - start
    message, signature, cached = check_response(body, response, tool)
    run.append({"signature": signature, "cached_tokens": cached, "elapsed_s": round(elapsed, 6)})
    return message


def exercise(args, case, body, run, send=generate):
    message = send(args, body, run, "tool_result" in case)
    text = message["content"]
    if "tool_result" in case:
        call, = message["tool_calls"]
        require(call["type"] == "function" and isinstance(call["id"], str) and call["id"], "Invalid tool call")
        function = call["function"]
        require(function["name"] == "lookup" and json.loads(function["arguments"]) == {"city": "Tokyo"},
                "Wrong tool or arguments")
        reply = {"role": "tool", "tool_call_id": call["id"], "content": case["tool_result"]}
        followup = dict(body, messages=[*body["messages"], message, reply], tool_choice="none")
        answer = send(args, followup, run)
        require(answer["content"].strip() == case["tool_result"], "Wrong tool result")
    elif "needle" in case:
        require(run[0]["signature"]["prompt_tokens"] >= args.long_min_tokens, "Long prompt too short")
        key = re.escape(case["needle"])
        require(re.search(rf"(?<![A-Za-z0-9-]){key}(?![A-Za-z0-9-])", text), "Passkey not recalled")
    elif "json" in case:
        require(json.loads(text) == case["json"], "Wrong structured response")
    elif "expected_text" in case:
        require(text.strip() == case["expected_text"].strip(), "Wrong answer")
    if "expected_text" in case or "json" in case or "tool_result" in case:
        require(run[-1]["signature"]["finish_reason"] == "stop", "Truncated answer")


def verify(args, name, case, result, baseline):
    body = {**case["request"], "model": args.model, "temperature": 0,
            "seed": 42, "stream": False, "return_token_ids": True}
    if body.get("max_tokens") is None:
        body["max_tokens"] = 128
    require(("prompt" in body) != ("messages" in body), "Expected either prompt or messages")
    result["request_sha256"] = digest([body, case.get("tool_result")])
    for run in result["runs"]:
        exercise(args, case, body, run)
    first, second = result["runs"]
    for left, right in zip(first, second, strict=True):
        for key, value in left["signature"].items():
            require(value == right["signature"][key], f"Greedy mismatch: {key}")
    if case.get("cache") and not args.skip_cache:
        result["cache"] = "failed"
        require(first[0]["cached_tokens"] == 0, "First request was not cold")
        require(second[0]["cached_tokens"] * 2 >= first[0]["signature"]["prompt_tokens"],
                "Insufficient prefix cache hit")
        result["cache"] = "passed"
    if baseline is not None:
        result["baseline"] = "failed"
        ref = baseline["results"].get(name, {})
        require(ref.get("status") == "passed" and ref["request_sha256"] == result["request_sha256"],
                "Missing or incompatible baseline case")
        require([r["signature"] for r in first] == [r["signature"] for r in ref["runs"][0]],
                "Baseline mismatch")
        result["baseline"] = "passed"
    result["status"] = "passed"


ERRORS = (ValueError, KeyError, IndexError, TypeError, AttributeError, OSError, HTTPException)


def run_suite(args, results):
    cases = custom_cases(args.suite) if args.suite else builtin_cases(args.long_min_tokens)
    selected = set(args.cases.split(",")) if args.cases is not None else set(cases)
    require(selected <= cases.keys(), f"Unknown cases: {sorted(selected - cases.keys())}")
    baseline = None
    if args.baseline:
        baseline = json.loads(args.baseline.read_text(encoding="utf-8"))
        require(baseline["status"] == "passed", "Baseline did not pass")
    for name, case in cases.items():
        if name not in selected:
            results[name] = {"status": "skipped"}
            continue
        result = {"status": "failed", "runs": [[], []], "baseline": "skipped", "cache": "skipped"}
        results[name] = result
        try:
            verify(args, name, case, result, baseline)
        except ERRORS as error:
            result["error"] = str(error)
    return all(row["status"] != "failed" for row in results.values())


def write_report(report, output):
    data = json.dumps(report, indent=2)
    if output:
        output.write_text(data + "\n", encoding="utf-8")
    else:
        print(data)
    return int(report["status"] != "passed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--model", default="qwen4-35b-a3b")
    parser.add_argument("--timeout", type=float, default=180)
    parser.add_argument("--long-min-tokens", type=int, default=4096)
    parser.add_argument("--skip-cache", action="store_true", help="Do not require a cold start and a warm hit")
    parser.add_argument("--cases", help="Comma-separated case IDs")
    parser.add_argument("--suite", type=Path, help="Use custom JSONL cases instead of built-ins")
    parser.add_argument("--baseline", type=Path, help="Compare with a passing report")
    parser.add_argument("--output", type=Path, help="Write JSON here instead of stdout")
    args = parser.parse_args()
    if args.output and args.output.resolve() in {p.resolve() for p in (args.suite, args.baseline) if p}:
        parser.error("--output must differ from the suite and baseline files")
    report = {"model": args.model, "status": "failed", "results": {}}
    try:
        require(args.long_min_tokens > 0, "Invalid long context length")
        if run_suite(args, report["results"]):
            report["status"] = "passed"
    except ERRORS as error:
        report["error"] = str(error)
    return write_report(report, args.output)


if __name__ == "__main__":
    raise SystemExit(main())
