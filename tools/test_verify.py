"""Exercise the CLI against a loopback server with injected inference faults."""

import json
import re
import subprocess
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


class BenchmarkFixtures(unittest.TestCase):
    def test_standalone_bench_uses_verification_inputs(self):
        root = Path(__file__).resolve().parents[1]
        embedded = (root / "pkg/bench/src/prompts.blood").read_text(encoding="utf-8")
        for name in ("long.txt", "solo_35b.json"):
            with self.subTest(name=name):
                fixture = (root / "benchmarks/prompts" / name).read_text(encoding="utf-8")
                self.assertIn(f'r#"{fixture}"#', embedded)


class Model(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.requests.append(body)
        n = len(self.server.requests)
        fault = self.server.fault
        chat = "messages" in body
        endpoint = "/v1/chat/completions" if chat else "/v1/completions"
        if (self.path != endpoint or body["temperature"] != 0 or body["return_token_ids"] is not True
                or body["stream"] is not False or fault == "http"):
            self.send_error(400)
            return

        prompt = 64
        text = "Rome"
        choice = {"finish_reason": "stop", "token_ids": [7, 8]}
        if chat:
            content = body["messages"][-1]["content"]
            if body.get("tool_choice") == "required":
                city = "Paris" if fault == "arguments" else "Tokyo"
                call = {"type": "function", "id": f"call_{n}", "function": {
                    "name": "lookup", "arguments": json.dumps({"city": city}),
                }}
                choice["finish_reason"] = "tool_calls"
                choice["message"] = {"role": "assistant", "content": None, "tool_calls": [call]}
            elif body.get("tool_choice") == "none":
                history = body["messages"]
                if history[-1]["tool_call_id"] != history[-2]["tool_calls"][0]["id"]:
                    self.send_error(400)
                    return
                text = "unknown" if fault == "followup" else content
            elif "response_format" in body:
                text = '{"city":"Paris"}' if fault == "schema" else '{"city":"Tokyo"}'
            elif match := re.search(r"PK-\w{4}-\w{4}", content):
                prompt = 128 if fault == "short" else 5000
                text = "PK-0000-0000" if fault == "recall" else match[0]
            choice.setdefault("message", {"role": "assistant", "content": text})
        else:
            choice["text"] = {"repeat": "again and again " * 12, "corrupt": "ab\ufffd", "blank": " "}.get(fault, text)
        if fault == "drift" and n == 2:
            choice["token_ids"][1] += 1
        if fault == "missing":
            del choice["token_ids"]
        if fault == "boolean":
            choice["token_ids"][0] = True
        if fault in ("truncated", "count"):
            choice["finish_reason"] = "length"
        if fault == "truncated":
            choice["token_ids"].append(9)
        cached = prompt - 16 if n > 1 or fault == "warm" else 0
        usage = {"prompt_tokens": prompt, "completion_tokens": 3, "total_tokens": prompt + 3,
                 "prompt_tokens_details": {"cached_tokens": 0 if fault == "miss" else cached}}
        self.send_response(200)
        self.end_headers()
        self.wfile.write(json.dumps({"model": body["model"], "choices": [choice], "usage": usage}).encode())


class Server(ThreadingHTTPServer):
    request_queue_size = 64


class Loopback(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = Server(("127.0.0.1", 0), cls.handler)
        thread = threading.Thread(target=cls.server.serve_forever, args=(0.02,))
        thread.start()
        cls.addClassCleanup(cls.server.server_close)
        cls.addClassCleanup(thread.join)
        cls.addClassCleanup(cls.server.shutdown)

    def invoke(self, *args, fault=None, code=0):
        self.server.requests = []
        self.server.fault = fault
        cmd = [sys.executable, "-E", "-s", "-S", str(Path(__file__).with_name(self.script)),
               "--base-url", f"http://127.0.0.1:{self.server.server_port}", *args]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
        self.assertEqual(proc.returncode, code, proc.stderr + proc.stdout)
        report = json.loads(proc.stdout)
        self.assertEqual(report["status"], "failed" if code else "passed")
        return report


class Verification(Loopback):
    script = "verify.py"
    handler = Model

    def test_builtin_and_optional_checks(self):
        results = self.invoke()["results"]
        self.assertEqual(len(self.server.requests), 12)
        self.assertEqual(results["long"]["cache"], "passed")
        self.assertEqual(results["tools"]["baseline"], "skipped")
        results = self.invoke("--cases", "long", "--skip-cache", fault="miss")["results"]
        self.assertEqual(results["long"]["cache"], "skipped")
        self.assertEqual(results["tools"]["status"], "skipped")

    def test_faults(self):
        for case, faults in {
            "completion": {"drift": "token_ids_sha256", "missing": "token_ids", "boolean": "token_ids",
                           "truncated": "Unexpected finish_reason: length", "count": "token count",
                           "corrupt": "Invalid character", "repeat": "Repetitive",
                           "blank": "Empty", "http": "HTTP 400"},
            "long": {"warm": "not cold", "miss": "cache hit", "short": "too short",
                     "recall": "Passkey", "drift": "token_ids_sha256"},
            "tools": {"arguments": "arguments", "followup": "tool result"},
            "structured": {"schema": "structured response"},
        }.items():
            for fault, expected in faults.items():
                with self.subTest(case=case, fault=fault):
                    report = self.invoke("--cases", case, fault=fault, code=1)
                    self.assertIn(expected, report["results"][case]["error"])

    def test_custom_suite_and_baseline(self):
        with tempfile.TemporaryDirectory() as directory:
            suite = Path(directory) / "cases.jsonl"
            baseline = Path(directory) / "reference.json"
            request = {"prompt": "Italy:", "max_tokens": None, "max_completion_tokens": None}
            case = {"id": "qa", "request": request, "expected_text": "Rome"}
            suite.write_text(json.dumps(case))
            reference = self.invoke("--suite", suite)
            baseline.write_text(json.dumps(reference))
            args = ("--suite", suite, "--baseline", baseline)
            self.assertEqual(self.invoke(*args)["results"]["qa"]["baseline"], "passed")
            reference["results"]["qa"]["runs"][0][0]["signature"]["token_ids_sha256"] = "wrong"
            baseline.write_text(json.dumps(reference))
            self.assertIn("Baseline mismatch", self.invoke(*args, code=1)["results"]["qa"]["error"])
            baseline.write_text(json.dumps({"status": "passed", "results": {}}))
            self.assertIn("Missing", self.invoke(*args, code=1)["results"]["qa"]["error"])
            baseline.write_text(json.dumps(reference))
            case["request"]["prompt"] = "Capital of Italy:"
            suite.write_text(json.dumps(case))
            self.assertIn("incompatible", self.invoke(*args, code=1)["results"]["qa"]["error"])
            case["expected_text"] = "Paris"
            suite.write_text(json.dumps(case))
            self.assertIn("Wrong answer", self.invoke("--suite", suite, code=1)["results"]["qa"]["error"])
            suite.write_text("")
            self.assertIn("Empty suite", self.invoke("--suite", suite, code=1)["error"])


if __name__ == "__main__":
    unittest.main()
