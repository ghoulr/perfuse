"""Run the mixed HTTP suite on loopback and inject faults in individual paths."""

import json
import threading

from test_verify import Loopback, Model


class MixedModel(Model):
    lock = threading.Lock()

    def send(self, data, status=200, stream=False):
        self.send_response(status)
        self.send_header("Content-Type", "text/event-stream" if stream else "application/json")
        self.end_headers()
        self.wfile.write((data if stream else json.dumps(data)).encode())

    def do_GET(self):
        if self.path == "/v1/models":
            return self.send({"data": [{"id": name} for name in ("base", "a", "b")]})
        if self.path != "/health":
            return self.send_error(404)
        health = {"status": "ok"}
        if self.server.fault != "off":
            n = self.server.rounds
            width = 64 if self.server.fault == "chain" else 2
            stats = {"rounds": n, "drafted_tokens": n * width, "accepted_tokens": n, "max_drafts_seen": width}
            if self.server.fault == "overdraft":
                stats["drafted_tokens"] += len(self.server.requests)
            if self.server.fault == "no_rounds":
                stats["rounds"] -= len(self.server.requests)
                del stats["max_drafts_seen"]
            health["mtp_stats"] = stats
        self.send(health)

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        model, fault = body["model"], self.server.fault
        chat = "messages" in body
        if self.path != ("/v1/chat/completions" if chat else "/v1/completions"):
            return self.send_error(404)
        if model not in ("base", "a", "b"):
            return self.send({"error": {"message": "unknown", "type": "invalid_request_error",
                                        "code": "not_found"}}, 404)
        if (body.get("stream") and body["return_token_ids"] or body.get("frequency_penalty", 0) > 2
                or body.get("response_format") == {"type": "json_schema"}
                or body.get("tool_choice") and not body.get("tools")):
            code = "wrong" if fault == "error" else "invalid_request"
            return self.send({"error": {"message": "bad", "type": "invalid_request_error", "code": code}}, 400)
        stream = body["stream"]
        if (body["seed"] != 42 or stream == body["return_token_ids"]
                or stream and not body["stream_options"]["include_usage"]):
            return self.send_error(400)
        key = (None if fault == "leak" else model, str(body.get("messages", body.get("prompt"))))
        with self.lock:
            self.server.requests.append(body)
            serial = len(self.server.requests)
            hits = self.server.hits.get(key, 0)
            self.server.hits[key] = hits + 1
            if not (fault == "stall" and model == "b" and body["frequency_penalty"]):
                self.server.rounds += 1
        cached = 304 if hits and fault not in ("miss", "off") else 0
        usage = {"prompt_tokens": 320, "completion_tokens": 3, "total_tokens": 0 if fault == "usage" else 323,
                 "prompt_tokens_details": {"cached_tokens": cached}}
        reason = "stop"
        text = "Rome"
        if body.get("tool_choice") == "required":
            reason = "tool_calls"
            call = {"type": "function", "id": f"call_{serial}", "function": {
                "name": "lookup", "arguments": '{"city":"Tokyo"}'}}
            message = {"role": "assistant", "content": None, "tool_calls": [call]}
            deltas = [{"role": "assistant", "tool_calls": [
                {**call, "index": 0, "function": {"name": "lookup", "arguments": '{"city":'}}]},
                {"tool_calls": [{"index": 0, "function": {"arguments": '"Tokyo"}'}}]}]
        else:
            if body.get("tool_choice") == "none":
                assistant, reply = body["messages"][-2:]
                text = reply["content"] if reply["tool_call_id"] == assistant["tool_calls"][0]["id"] else "bad"
            elif body.get("response_format") == {"type": "json_object"}:
                text = '{"color":"red"}'
            elif chat:
                text = '{"city":"Tokyo"}'
            message = {"role": "assistant", "content": text}
            deltas = [{"role": "assistant", "content": text[:1]}, {"content": text[1:]}] if chat else [text]
        if not stream:
            drift = fault == "drift" and model == "a" and hits >= 2
            choice = {"token_ids": [1, 9 if drift else 2], "finish_reason": reason,
                      **({"message": message} if chat else {"text": text})}
            return self.send({"model": model, "choices": [choice], "usage": usage})
        events = [{"model": model, "choices": [{"delta" if chat else "text": part, "finish_reason": None}],
                   "usage": None} for part in deltas]
        events.append({"model": model, "choices": [{"delta" if chat else "text": {} if chat else "",
                                                    "finish_reason": reason}], "usage": None})
        events.append({"model": "base" if fault == "echo" else model, "choices": [], "usage": usage})
        if fault == "fragment" and reason == "tool_calls":
            del events[1]
        done = "" if fault == "partial" else "data: [DONE]\n\n"
        self.send("".join(f"data: {json.dumps(dict(event, id=serial))}\n\n" for event in events) + done, stream=True)


class Parity(Loopback):
    handler = MixedModel
    script = "parity.py"

    def run_model(self, fault=None, code=0, cache="on", speculation="on", aliases=("a", "b")):
        self.server.hits = {}
        self.server.rounds = 10
        return self.invoke("--model", "base", "--cache", cache, "--speculation", speculation,
                           *(["--lora", *aliases] if aliases else []), fault=fault, code=code)

    def test_matrix(self):
        self.run_model()
        requests = self.server.requests
        for model in ("base", "a", "b"):
            paths = {(r["stream"], bool(r["frequency_penalty"]), "data:image/png" in str(r["messages"]))
                     for r in requests if r["model"] == model and r.get("response_format", {}).get("type") == "json_schema"}
            self.assertEqual(paths, {(s, p, p) for s in (True, False) for p in (True, False)})
        self.assertTrue(any(r["temperature"] > 0 for r in requests))
        self.run_model("chain", aliases=())
        self.run_model("off", cache="off", speculation="off", aliases=())

    def test_faults(self):
        for fault, expected in (("leak", "Unexpected prefix"), ("miss", "Insufficient prefix"),
                                ("drift", "token_ids[1]"), ("stall", "No speculative"),
                                ("echo", "Wrong SSE model"), ("partial", "SSE [DONE]"),
                                ("usage", "token count"), ("fragment", "Expecting value"),
                                ("overdraft", "Inconsistent speculation counters"),
                                ("no_rounds", "Inconsistent speculation counters"), ("error", "Invalid error response")):
            with self.subTest(fault=fault):
                report = self.run_model(fault, code=1)
                rows = [r for r in report["results"] if expected in json.dumps(r)]
                self.assertTrue(rows, report)
                if fault == "drift":
                    self.assertEqual({(r["model"], r["phase"], r["turn"]) for r in rows}, {("a", "mixed", 1)})
        self.assertIn("Unexpected speculative", json.dumps(self.run_model(speculation="off", code=1)))
        self.assertIn("Unexpected prefix", json.dumps(self.run_model(cache="off", code=1)))

    def test_speculation_failure_preserves_other_checks(self):
        rows = self.run_model("off", code=1)["results"]
        self.assertEqual(sum(r["phase"] == "batch" and r.get("error") == "No speculative rounds" for r in rows), 2)
        self.assertEqual([len(r["turns"]) for r in rows if r.get("case") == "tools"], [2, 2, 2, 2])
        self.assertTrue(any("Insufficient prefix" in r.get("error", "") for r in rows))
        drift = self.run_model("drift", speculation="off", code=1)
        self.assertIn("token_ids[1]", json.dumps(drift))
