"""A tiny fake LLM server that speaks both protocols, for tests and for trying the UI without a model.

    python tests/fake_llm.py --port 9999      then point the Ask tab at http://localhost:9999/v1

It answers every question with a canned reply that cites source [1], streamed word by word
as Server-Sent Events, exactly like a real server would:

  GET  /v1/models              → {"data": [{"id": "fake-small"}, {"id": "fake-large"}]}
  POST /v1/chat/completions    → OpenAI-style chunks: choices[0].delta.content, then data: [DONE]
  POST /v1/messages            → Anthropic-style events: message_start, content_block_delta, message_delta
"""

from __future__ import annotations

import argparse
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

REPLY = "<think>Source 1 matches the question.</think>Yes. The first source describes this defect [1]."


def make_handler(require_key: str | None = None, delay: float = 0.0, log: list | None = None):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):            # keep test output quiet
            pass

        def _auth_ok(self) -> bool:
            if not require_key:
                return True
            return self.headers.get("Authorization") == f"Bearer {require_key}" or \
                self.headers.get("x-api-key") == require_key

        def _json(self, code: int, obj) -> None:
            body = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if not self._auth_ok():
                return self._json(401, {"error": {"message": "invalid api key"}})
            if self.path.rstrip("/").endswith("/models"):
                return self._json(200, {"object": "list", "data": [{"id": "fake-small"}, {"id": "fake-large"}]})
            self._json(404, {"error": "not found"})

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            if log is not None:
                log.append({"path": self.path, "headers": dict(self.headers), "body": body})
            if not self._auth_ok():
                return self._json(401, {"error": {"message": "invalid api key"}})
            if body.get("model") == "missing-model":
                return self._json(404, {"error": {"message": "model 'missing-model' not found"}})
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            words = [w + " " for w in REPLY.split(" ")]
            words[-1] = words[-1].rstrip()

            def send(obj, event: str | None = None):
                line = (f"event: {event}\n" if event else "") + f"data: {json.dumps(obj)}\n\n"
                self.wfile.write(line.encode())
                self.wfile.flush()
                time.sleep(delay)

            if self.path.endswith("/chat/completions"):
                for w in words:
                    send({"model": body["model"], "choices": [{"index": 0, "delta": {"content": w}, "finish_reason": None}]})
                send({"model": body["model"], "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                      "usage": {"prompt_tokens": 321, "completion_tokens": len(words)}})
                self.wfile.write(b"data: [DONE]\n\n")
            elif self.path.endswith("/messages"):
                send({"type": "message_start", "message": {"model": body["model"], "usage": {"input_tokens": 321}}}, "message_start")
                for w in words:
                    send({"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": w}}, "content_block_delta")
                send({"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": len(words)}}, "message_delta")
                send({"type": "message_stop"}, "message_stop")
            else:
                self.wfile.write(b"data: {\"error\": \"unknown path\"}\n\n")

    return Handler


def start(port: int = 0, **kw) -> tuple[ThreadingHTTPServer, str]:
    """Start in a background thread. Returns (server, base_url)."""
    srv = ThreadingHTTPServer(("127.0.0.1", port), make_handler(**kw))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}/v1"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=9999)
    ap.add_argument("--delay", type=float, default=0.08, help="seconds between streamed words")
    a = ap.parse_args()
    srv, url = start(a.port, delay=a.delay)
    print(f"fake LLM listening at {url}  (Ctrl+C to stop)")
    try:
        threading.Event().wait()
    except KeyboardInterrupt:
        srv.shutdown()
