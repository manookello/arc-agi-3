"""A scripted stand-in for the vLLM OpenAI server.

The GPU, the wheelhouse and the 36GB of weights are not available locally, so the
only way to exercise `model_vllm.py` before spending a Kaggle run is to serve the
same wire format from a script. This replies with real OpenAI-shaped tool calls,
which is enough to test everything that is actually ours: tool-call parsing,
shell execution, tool-result threading, context trimming, and the stop
conditions.

It deliberately does not simulate the model's judgement -- only its protocol.
"""

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Callable, Optional


def tool_call(command: str, call_id: str = "call_1") -> dict:
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": "shell", "arguments": json.dumps({"command": command})},
    }


def python_call(code: str, call_id: str = "call_1") -> dict:
    """A call to the Corvid harness's `python` tool, whose argument is `code`."""
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": "python", "arguments": json.dumps({"code": code})},
    }


def message(content: str = "", calls: Optional[list] = None) -> dict:
    msg = {"role": "assistant", "content": content}
    if calls:
        msg["tool_calls"] = calls
    return msg


class StubServer:
    """Serves a scripted sequence of assistant turns on 127.0.0.1."""

    def __init__(self, script: Callable[[int, list], dict]) -> None:
        self.script = script
        self.calls = 0
        self.requests: list[dict] = []
        self._server: Optional[HTTPServer] = None
        self._thread: Optional[threading.Thread] = None

    @property
    def base_url(self) -> str:
        assert self._server is not None
        return f"http://127.0.0.1:{self._server.server_address[1]}/v1"

    def __enter__(self) -> "StubServer":
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):  # keep the test output readable
                pass

            def do_GET(self):
                # /v1/models, which clients read to find the served model id.
                raw = json.dumps({"data": [{"id": "stub"}]}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_POST(self):
                length = int(self.headers.get("Content-Length", 0))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                outer.requests.append(body)
                msg = dict(outer.script(outer.calls, body.get("messages", [])))
                outer.calls += 1
                # A script can end a reply the way a capped server does, e.g. "length".
                finish = msg.pop("_finish_reason", "stop")
                payload = {
                    "id": "chatcmpl-stub",
                    "choices": [{"index": 0, "message": msg, "finish_reason": finish}],
                    "usage": {"total_tokens": 100},
                }
                raw = json.dumps(payload).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

        self._server = HTTPServer(("127.0.0.1", 0), Handler)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
        if self._thread is not None:
            self._thread.join(timeout=5)
