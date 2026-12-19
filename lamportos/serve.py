"""The robot behind a socket, for a brain that is not a Python program.

Two ways in. Over HTTP anything that can post JSON can drive it:

    GET  /          what the robot is
    GET  /tools     the tools, with their arguments
    POST /call      {"tool": "reach", "args": {"limb": "hand0", "to": [0.4, 0, 0.3]}}

And as a Model Context Protocol server on stdin and stdout, which is how a
language model's own app takes on tools: point it at `lamportos mcp ...` and
the robot's tools show up next to its others.
"""
import json
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Lock

from . import __version__
from .brain import call, tools
from .robot import Robot

PROTOCOLS = ("2025-06-18", "2025-03-26", "2024-11-05")


def http(robot: Robot, port=8765, host="127.0.0.1") -> ThreadingHTTPServer:
    """A server for one robot. Call serve_forever() on what comes back."""
    busy = Lock()  # one body: one thing at a time

    class Handler(BaseHTTPRequestHandler):
        def _send(self, code, out):
            data = json.dumps(out).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path in ("/", "/describe"):
                with busy:
                    return self._send(200, robot.describe())
            if self.path == "/tools":
                return self._send(200, tools("anthropic"))
            self._send(404, {"error": "there is /, /tools and POST /call"})

        def do_POST(self):
            if self.path != "/call":
                return self._send(404, {"error": "there is /, /tools and POST /call"})
            try:
                ask = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
                name, args = ask["tool"], ask.get("args") or {}
            except (ValueError, KeyError, TypeError):
                return self._send(400, {"error": 'send {"tool": name, "args": {...}}'})
            with busy:
                self._send(200, call(robot, name, args))

        def log_message(self, *_):
            pass

    return ThreadingHTTPServer((host, port), Handler)


def mcp(robot: Robot, read=None, write=None) -> None:
    """Speak the Model Context Protocol over stdin and stdout until the other side hangs up."""
    read, write = read or sys.stdin, write or sys.stdout

    def send(msg):
        write.write(json.dumps(msg) + "\n")
        write.flush()

    for line in read:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except ValueError:
            send({"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "not JSON"}})
            continue
        if "id" not in msg:  # a notification: nothing to answer
            continue
        out = answer(robot, msg.get("method"), msg.get("params") or {})
        send({"jsonrpc": "2.0", "id": msg["id"], **out})


def answer(robot: Robot, method: str, params: dict) -> dict:
    """What to say to one request."""
    if method == "initialize":
        asked = params.get("protocolVersion")
        return {
            "result": {
                "protocolVersion": asked if asked in PROTOCOLS else PROTOCOLS[0],
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "lamportos", "version": __version__},
                "instructions": "A robot that worked out its own body. Call describe first: it lists the limbs and which of them have a hand. Lengths are metres in the camera frame, z up.",
            }
        }
    if method == "ping":
        return {"result": {}}
    if method == "tools/list":
        return {"result": {"tools": tools("mcp")}}
    if method == "tools/call":
        got = call(robot, params.get("name"), params.get("arguments") or {})
        return {"result": {"content": [{"type": "text", "text": json.dumps(got)}], "isError": "error" in got}}
    return {"error": {"code": -32601, "message": f"no method {method!r}"}}
