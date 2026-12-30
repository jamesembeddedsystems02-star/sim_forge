"""MCP server, so Claude, ChatGPT and other MCP clients can use SimForge.

Claude starts it over stdio; ChatGPT needs the HTTP version behind an HTTPS address.
It offers the solvers and formulas only. It cannot run code or touch files.
"""
from __future__ import annotations

import base64
import io
import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from . import __version__
from .agent import tool_schemas
from .core import SOLVERS, run
from .formulas import FORMULAS, find, formula
from .report import describe, draw, table
from .study import analyze_failures, sensitivity


def tools() -> list[dict]:
    listed = [{"name": f["name"], "description": f["description"], "inputSchema": f["parameters"]}
              for f in (t["function"] for t in tool_schemas())]
    listed += [
        {"name": "find_formulas",
         "description": "List scientific formulas with their inputs and SI units.",
         "inputSchema": {"type": "object", "properties": {"search": {
             "type": "string", "description": "part of a name, or an area: "
             + ", ".join(dict.fromkeys(f.area for f in FORMULAS.values()))}}}},
        {"name": "calculate_formula",
         "description": "Evaluate a formula from find_formulas. All values in SI units.",
         "inputSchema": {"type": "object", "required": ["name", "values"], "properties": {
             "name": {"type": "string"},
             "values": {"type": "object", "additionalProperties": {"type": "number"}}}}},
    ]
    listed += [
        {"name": "rank_causes",
         "description": "Issue analysis: which inputs of a solver affect an output most. The "
         "output is a name from that solver's summary.",
         "inputSchema": {"type": "object", "required": ["solver", "output"], "properties": {
             "solver": {"type": "string", "enum": list(SOLVERS)}, "output": {"type": "string"},
             "inputs": {"type": "object", "additionalProperties": {"type": "number"}}}}},
        {"name": "analyze_failures",
         "description": "Chance of failure at a new condition, from past records (logistic "
         "regression with a 95% range).",
         "inputSchema": {"type": "object", "required": ["condition", "failed", "at"],
                         "properties": {
             "condition": {"type": "array", "items": {"type": "number"}, "maxItems": 100000},
             "failed": {"type": "array", "items": {"type": "integer", "enum": [0, 1]}},
             "at": {"type": "number"}}}},
    ]
    safe = {"readOnlyHint": True, "openWorldHint": False}
    return [{**tool, "annotations": safe} for tool in listed]


def text(value: str) -> dict:
    return {"type": "text", "text": value}


def plot(name, result) -> dict:
    from matplotlib.figure import Figure
    figure = Figure(figsize=(8, 4.5), layout="constrained")
    draw(figure.subplots(), name, result)
    buffer = io.BytesIO()
    figure.savefig(buffer, format="png", dpi=110)
    return {"type": "image", "mimeType": "image/png",
            "data": base64.b64encode(buffer.getvalue()).decode()}


def call(name: str, arguments: dict) -> list[dict]:
    if name == "find_formulas":
        return [text("\n".join(map(str, find(arguments.get("search", "")))) or "No match.")]
    if name == "calculate_formula":
        value = formula(arguments["name"], **arguments["values"])
        found = FORMULAS[arguments["name"]]
        return [text(f"{found}\n{found.symbol} = {value:.10g} {found.unit}")]
    if name == "rank_causes":
        if arguments["solver"] not in SOLVERS:
            raise ValueError("unknown solver")
        rows = sensitivity(arguments["solver"], arguments["output"], arguments.get("inputs"),
                           cores=1)
        return [text("effect = % change of the output for a 1% change of the input\n"
                     + table(rows))]
    if name == "analyze_failures":
        return [text(json.dumps(analyze_failures(**arguments)))]
    params, result = run(name, arguments)
    return [text(f"{SOLVERS[name].description}\n{describe(name, params, result)}"),
            plot(name, result)]


def handle(message: dict) -> dict | None:
    if "id" not in message:  # notification
        return None
    method, params = message.get("method"), message.get("params") or {}
    if method == "initialize":
        result = {"protocolVersion": params.get("protocolVersion", "2025-06-18"),
                  "capabilities": {"tools": {}},
                  "serverInfo": {"name": "simforge", "version": __version__}}
    elif method == "ping":
        result = {}
    elif method == "tools/list":
        result = {"tools": tools()}
    elif method == "tools/call":
        try:
            result = {"content": call(params["name"], params.get("arguments") or {})}
        except Exception as exc:  # reported to the model, which can correct the call
            result = {"content": [text(f"Error: {exc}")], "isError": True}
    else:
        return {"jsonrpc": "2.0", "id": message["id"],
                "error": {"code": -32601, "message": f"unknown method {method}"}}
    return {"jsonrpc": "2.0", "id": message["id"], "result": result}


def serve() -> None:
    for line in sys.stdin:
        if line.strip():
            reply = handle(json.loads(line))
            if reply:
                print(json.dumps(reply), flush=True)


class HttpHandler(BaseHTTPRequestHandler):
    """Stateless streamable HTTP: each POST gets one JSON reply."""

    slots = threading.BoundedSemaphore(4)  # simulations at once

    def log_message(self, *args):
        pass

    def reply(self, status, body=None):
        data = b"" if body is None else json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        self.reply(405 if self.path == "/mcp" else 404)

    do_DELETE = do_GET

    def do_POST(self):
        size = int(self.headers.get("Content-Length") or 0)
        if self.path != "/mcp":
            return self.reply(404)
        if self.headers.get("Origin"):  # a web page, not an MCP client
            return self.reply(403)
        if not 0 < size <= 1_000_000:
            return self.reply(413)
        try:
            message = json.loads(self.rfile.read(size))
            if not isinstance(message, dict):
                raise ValueError
        except ValueError:
            return self.reply(400, {"jsonrpc": "2.0", "id": None,
                                    "error": {"code": -32700, "message": "invalid JSON"}})
        with self.slots:
            answer = handle(message)
        self.reply(200 if answer else 202, answer)


def serve_http(host: str, port: int) -> None:
    server = ThreadingHTTPServer((host, port), HttpHandler)
    print(f"MCP server at http://{host}:{server.server_port}/mcp", file=sys.stderr, flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
