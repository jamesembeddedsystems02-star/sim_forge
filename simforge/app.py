"""Local web server for the SimForge desktop.

The page can run any Python code, so the server listens only on this computer,
and every API call must carry a random token and a local Host header.
"""
from __future__ import annotations

import hmac
import json
import multiprocessing
import os
import re
import secrets
import signal
import threading
import webbrowser
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from .core import SOLVERS, run
from .engine import worker
from .formulas import FORMULAS
from .machines import arm_torques

PAGES = {"/": Path(__file__).with_name("app.html"), "/lab": Path(__file__).with_name("lab.html")}
# The lab loads body tracking from a CDN, so its token only reaches these calls.
LAB_CALLS = {"/api/simulate", "/api/arms"}
SCRIPT_NAME = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_-]*\.py")
STOP_GRACE = 3.0  # seconds before a run that ignores the interrupt is killed


class Engine:
    """Owns the worker process; one run at a time."""

    def __init__(self, folder: Path):
        self.folder, self.lock = folder, threading.Lock()
        self.running = False
        self.start()

    def start(self):
        context = multiprocessing.get_context("spawn")
        self.conn, child = context.Pipe()
        # Not a daemon, because studies start their own processes. It exits when the
        # connection closes.
        self.process = context.Process(target=worker, args=(child, str(self.folder)))
        self.process.start()
        child.close()
        self.conn.recv()  # ready

    def run(self, code, filename, emit):
        with self.lock:
            self.running = True
            try:
                self.conn.send((code, filename))
                while True:
                    kind, data = self.conn.recv()
                    emit(kind, data)
                    if kind == "done":
                        return
            except (EOFError, OSError):  # worker was killed or crashed
                self.process.join()
                self.start()
                emit("err", "The engine was restarted; the workspace is empty.\n")
                emit("done", {"figures": [], "current": 0, "variables": []})
            finally:
                self.running = False

    def stop(self):
        if not self.running:
            return
        process = self.process
        if os.name == "nt":
            process.terminate()
            return
        os.kill(process.pid, signal.SIGINT)

        def kill_if_stuck():
            if self.running and self.process is process:
                process.kill()
        timer = threading.Timer(STOP_GRACE, kill_if_stuck)
        timer.daemon = True
        timer.start()


class Handler(BaseHTTPRequestHandler):
    server: "Desktop"

    def log_message(self, *args):
        pass

    def reply(self, status, body, kind="application/json"):
        data = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", f"{kind}; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("X-Frame-Options", "DENY")
        self.end_headers()
        self.wfile.write(data)

    def local(self) -> bool:
        port = self.server.server_port
        return self.headers.get("Host") in (f"127.0.0.1:{port}", f"localhost:{port}")

    def do_GET(self):
        if not self.local():
            self.reply(403, {"error": "forbidden"})
        elif page := PAGES.get(self.path.split("?")[0]):
            self.reply(200, page.read_bytes(), "text/html")
        else:
            self.reply(404, {"error": "not found"})

    def do_POST(self):
        token = self.headers.get("X-SimForge-Token", "")
        allowed = [self.server.token]
        if self.path in LAB_CALLS:
            allowed.append(self.server.lab_token)
        if not self.local() or not any(hmac.compare_digest(token.encode(), t.encode())
                                       for t in allowed):
            return self.reply(403, {"error": "Open SimForge from the link in the terminal."})
        action = getattr(self, "api_" + self.path.removeprefix("/api/"), None)
        if action is None:
            return self.reply(404, {"error": "not found"})
        try:
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
            action(body)
        except (KeyError, TypeError, ValueError, OSError) as exc:
            self.reply(400, {"error": str(exc)})

    def script(self, name) -> Path:
        if not SCRIPT_NAME.fullmatch(name):
            raise ValueError("use a file name like my_model.py "
                             "(letters, digits, - and _ only)")
        return self.server.engine.folder / name

    def api_state(self, body):
        folder = self.server.engine.folder
        self.reply(200, {
            "folder": str(folder), "lab": f"/lab#{self.server.lab_token}",
            "files": sorted(p.name for p in folder.glob("*.py")
                            if SCRIPT_NAME.fullmatch(p.name)),
            "solvers": [{"name": s.name, "area": s.area, "description": s.description,
                         "params": {k: asdict(p) for k, p in s.params.items()}}
                        for s in SOLVERS.values()],
            "formula_areas": list(dict.fromkeys(f.area for f in FORMULAS.values()))})

    def api_simulate(self, body):
        params, result = run(body["name"], body["params"])
        self.reply(200, {"params": params, "x": result.x.tolist(), "y": result.y.tolist(),
                         "tracks": {k: v.tolist() for k, v in result.tracks.items()},
                         "summary": result.summary, "passed": result.passed})

    def api_arms(self, body):
        self.reply(200, {side: arm_torques(body["body_mass"], body["height"], body["load"], *arm)
                         for side, arm in body["arms"].items()})

    def api_open(self, body):
        self.reply(200, {"text": self.script(body["name"]).read_text("utf-8")})

    def api_save(self, body):
        path = self.script(body["name"])
        if path.exists() and not body.get("overwrite"):
            return self.reply(409, {"error": f"{path.name} already exists"})
        path.write_text(body["text"], "utf-8")
        self.reply(200, {"saved": path.name})

    def api_stop(self, body):
        self.server.engine.stop()
        self.reply(200, {})

    def api_run(self, body):
        code, filename = body["code"], body.get("name")
        if not isinstance(code, str):
            raise ValueError("code must be text")
        if self.server.engine.running:
            return self.reply(409, {"error": "Something is already running."})
        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        connected = True

        def emit(kind, data):
            nonlocal connected
            if connected:
                try:
                    self.wfile.write(json.dumps([kind, data]).encode() + b"\n")
                    self.wfile.flush()
                except OSError:  # page closed; keep draining the worker
                    connected = False
        self.server.engine.run(code, filename, emit)


class Desktop(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, folder: Path, port: int = 0):
        super().__init__(("127.0.0.1", port), Handler)
        self.token, self.lab_token = secrets.token_urlsafe(24), secrets.token_urlsafe(24)
        self.engine = Engine(folder.resolve())

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.server_port}/#{self.token}"


def serve(folder: Path, port: int, open_browser: bool) -> None:
    if not folder.is_dir():
        raise ValueError(f"{folder} is not a folder")
    desktop = Desktop(folder, port)
    print(f"SimForge is running at {desktop.url}\nPress Ctrl+C to quit.", flush=True)
    if open_browser:
        webbrowser.open(desktop.url)
    try:
        desktop.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        desktop.engine.process.kill()
