"""Remembers the runs made on this computer, so earlier results can be found again."""
from __future__ import annotations

import json
import os
import time
from pathlib import Path


def path() -> Path:
    return Path(os.environ.get("SIMFORGE_HOME", Path.home() / ".simforge")) / "history.jsonl"


def remember(name: str, params: dict, result) -> None:
    entry = {"when": time.strftime("%Y-%m-%d %H:%M"), "solver": name, "inputs": params,
             "summary": result.summary, "passed": result.passed, "error": result.error}
    try:
        path().parent.mkdir(parents=True, exist_ok=True)
        with open(path(), "a", encoding="utf-8") as file:
            file.write(json.dumps(entry) + "\n")
    except OSError:
        pass  # a read-only disk must not stop a simulation


def recall(search: str = "", last: int = 20) -> list[dict]:
    """The latest runs whose solver, inputs or results contain the text."""
    if not path().exists():
        return []
    found = []
    for line in path().read_text("utf-8").splitlines():
        if search.lower() in line.lower():
            try:
                found.append(json.loads(line))
            except ValueError:
                continue  # half-written line
    return found[-last:]


def show(search: str = "", last: int = 20) -> str:
    lines = []
    for e in recall(search, last):
        inputs = ", ".join(f"{k}={v:g}" for k, v in e["inputs"].items())
        results = ", ".join(f"{k}={v:.6g}" for k, v in e["summary"].items())
        lines.append(f"{e['when']}  {e['solver']}({inputs})\n    "
                     f"{'PASSED' if e['passed'] else 'FAILED'}  {results}")
    return "\n".join(lines) or "No matching runs yet."
