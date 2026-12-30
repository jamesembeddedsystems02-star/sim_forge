"""Turn a plain-language request into a solver run.

The language model only chooses the solver and its parameters. It never
computes or reports a result. Works with any OpenAI-compatible chat endpoint
that supports tool calling, such as a local Ollama server.
"""
from __future__ import annotations

import json
import os
import urllib.request

from .core import SOLVERS, Result, run

SYSTEM = (
    "You set up scientific simulations. Call the one tool that matches the request, "
    "converting every value to the units in its schema. Omit values the user did not "
    "give. If no tool fits, do not call one: say briefly what is missing. "
    "Never calculate results yourself."
)


def tool_schemas() -> list[dict]:
    return [{
        "type": "function",
        "function": {
            "name": s.name,
            "description": s.description,
            "parameters": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    key: {
                        "type": "integer" if p.integer else "number",
                        "description": f"{p.unit or 'count'}, default {p.default}",
                        "minimum": p.low,
                        "maximum": p.high,
                    } for key, p in s.params.items()
                },
            },
        },
    } for s in SOLVERS.values()]


def chat(messages: list[dict]) -> dict:
    base = os.environ.get("SIMFORGE_BASE_URL", "http://localhost:11434/v1")
    model = os.environ.get("SIMFORGE_MODEL")
    if not model:
        raise RuntimeError("set SIMFORGE_MODEL to a model that supports tool calling")
    headers = {"Content-Type": "application/json"}
    if key := os.environ.get("SIMFORGE_API_KEY"):
        headers["Authorization"] = f"Bearer {key}"
    body = {"model": model, "messages": messages, "tools": tool_schemas(), "temperature": 0}
    request = urllib.request.Request(
        base.rstrip("/") + "/chat/completions", json.dumps(body).encode(), headers)
    with urllib.request.urlopen(request, timeout=300) as response:
        return json.load(response)["choices"][0]["message"]


def ask(request: str, chat=chat, attempts: int = 3) -> tuple[str, dict, Result]:
    """Return (solver name, parameters used, result)."""
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": request}]
    error = ""
    for _ in range(attempts):
        reply = chat(messages)
        calls = reply.get("tool_calls")
        if not calls:
            raise RuntimeError(reply.get("content") or "the model did not choose a solver")
        name = calls[0]["function"]["name"]
        try:
            given = json.loads(calls[0]["function"]["arguments"] or "{}")
            if not isinstance(given, dict):
                raise ValueError("arguments must be a JSON object")
            return (name, *run(name, given))
        except ValueError as exc:  # includes malformed JSON
            error = str(exc)
        # Feed the error back so the model can correct its setup.
        messages.append({"role": "assistant", "content": reply.get("content") or "",
                         "tool_calls": calls[:1]})
        messages.append({"role": "tool", "tool_call_id": calls[0].get("id", ""),
                         "content": f"Error: {error}"})
    raise RuntimeError(f"no valid setup after {attempts} attempts: {error}")
