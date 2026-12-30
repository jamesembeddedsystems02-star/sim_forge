"""Command line: simforge app | list | run | ask | formula | verify | device | mcp."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from .agent import ask
from .core import SOLVERS, Result, run
from .formulas import FORMULAS, find, formula
from .report import describe, draw


def save(name: str, params: dict, result: Result, out: Path) -> None:
    from matplotlib.figure import Figure

    out.mkdir(parents=True, exist_ok=True)
    np.savetxt(out / f"{name}.csv", np.column_stack([result.x, result.y, result.reference]),
               delimiter=",", comments="",
               header=f"{result.x_label},{result.y_label},Reference")
    report = {"solver": name, "parameters": params, "summary": result.summary,
              "validation": {"against": result.check, "passed": result.passed, "relative_error": result.error,
                             "tolerance": result.tolerance}}
    (out / f"{name}.json").write_text(json.dumps(report, indent=2) + "\n")

    figure = Figure(figsize=(8, 4.5), layout="constrained")
    draw(figure.subplots(), name, result)
    figure.savefig(out / f"{name}.png", dpi=150)


def pairs(items: list[str]) -> dict[str, str]:
    if bad := [p for p in items if "=" not in p]:
        raise ValueError(f"expected name=value, got {bad[0]!r}")
    return dict(p.split("=", 1) for p in items)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="simforge")
    sub = parser.add_subparsers(dest="command", required=True)
    p_app = sub.add_parser("app", help="open the desktop in your browser")
    p_app.add_argument("--folder", type=Path, default=Path("."), help="where scripts are kept")
    p_app.add_argument("--port", type=int, default=0, help="default: any free port")
    p_app.add_argument("--no-browser", action="store_true")
    sub.add_parser("list", help="show solvers and their parameters")
    p_run = sub.add_parser("run", help="run a solver directly")
    p_run.add_argument("solver")
    p_run.add_argument("params", nargs="*", metavar="name=value")
    p_ask = sub.add_parser("ask", help="describe the simulation in plain language")
    p_ask.add_argument("request")
    for p in (p_run, p_ask):
        p.add_argument("--out", type=Path, default=Path("results"))
    p_formula = sub.add_parser("formula", help="search formulas, or calculate one")
    p_formula.add_argument("name", nargs="?", default="")
    p_formula.add_argument("values", nargs="*", metavar="input=value")
    sub.add_parser("device", help="check for a GPU and compare it with the CPU")
    sub.add_parser("verify", help="run every solver and show how accurate it is")
    p_mcp = sub.add_parser("mcp", help="serve the tools to Claude or ChatGPT over MCP")
    p_mcp.add_argument("--http", action="store_true", help="use HTTP instead of stdio")
    p_mcp.add_argument("--host", default="127.0.0.1")
    p_mcp.add_argument("--port", type=int, default=8000)
    args = parser.parse_args(argv)

    if args.command == "app":
        from .app import serve
        try:
            serve(args.folder, args.port, not args.no_browser)
        except (ValueError, OSError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1
        return 0

    if args.command == "mcp":
        from . import mcp
        if args.http:
            mcp.serve_http(args.host, args.port)
        else:
            mcp.serve()
        return 0

    if args.command == "device":
        from .quantum import compare_devices
        print(compare_devices())
        return 0

    if args.command == "verify":
        failed = 0
        for s in SOLVERS.values():
            result = run(s.name)[1]
            failed += not result.passed
            print(f"{'PASS' if result.passed else 'FAIL'}  {s.name:<22} error {result.error:.1e}"
                  f"  limit {result.tolerance:.0e}  against {result.check}")
        print(f"{len(SOLVERS) - failed} of {len(SOLVERS)} solvers passed")
        return 2 if failed else 0

    if args.command == "formula":
        found = FORMULAS.get(args.name)
        try:
            if found and (args.values or not found.inputs):
                value = formula(args.name, **pairs(args.values))
                print(f"{found}\n{found.symbol} = {value:.10g} {found.unit}")
            else:
                print("\n".join(map(str, find(args.name))) or "No match.")
        except ValueError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1
        return 0

    if args.command == "list":
        for s in SOLVERS.values():
            print(f"{s.name} ({s.area})\n  {s.description}")
            for key, p in s.params.items():
                print(f"    {key} = {p.default:g} {p.unit}  [{p.low:g} to {p.high:g}]")
        return 0

    try:
        if args.command == "ask":
            name, params, result = ask(args.request)
        else:
            name = args.solver
            params, result = run(name, pairs(args.params))
    except (ValueError, RuntimeError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    save(name, params, result, args.out)
    print(describe(name, params, result))
    print(f"saved in {args.out}/")
    return 0 if result.passed else 2


if __name__ == "__main__":
    sys.exit(main())
