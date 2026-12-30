"""Command line interface; run simforge --help for the commands."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from .agent import ask
from .core import SOLVERS, Result, run
from .formulas import FORMULAS, find, formula
from .history import remember, show
from .outside import buildings, city_page, city_text
from .report import animation, describe, draw, table
from .study import analyze_failures, sensitivity, sweep, uncertainty


def save(name: str, params: dict, result: Result, out: Path) -> None:
    from matplotlib.figure import Figure

    out.mkdir(parents=True, exist_ok=True)
    np.savetxt(out / f"{name}.csv", np.column_stack([result.x, result.y, result.reference]),
               delimiter=",", comments="",
               header=f"{result.x_label},{result.y_label},Reference")
    report = {"solver": name, "parameters": params, "summary": result.summary,
              "validation": {"against": result.check, "passed": result.passed, "relative_error": result.error,
                             "tolerance": float(result.tolerance)}}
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
    for command, text in (("animate", "run a solver and save an HTML animation"),
                          ("sweep", "run all combinations, e.g. angle=10,20,30")):
        p = sub.add_parser(command, help=text)
        p.add_argument("solver")
        p.add_argument("params", nargs="*", metavar="name=value")
        if command == "animate":
            p.add_argument("--out", type=Path, default=Path("results"))
    p_sens = sub.add_parser("sensitivity", help="rank the inputs by their effect on an output")
    p_unc = sub.add_parser("uncertainty", help="range of an output when inputs vary")
    for p in (p_sens, p_unc):
        p.add_argument("solver")
        p.add_argument("output")
        p.add_argument("params", nargs="*", metavar="name=value")
    p_unc.add_argument("--spread", action="append", required=True, metavar="input=percent")
    p_unc.add_argument("--limit", type=float)
    p_unc.add_argument("--runs", type=int, default=500)
    p_fail = sub.add_parser("failures", help="chance of failure from past records")
    p_fail.add_argument("csv", type=Path, help="two columns with a header: condition, failed (0/1)")
    p_fail.add_argument("--at", type=float, required=True, help="the new condition")
    p_city = sub.add_parser("city", help="3D map and heights of the buildings around a place")
    p_city.add_argument("place", help="a name, or latitude,longitude")
    p_city.add_argument("--radius", type=float, default=300, help="metres")
    p_city.add_argument("--out", type=Path, default=Path("results"))
    p_hist = sub.add_parser("history", help="show earlier runs")
    p_hist.add_argument("search", nargs="?", default="")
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

    try:
        if args.command in ("animate", "sweep", "sensitivity", "uncertainty"):
            if args.solver not in SOLVERS:
                raise ValueError(f"unknown solver {args.solver!r}; see simforge list")
            given = pairs(args.params)
        if args.command == "animate":
            params, result = run(args.solver, given)
            args.out.mkdir(parents=True, exist_ok=True)
            path = args.out / f"{args.solver}.html"
            path.write_text(animation(args.solver, result), "utf-8")
            remember(args.solver, params, result)
            print(f"{describe(args.solver, params, result)}\nsaved {path}")
            return 0 if result.passed else 2
        if args.command == "sweep":
            print(table(sweep(args.solver, {k: [float(x) for x in v.split(",")]
                                            for k, v in given.items()})))
            return 0
        if args.command == "sensitivity":
            print(table(sensitivity(args.solver, args.output, given)))
            return 0
        if args.command in ("uncertainty", "failures"):
            if args.command == "uncertainty":
                spread = {k: float(v) / 100 for k, v in pairs(args.spread).items()}
                found = uncertainty(args.solver, args.output, spread, given, args.limit, args.runs)
            else:
                data = np.genfromtxt(args.csv, delimiter=",", skip_header=1)
                if data.ndim != 2 or data.shape[1] < 2:
                    raise ValueError("the file needs two columns: condition, failed")
                found = analyze_failures(data[:, 0], data[:, 1], args.at)
            for key, value in found.items():
                print(f"{key}: {value}")
            return 0
    except (ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    if args.command == "city":
        try:
            city = buildings(args.place, args.radius)
        except (ValueError, RuntimeError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "city.html").write_text(city_page(city), "utf-8")
        print(f"{city_text(city)}\nsaved {args.out / 'city.html'}")
        return 0

    if args.command == "history":
        print(show(args.search))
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
    remember(name, params, result)
    print(describe(name, params, result))
    print(f"saved in {args.out}/")
    return 0 if result.passed else 2


if __name__ == "__main__":
    sys.exit(main())
