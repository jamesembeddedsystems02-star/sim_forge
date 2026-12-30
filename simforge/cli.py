"""Command line: simforge list | run | ask."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from .agent import ask
from .core import SOLVERS, Result, run


def save(name: str, params: dict, result: Result, out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out.mkdir(parents=True, exist_ok=True)
    np.savetxt(out / f"{name}.csv", np.column_stack([result.x, result.y, result.reference]),
               delimiter=",", comments="",
               header=f"{result.x_label},{result.y_label},Exact")
    report = {"solver": name, "parameters": params, "summary": result.summary,
              "validation": {"passed": result.passed, "relative_error": result.error,
                             "tolerance": result.tolerance}}
    (out / f"{name}.json").write_text(json.dumps(report, indent=2) + "\n")

    fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
    ax.plot(result.x, result.y, label="Simulation", linewidth=2)
    ax.plot(result.x, result.reference, "--", label="Exact", color="black", linewidth=1)
    ax.set(xlabel=result.x_label, ylabel=result.y_label,
           title=f"{name}: validation {'PASSED' if result.passed else 'FAILED'}")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.savefig(out / f"{name}.png", dpi=150)
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="simforge")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("list", help="show solvers and their parameters")
    p_run = sub.add_parser("run", help="run a solver directly")
    p_run.add_argument("solver")
    p_run.add_argument("params", nargs="*", metavar="name=value")
    p_ask = sub.add_parser("ask", help="describe the simulation in plain language")
    p_ask.add_argument("request")
    for p in (p_run, p_ask):
        p.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args(argv)

    if args.command == "list":
        for s in SOLVERS.values():
            print(f"{s.name}\n  {s.description}")
            for key, p in s.params.items():
                print(f"    {key} = {p.default:g} {p.unit}  [{p.low:g} to {p.high:g}]")
        return 0

    try:
        if args.command == "ask":
            name, params, result = ask(args.request)
        else:
            if bad := [p for p in args.params if "=" not in p]:
                raise ValueError(f"expected name=value, got {bad[0]!r}")
            name = args.solver
            params, result = run(name, dict(p.split("=", 1) for p in args.params))
    except (ValueError, RuntimeError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    save(name, params, result, args.out)
    print(f"solver: {name}")
    for key, value in params.items():
        print(f"  {key} = {value:g} {SOLVERS[name].params[key].unit}")
    for key, value in result.summary.items():
        print(f"{key}: {value:.6g}")
    print(f"validation: {'PASSED' if result.passed else 'FAILED'} "
          f"(relative error {result.error:.2e}, limit {result.tolerance:.0e})")
    print(f"saved in {args.out}/")
    return 0 if result.passed else 2
