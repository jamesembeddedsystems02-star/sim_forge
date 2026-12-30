"""Text and plot for a result, shared by the CLI, the desktop and the MCP server."""
import json
from pathlib import Path

from .core import SOLVERS, Result


def describe(name: str, params: dict, result: Result) -> str:
    lines = [name]
    lines += [f"  {k} = {v:g} {SOLVERS[name].params[k].unit}".rstrip() for k, v in params.items()]
    lines += [f"{k}: {v:.6g}" for k, v in result.summary.items()]
    lines.append(f"validation: {'PASSED' if result.passed else 'FAILED'} against {result.check} "
                 f"(relative error {result.error:.2e}, limit {result.tolerance:.0e})")
    return "\n".join(lines)


def draw(ax, name: str, result: Result) -> None:
    few = len(result.x) <= 40  # energy levels, modes and sampled angles
    ax.plot(result.x, result.y, "o" if few else "-", linewidth=2, label="Simulation")
    ax.plot(result.x, result.reference, "k_" if len(result.x) <= 10 else "k--",
            markersize=16, linewidth=1, label=result.check.removeprefix("the ").capitalize())
    if len(result.x) <= 10:
        ax.set_xticks(result.x)
    ax.set(xlabel=result.x_label, ylabel=result.y_label,
           title=name.replace("_", " ") + ("" if result.passed else " (validation FAILED)"))
    ax.grid(alpha=0.3)
    ax.legend()


def animation(name: str, result: Result) -> str:
    """A self-contained HTML page that plays the result; it works offline."""
    data = {"name": name, "x": result.x.tolist(), "y": result.y.tolist(),
            "x_label": result.x_label, "y_label": result.y_label, "check": result.check,
            "passed": result.passed, "summary": result.summary,
            "tracks": {k: v.tolist() for k, v in result.tracks.items()}}
    page = Path(__file__).with_name("animation.html").read_text("utf-8")
    return page.replace("__DATA__", json.dumps(data).replace("<", "\\u003c"))


def table(rows: list[dict]) -> str:
    keys = list(dict.fromkeys(k for r in rows for k in r if k != "problem" or r[k]))
    cells = [keys] + [[f"{v:.6g}" if isinstance(v, float) else str(v)
                       for v in (r.get(k, "") for k in keys)] for r in rows]
    widths = [max(len(c[i]) for c in cells) for i in range(len(keys))]
    return "\n".join("  ".join(v.ljust(w) for v, w in zip(c, widths)).rstrip() for c in cells)
