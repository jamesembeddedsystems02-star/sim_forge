"""The process that runs user code for the desktop, with a MATLAB-like workspace."""
from __future__ import annotations

import ast
import base64
import io
import linecache
import os
import re
import sys
import traceback
import types

NUMPY_NAMES = """
array zeros ones eye linspace logspace arange meshgrid reshape concatenate vstack hstack
sin cos tan arcsin arccos arctan arctan2 sinh cosh tanh exp log log10 log2 sqrt floor ceil
sign mod real imag conj angle deg2rad rad2deg mean median std var cumsum cumprod diff prod
gradient trapezoid interp polyfit polyval roots dot cross where argmax argmin sort unique
isnan isinf pi inf nan
""".split()
PLOT_NAMES = """
figure subplot title xlabel ylabel legend xlim ylim axis colorbar text axhline axvline
suptitle tight_layout
""".split()
# These clear the current axes first unless hold is on, as in MATLAB.
DRAW_NAMES = """
plot semilogx semilogy loglog scatter bar hist contour contourf imshow pcolormesh stem
fill_between errorbar step quiver
""".split()

# MATLAB command syntax accepted in the command window.
COMMANDS = [
    (re.compile(r"(clc|clear|whos|figure)"), r"\1()"),
    (re.compile(r"clear\s+all"), "clear()"),
    (re.compile(r"close(\s+all)?"), r"close('\1')"),
    (re.compile(r"(hold|grid)\s+(on|off)"), r"\1('\2')"),
]


def translate(line: str) -> str:
    stripped = line.strip().rstrip(";").strip()
    for pattern, replacement in COMMANDS:
        if match := pattern.fullmatch(stripped):
            return match.expand(replacement) + ";"
    if match := re.fullmatch(r"syms((?:\s+[A-Za-z_]\w*)+)", stripped):
        return f"syms({match[1].strip()!r});"
    if match := re.fullmatch(r"clear((?:\s+[A-Za-z_]\w*)+)", stripped):
        return f"clear(*{match[1].split()!r});"
    return line


class Output(io.TextIOBase):
    def __init__(self, send):
        self.send = send

    def writable(self):
        return True

    def write(self, text):
        if text:
            self.send(("out", text))
        return len(text)


class Session:
    def __init__(self, send):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.show = lambda *a, **k: None  # figures go to the Figures panel
        self.plt, self.send, self.hold_on = plt, send, False
        self.builtin = self.build_namespace()
        self.ns = dict(self.builtin)

    def build_namespace(self) -> dict:
        import numpy as np
        import scipy
        import sympy
        from scipy import integrate, linalg, optimize, signal

        from .external import octave, scilab
        from .formulas import formula
        from .quantum import Circuit
        from .finance import analyze_prices
        from .outside import dataset
        from .study import analyze_failures

        plt = self.plt
        ns = {"__name__": "__main__", "np": np, "plt": plt, "scipy": scipy, "sp": sympy,
              "signal": signal, "linalg": linalg, "optimize": optimize,
              "integrate": integrate}
        ns.update({name: getattr(np, name) for name in NUMPY_NAMES})
        ns.update({name: getattr(plt, name) for name in PLOT_NAMES})
        ns.update({name: self.drawing(name) for name in DRAW_NAMES})
        ns.update(size=np.shape, inv=np.linalg.inv, det=np.linalg.det, eig=np.linalg.eig,
                  rank=np.linalg.matrix_rank, norm=np.linalg.norm, fft=np.fft.fft,
                  ifft=np.fft.ifft, hold=self.hold, grid=self.grid, close=self.close,
                  clc=lambda: self.send(("clc", None)), clear=self.clear, whos=self.whos,
                  show=plt.show, simulate=self.simulate, ask=self.ask,
                  history=self.history, city=self.city, dataset=dataset,
                  analyze_prices=analyze_prices, animate=self.animate, sweep=self.sweep, sensitivity=self.sensitivity,
                  uncertainty=self.uncertainty, analyze_failures=analyze_failures,
                  Circuit=Circuit, formula=formula, formulas=self.formulas, syms=self.syms,
                  scilab=scilab, octave=octave)
        return ns

    # --- functions available to the user ---

    def drawing(self, name):
        draw = getattr(self.plt, name)

        def wrapper(*args, **kwargs):
            if not self.hold_on:
                self.plt.gca().cla()
            return draw(*args, **kwargs)
        wrapper.__name__, wrapper.__doc__ = name, draw.__doc__
        return wrapper

    def hold(self, state="on"):
        self.hold_on = state in ("on", True)

    def grid(self, state="on"):
        self.plt.grid(state in ("on", True))

    def close(self, which=""):
        self.plt.close("all" if str(which).strip() == "all" else which or None)

    def clear(self, *names):
        for name in names or [v["name"] for v in self.variables()]:
            self.ns.pop(name, None)
            if name in self.builtin:
                self.ns[name] = self.builtin[name]

    def whos(self):
        for v in self.variables():
            print(f"{v['name']:<16}{v['size']:<12}{v['type']}")

    def simulate(self, name, **params):
        """Run a SimForge solver, plot it against the exact solution and validate it."""
        from . import run
        return self.report(name, *run(name, params))

    def ask(self, request):
        """Describe a simulation in plain language (needs SIMFORGE_MODEL)."""
        from .agent import ask
        return self.report(*ask(request))

    def report(self, name, params, result):
        from .history import remember
        from .report import describe, draw
        remember(name, params, result)
        draw(self.plt.figure().subplots(), name, result)
        print(describe(name, params, result))
        return result

    def animate(self, name, **params):
        """Run a solver, save an HTML animation next to the scripts and show it."""
        from . import run
        from .history import remember
        from .report import animation, describe
        used, result = run(name, params)
        remember(name, used, result)
        page = animation(name, result)
        with open(f"{name}.html", "w", encoding="utf-8") as file:
            file.write(page)
        self.send(("animation", page))
        print(describe(name, used, result))
        print(f"animation saved as {name}.html")
        return result

    def city(self, place, radius=300):
        """Show buildings around a place in 3D and list the tallest."""
        from .outside import buildings, city_page, city_text
        found = buildings(place, radius)
        self.send(("animation", city_page(found)))
        print(city_text(found))
        return found

    def history(self, search="", last=20):
        """Print earlier runs, newest last, e.g. history("rocket")."""
        from .history import show
        print(show(search, last))

    def sweep(self, name, **values):
        """Run every combination of values, e.g. sweep("pendulum", angle=[10, 90])."""
        from .report import table
        from .study import sweep
        rows = sweep(name, values)
        print(table(rows))
        return rows

    def sensitivity(self, name, output, **inputs):
        """Rank the inputs by their effect on an output (% change per 1% of input)."""
        from .report import table
        from .study import sensitivity
        rows = sensitivity(name, output, inputs)
        print(table(rows))
        return rows

    def uncertainty(self, name, output, spread, limit=None, runs=500, **inputs):
        """Range of an output when inputs vary, e.g. spread={"load": 0.1} for 10%."""
        from .study import uncertainty
        return uncertainty(name, output, spread, inputs, limit, runs)

    def formulas(self, search=""):
        """Print the formulas whose name or area contains the text."""
        from .formulas import find
        print("\n".join(map(str, find(search))) or "No match.")

    def syms(self, names):
        """Create symbols for symbolic maths, as in syms x y."""
        import sympy
        for symbol in sympy.symbols(names, seq=True):
            self.ns[symbol.name] = symbol

    # --- execution ---

    def execute(self, code: str, filename: str | None) -> None:
        """Run a script, or a command (filename None) that echoes unsuppressed values."""
        interactive = filename is None
        filename = filename or "<command>"
        if interactive and "\n" not in code.strip():
            code = translate(code)
        lines = code.splitlines(keepends=True)
        linecache.cache[filename] = (len(code), None, lines, filename)
        try:
            tree = ast.parse(code, filename)
            if not interactive:
                exec(compile(tree, filename, "exec"), self.ns)
                return
            for node in tree.body:
                rest = lines[node.end_lineno - 1].encode()[node.end_col_offset:]
                self.statement(node, filename, quiet=rest.lstrip().startswith(b";"))
        except SystemExit:
            pass
        except KeyboardInterrupt:
            self.send(("err", "Stopped.\n"))
        except BaseException as exc:
            # Hide this module's own frames above the user's code.
            tb = exc.__traceback__
            while tb and tb.tb_frame.f_code.co_filename != filename:
                tb = tb.tb_next
            if tb is None and not isinstance(exc, SyntaxError):
                tb = exc.__traceback__
            self.send(("err", "".join(traceback.format_exception(type(exc), exc, tb))))

    def statement(self, node, filename, quiet):
        if isinstance(node, ast.Expr):
            value = eval(compile(ast.Expression(node.value), filename, "eval"), self.ns)
            if value is None:
                return
            # Plot calls return artists, which are not useful as ans.
            if type(value).__module__.startswith("matplotlib") or (
                    isinstance(value, (list, tuple)) and value
                    and type(value[0]).__module__.startswith("matplotlib")):
                return
            named = isinstance(node.value, ast.Name)
            if not named:
                self.ns["ans"] = value
            shown = [(node.value.id if named else "ans", value)]
        else:
            exec(compile(ast.Module([node], []), filename, "exec"), self.ns)
            targets = (node.targets if isinstance(node, ast.Assign)
                       else [node.target] if isinstance(node, ast.AugAssign) else [])
            shown = [(t.id, self.ns[t.id]) for t in targets if isinstance(t, ast.Name)]
        if not quiet:
            for name, value in shown:
                text = str(value)
                print(f"{name} =\n{text}\n" if "\n" in text else f"{name} = {text}")

    # --- state sent to the page after each run ---

    def variables(self) -> list[dict]:
        found = []
        for name, value in self.ns.items():
            if (name.startswith("_") or value is self.builtin.get(name, self)
                    or isinstance(value, (types.ModuleType, types.FunctionType, type))):
                continue
            shape = getattr(value, "shape", None)
            if isinstance(shape, tuple):
                size = "x".join(map(str, shape)) or "1"
            else:
                size = str(len(value)) if hasattr(value, "__len__") else "1"
            dtype = getattr(value, "dtype", None)
            kind = type(value).__name__ + (f" {dtype}" if shape and dtype else "")
            try:
                big = getattr(value, "size", 0)
                text = (f"min {value.min():.4g}, max {value.max():.4g}"
                        if shape and isinstance(big, int) and big > 6
                        else " ".join(repr(value)[:300].split())[:80])
            except Exception:
                text = ""
            found.append({"name": name, "size": size, "type": kind, "value": text})
        return sorted(found, key=lambda v: v["name"].lower())

    def figures(self) -> list[dict]:
        images = []
        for number in self.plt.get_fignums():
            buffer = io.BytesIO()
            try:
                self.plt.figure(number).savefig(buffer, format="png", dpi=130)
            except Exception as exc:
                self.send(("err", f"Figure {number} could not be drawn: {exc}\n"))
                continue
            images.append({"number": number,
                           "png": base64.b64encode(buffer.getvalue()).decode()})
        return images


def worker(conn, folder: str) -> None:
    """Entry point of the child process."""
    os.chdir(folder)
    sys.path.append(folder)
    session = Session(conn.send)
    sys.stdout = sys.stderr = Output(conn.send)
    conn.send(("ready", None))
    while True:
        try:
            code, filename = conn.recv()
        except KeyboardInterrupt:  # stop pressed while idle
            continue
        except EOFError:
            return
        current = session.plt.get_fignums() and session.plt.gcf().number
        try:
            session.execute(code, filename)
            current = session.plt.get_fignums() and session.plt.gcf().number
            state = {"figures": session.figures(), "current": current,
                     "variables": session.variables()}
            if current:
                session.plt.figure(current)
        except KeyboardInterrupt:
            state = {}
        conn.send(("done", state))
