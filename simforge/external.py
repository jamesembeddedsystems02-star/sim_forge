"""Run code in Scilab or GNU Octave, if they are installed."""
from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path


def _run(program: str, options: list[str], suffix: str, code: str, timeout: float) -> str:
    path = shutil.which(program)
    if not path:
        raise RuntimeError(f"{program} was not found; install it and add it to PATH")
    with tempfile.TemporaryDirectory() as folder:
        script = Path(folder) / f"simforge_job{suffix}"
        script.write_text(code + "\n", "utf-8")
        done = subprocess.run([path, *options, str(script)], text=True, encoding="utf-8",
                              errors="replace", stdin=subprocess.DEVNULL, timeout=timeout,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if done.returncode:
        raise RuntimeError(f"{program} failed:\n{done.stdout.strip()}")
    return done.stdout.strip()


def scilab(code: str, timeout: float = 300) -> str:
    """Run Scilab code and return what it prints."""
    return _run("scilab-cli", ["-nb", "-quit", "-f"], ".sce", code, timeout)


def octave(code: str, timeout: float = 300) -> str:
    """Run MATLAB-style code in GNU Octave and return what it prints."""
    return _run("octave-cli", ["--quiet", "--no-init-file"], ".m", code, timeout)
