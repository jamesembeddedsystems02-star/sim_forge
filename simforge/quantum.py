"""Quantum computer simulator, on the CPU or an NVIDIA GPU, with Grover and Shor.

Qubit 0 is the most significant bit: in |10>, qubit 0 is 1.
"""
from __future__ import annotations

import os
from fractions import Fraction
from math import gcd

import numpy as np
import psutil

from .core import Param, Result, solver

GPU_FROM_QUBITS = 18  # smaller circuits finish sooner on the CPU
ROOT_HALF = 1 / np.sqrt(2)


def load_gpu():
    """Return CuPy if it is installed and can use a GPU, otherwise the reason."""
    try:
        import cupy
    except ImportError:
        return None, "CuPy is not installed"
    try:
        cupy.zeros(1).sum().item()  # fails here if there is no working GPU
    except Exception as exc:
        return None, f"CuPy found no working GPU: {exc}"
    return cupy, ""


def pick_arrays(qubits: int, device: str | None):
    """Choose NumPy or CuPy. device is auto, cpu or gpu (default: SIMFORGE_DEVICE)."""
    device = device or os.environ.get("SIMFORGE_DEVICE", "auto")
    if device not in ("auto", "cpu", "gpu"):
        raise ValueError("device must be auto, cpu or gpu")
    if device == "gpu" or (device == "auto" and qubits >= GPU_FROM_QUBITS):
        cupy, reason = load_gpu()
        if cupy:
            free = cupy.cuda.runtime.memGetInfo()[0]
            if 2 * 16 * 2**qubits <= free:  # the state and working copies
                return cupy
            reason = f"{qubits} qubits need more GPU memory than is free"
        if device == "gpu":
            raise RuntimeError(reason)
    needed, free = 2.5 * 16 * 2.0**qubits, psutil.virtual_memory().available
    if needed > free or qubits > 32:
        raise ValueError(f"{qubits} qubits need {needed / 2**30:.3g} GB of memory and "
                         f"{free / 2**30:.3g} GB is free; each extra qubit doubles it")
    return np


class Circuit:
    """An ideal, noise-free quantum computer that holds the full state.

    qc = Circuit(2); qc.h(0).cx(0, 1); qc.counts(1000)
    """

    def __init__(self, qubits: int, device: str | None = None):
        if qubits < 1:
            raise ValueError("a circuit needs at least one qubit")
        self.n, self.xp = qubits, pick_arrays(qubits, device)
        self.state = self.xp.zeros((2,) * qubits, complex)
        self.state[(0,) * qubits] = 1

    @property
    def device(self) -> str:
        return "cpu" if self.xp is np else "gpu"

    def __repr__(self):
        return f"Circuit({self.n} qubits on {self.device})"

    def gate(self, matrix, target: int, controls=()) -> Circuit:
        """Apply any 2x2 unitary to a qubit, optionally only when all controls are 1."""
        used = (target, *controls)
        if len(set(used)) != len(used) or not all(0 <= q < self.n for q in used):
            raise ValueError(f"qubits must be different and between 0 and {self.n - 1}")
        (a, b), (c, d) = np.asarray(matrix, complex).tolist()
        zero = [slice(None)] * self.state.ndim
        for q in controls:
            zero[q] = 1
        one = list(zero)
        zero[target], one[target] = 0, 1
        zero, one = tuple(zero), tuple(one)
        if b == c == 0:
            if a != 1:
                self.state[zero] *= a
            if d != 1:
                self.state[one] *= d
            return self
        low, high = self.state[zero].copy(), self.state[one].copy()
        self.state[zero] = a * low + b * high
        self.state[one] = c * low + d * high
        return self

    def h(self, q): return self.gate([[ROOT_HALF, ROOT_HALF], [ROOT_HALF, -ROOT_HALF]], q)
    def x(self, q): return self.gate([[0, 1], [1, 0]], q)
    def y(self, q): return self.gate([[0, -1j], [1j, 0]], q)
    def z(self, q): return self.gate([[1, 0], [0, -1]], q)
    def s(self, q): return self.p(np.pi / 2, q)
    def t(self, q): return self.p(np.pi / 4, q)
    def p(self, angle, q): return self.gate([[1, 0], [0, np.exp(1j * angle)]], q)

    def rx(self, angle, q):
        c, s = np.cos(angle / 2), np.sin(angle / 2)
        return self.gate([[c, -1j * s], [-1j * s, c]], q)

    def ry(self, angle, q):
        c, s = np.cos(angle / 2), np.sin(angle / 2)
        return self.gate([[c, -s], [s, c]], q)

    def rz(self, angle, q):
        return self.gate([[np.exp(-0.5j * angle), 0], [0, np.exp(0.5j * angle)]], q)

    def cx(self, control, target): return self.gate([[0, 1], [1, 0]], target, (control,))
    def cz(self, control, target): return self.gate([[1, 0], [0, -1]], target, (control,))
    def ccx(self, c1, c2, target): return self.gate([[0, 1], [1, 0]], target, (c1, c2))

    def cp(self, angle, control, target):
        return self.gate([[1, 0], [0, np.exp(1j * angle)]], target, (control,))

    def swap(self, a, b): return self.cx(a, b).cx(b, a).cx(a, b)

    def qft(self, inverse: bool = False) -> Circuit:
        """Quantum Fourier transform of all qubits."""
        steps = [("h", (j,)) if k == j else ("cp", (np.pi / 2 ** (k - j), k, j))
                 for j in range(self.n) for k in range(j, self.n)]
        steps += [("swap", (j, self.n - 1 - j)) for j in range(self.n // 2)]
        for name, args in reversed(steps) if inverse else steps:
            if name == "cp" and inverse:
                args = (-args[0], *args[1:])
            getattr(self, name)(*args)
        return self

    def amplitudes(self) -> np.ndarray:
        flat = self.state.reshape(-1)
        return flat.copy() if self.xp is np else self.xp.asnumpy(flat)

    def probabilities(self) -> np.ndarray:
        return np.abs(self.amplitudes()) ** 2

    def counts(self, shots: int = 1000, seed: int | None = None) -> dict[str, int]:
        """Measure every qubit many times; returns {bits: how often}."""
        p = self.probabilities()
        found, how_often = np.unique(
            np.random.default_rng(seed).choice(p.size, shots, p=p / p.sum()), return_counts=True)
        return {format(int(i), f"0{self.n}b"): int(c) for i, c in zip(found, how_often)}


def compare_devices(qubits: int = 20) -> str:
    """Run one circuit on the CPU and the GPU and report time and agreement."""
    from time import perf_counter
    cupy, reason = load_gpu()
    if not cupy:
        return (f"GPU: not available ({reason}).\nEverything still works on the CPU. "
                "For an NVIDIA GPU: pip install cupy-cuda12x (or the build for your CUDA).")
    name = cupy.cuda.runtime.getDeviceProperties(0)["name"].decode()
    times, states = [], []
    for device in ("cpu", "gpu"):
        Circuit(4, device).qft().amplitudes()  # warm up
        start = perf_counter()
        circuit = Circuit(qubits, device).x(qubits - 1).qft()
        states.append(circuit.amplitudes())
        times.append(perf_counter() - start)
    difference = np.abs(states[0] - states[1]).max() / np.abs(states[0]).max()
    return (f"GPU: {name}\n{qubits}-qubit Fourier transform: CPU {times[0]:.2f} s, "
            f"GPU {times[1]:.2f} s\nCPU and GPU answers "
            f"{'agree' if difference < 1e-9 else 'DISAGREE'} (difference {difference:.1e})")


@solver(
    "grover_search", "quantum computing",
    "Grover's quantum search: chance of finding one marked item against the number of "
    "steps. Simulated gate by gate on an ideal quantum computer.",
    qubits=Param(8, "", 2, 14, integer=True),
    marked=Param(5, "item number", 0, 2**14 - 1, integer=True),
)
def grover_search(qubits, marked) -> Result:
    size = 2**qubits
    if marked >= size:
        raise ValueError(f"with {qubits} qubits the item number must be below {size}")
    circuit = Circuit(qubits)
    item = tuple(int(b) for b in format(marked, f"0{qubits}b"))
    angle = np.arcsin(1 / np.sqrt(size))
    best = max(1, round(np.pi / (4 * angle) - 0.5))

    def hadamards():
        for q in range(qubits):
            circuit.h(q)

    hadamards()
    chance = [abs(complex(circuit.state[item])) ** 2]
    for _ in range(2 * best):
        circuit.state[item] *= -1           # oracle marks the item
        hadamards()
        circuit.state *= -1                 # reflect about the starting state
        circuit.state[(0,) * qubits] *= -1
        hadamards()
        chance.append(abs(complex(circuit.state[item])) ** 2)
    k = np.arange(2 * best + 1)
    return Result(k, np.array(chance), "Grover steps", "Chance of finding the item",
                  np.sin((2 * k + 1) * angle) ** 2, 1.0, 1e-9,
                  {"best_steps": float(best), "chance_at_best": float(chance[best]),
                   "classical_average_tries": (size + 1) / 2})


@solver(
    "shor_factoring", "quantum computing",
    "Shor's algorithm factoring a small number: probability of each measured value. "
    "Simulated on an ideal quantum computer.",
    number=Param(15, "", 6, 63, integer=True),
    base=Param(7, "", 2, 62, integer=True),
)
def shor_factoring(number, base) -> Result:
    if base >= number or gcd(base, number) != 1:
        raise ValueError("base must be below the number and share no factor with it")
    count = 2 * number.bit_length()
    q = 2**count
    circuit = Circuit(count)
    for i in range(count):
        circuit.h(i)
    # Modular exponentiation: |x>|1> becomes |x>|base^x mod number>.
    powers = np.array([pow(base, x, number) for x in range(q)])
    xp = circuit.xp
    joint = xp.zeros((q, number), complex)
    joint[xp.arange(q), xp.asarray(powers)] = circuit.state.reshape(-1)
    circuit.state = joint.reshape((2,) * count + (number,))
    circuit.qft(inverse=True)
    p = (np.abs(circuit.amplitudes().reshape(q, number)) ** 2).sum(axis=1)

    order = next(r for r in range(1, number) if powers[r] == 1)
    value = np.arange(q)
    exact = np.zeros(q)
    bottom = np.sin(np.pi * (order * value % q) / q) ** 2
    for first in range(order):  # one geometric series for each remainder
        terms = (q - first - 1) // order + 1
        top = np.sin(np.pi * (terms * order * value % q) / q) ** 2
        exact += np.where(bottom == 0, terms**2, top / np.where(bottom == 0, 1, bottom))
    exact /= q**2

    # What the algorithm itself does with the most likely measurements.
    summary = {}
    for v in np.argsort(-p, kind="stable")[:4 * order]:
        r = Fraction(int(v), q).limit_denominator(number - 1).denominator
        if pow(base, r, number) == 1:
            summary["order_found"] = float(r)
            factor = gcd(pow(base, r // 2, number) - 1, number) if r % 2 == 0 else 1
            if 1 < factor < number:
                summary |= {"factor_1": float(factor), "factor_2": float(number // factor)}
            else:
                summary["factors_found"] = 0.0  # unlucky base; try another
            break
    return Result(value, p, "Measured value", "Probability", exact, float(exact.max()), 1e-9,
                  summary)
