"""Solver registry, parameter checking and the validation gate."""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable

import numpy as np


@dataclass(frozen=True)
class Param:
    default: float
    unit: str
    low: float
    high: float
    integer: bool = False


@dataclass(repr=False)
class Result:
    x: np.ndarray
    y: np.ndarray
    x_label: str
    y_label: str
    reference: np.ndarray  # trusted answer at the same points
    scale: float           # characteristic magnitude used to normalise the error
    tolerance: float
    summary: dict[str, float] = field(default_factory=dict)
    check: str = "the exact solution"  # what the reference is
    tracks: dict[str, np.ndarray] = field(default_factory=dict)  # other curves over x

    @property
    def error(self) -> float:
        return float(np.max(np.abs(self.y - self.reference)) / self.scale)

    @property
    def passed(self) -> bool:
        # A NaN error compares False, so a diverged run fails.
        return bool(self.error <= self.tolerance)

    def __repr__(self) -> str:
        return (f"Result({len(self.x)} points, validation "
                f"{'PASSED' if self.passed else 'FAILED'}; use .x, .y, .summary)")


@dataclass(frozen=True)
class Solver:
    name: str
    area: str
    description: str
    params: dict[str, Param]
    func: Callable[..., Result]


SOLVERS: dict[str, Solver] = {}


def solver(name: str, area: str, description: str, /, **params: Param):
    def register(func):
        SOLVERS[name] = Solver(name, area, description, params, func)
        return func
    return register


def check_params(spec: Solver, given: dict) -> dict:
    unknown = set(given) - set(spec.params)
    if unknown:
        raise ValueError(f"{spec.name}: unknown parameters {sorted(unknown)}")
    clean = {}
    for key, p in spec.params.items():
        try:
            value = float(given.get(key, p.default))
        except (TypeError, ValueError):
            raise ValueError(f"{key} must be a number") from None
        if not math.isfinite(value) or not p.low <= value <= p.high:
            raise ValueError(f"{key}={value} is outside [{p.low}, {p.high}] {p.unit}")
        if p.integer:
            if value != int(value):
                raise ValueError(f"{key} must be a whole number")
            value = int(value)
        clean[key] = value
    return clean


def run(name: str, given: dict | None = None) -> tuple[dict, Result]:
    """Run a solver; return the parameters actually used and the result."""
    if name not in SOLVERS:
        raise ValueError(f"unknown solver {name!r}; available: {sorted(SOLVERS)}")
    spec = SOLVERS[name]
    params = check_params(spec, given or {})
    return params, spec.func(**params)
