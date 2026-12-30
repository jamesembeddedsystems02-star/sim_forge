"""Built-in solvers. Each returns its numerical answer and the exact one."""
from __future__ import annotations

import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import expm, solve_banded

from .core import Param, Result, solver


@solver(
    "heat_rod", "thermodynamics",
    "1D heat conduction in a rod. Both ends are held at 0 K above ambient; the "
    "initial temperature rise is a half sine wave. Crank-Nicolson finite differences.",
    length=Param(1.0, "m", 1e-3, 100),
    diffusivity=Param(1e-4, "m^2/s", 1e-8, 1e-2),
    peak=Param(100.0, "K", 1e-3, 5000),
    time=Param(600.0, "s", 1e-3, 1e7),
    points=Param(101, "", 5, 2001, integer=True),
    steps=Param(400, "", 1, 20000, integer=True),
)
def heat_rod(length, diffusivity, peak, time, points, steps) -> Result:
    x = np.linspace(0, length, points)
    u = peak * np.sin(np.pi * x / length)
    u[-1] = 0.0
    r = diffusivity * (time / steps) / (2 * (x[1] - x[0]) ** 2)
    bands = np.zeros((3, points - 2))
    bands[0, 1:] = bands[2, :-1] = -r
    bands[1] = 1 + 2 * r
    for _ in range(steps):
        rhs = u[1:-1] + r * (u[2:] - 2 * u[1:-1] + u[:-2])
        u[1:-1] = solve_banded((1, 1), bands, rhs)
    decay = np.exp(-diffusivity * np.pi**2 * time / length**2)
    exact = peak * np.sin(np.pi * x / length) * decay
    return Result(x, u, "Position (m)", "Temperature rise (K)", exact, peak, 1e-3,
                  {"peak_temperature_rise_K": float(u.max())})


def free_vibration(mass, damping, stiffness, start, time):
    """Solve m x'' + c x' + k x = 0 from rest; return times, solution, exact solution."""
    omega = np.sqrt(stiffness / mass)
    if max(omega, damping / mass) * time > 2e4:
        raise ValueError("time is too long for a system this fast; shorten it")
    # In units of 1/omega both equations have coefficients of similar size.
    a = np.array([[0, 1], [-1, -damping / (mass * omega)]])
    s = np.linspace(0, time * omega, 501)
    sol = solve_ivp(lambda _, y: a @ y, (0, s[-1]), [1.0, 0.0], t_eval=s, method="DOP853",
                    rtol=1e-9, atol=1e-12)
    if not sol.success:
        raise RuntimeError(sol.message)
    exact = expm(a[None] * s[:, None, None])[:, 0, 0]
    return s / omega, sol.y[0] * start, exact * start


@solver(
    "mass_spring_damper", "mechanics",
    "Free vibration of a mass on a spring and damper, released from rest "
    "(quarter-car style suspension). Adaptive Runge-Kutta.",
    mass=Param(300.0, "kg", 1e-3, 1e6),
    damping=Param(1500.0, "N s/m", 0, 1e7),
    stiffness=Param(20000.0, "N/m", 1e-3, 1e9),
    displacement=Param(0.05, "m", 1e-6, 10),
    time=Param(3.0, "s", 1e-3, 1000),
)
def mass_spring_damper(mass, damping, stiffness, displacement, time) -> Result:
    t, y, exact = free_vibration(mass, damping, stiffness, displacement, time)
    return Result(t, y, "Time (s)", "Displacement (m)", exact, displacement, 1e-5,
                  {"natural_frequency_Hz": float(np.sqrt(stiffness / mass) / (2 * np.pi)),
                   "damping_ratio": float(damping / (2 * np.sqrt(stiffness * mass)))})


@solver(
    "cantilever_beam", "mechanics",
    "Cantilever beam under a uniform load, small deflections. Euler-Bernoulli "
    "finite elements.",
    length=Param(2.0, "m", 1e-3, 100),
    youngs_modulus=Param(210e9, "Pa", 1e5, 2e12),
    second_moment=Param(8e-6, "m^4", 1e-16, 10),
    load=Param(1000.0, "N/m", 1e-6, 1e8),
    elements=Param(20, "", 1, 200, integer=True),
)
def cantilever_beam(length, youngs_modulus, second_moment, load, elements) -> Result:
    h = length / elements
    ei = youngs_modulus * second_moment
    # Rotations are scaled by h so that every stiffness entry has the same size.
    ke = ei / h**3 * np.array([[12, 6, -12, 6], [6, 4, -6, 2],
                               [-12, -6, 12, -6], [6, 2, -6, 4]], dtype=float)
    fe = load * h * np.array([1 / 2, 1 / 12, 1 / 2, -1 / 12])
    size = 2 * (elements + 1)
    k, f = np.zeros((size, size)), np.zeros(size)
    for e in range(elements):
        dofs = slice(2 * e, 2 * e + 4)
        k[dofs, dofs] += ke
        f[dofs] += fe
    u = np.zeros(size)
    u[2:] = np.linalg.solve(k[2:, 2:], f[2:])
    x, w = np.linspace(0, length, elements + 1), u[::2]
    exact = load * x**2 * (6 * length**2 - 4 * length * x + x**2) / (24 * ei)
    if w[-1] > 0.1 * length:
        raise ValueError("deflection exceeds 10% of the length; "
                         "small-deflection theory does not apply")
    return Result(x, w, "Position (m)", "Deflection (m)", exact, float(exact[-1]), 1e-5,
                  {"tip_deflection_m": float(w[-1]),
                   "root_moment_Nm": float(k[1] @ u - f[1]) * h})
