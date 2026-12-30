"""Thermodynamics, chemistry, electrochemistry, biology and chaos solvers.

Models without a closed-form answer are solved twice by unrelated methods, and the
two answers must agree. That checks the calculation, not the model's assumptions.
"""
from __future__ import annotations

import numpy as np
from scipy import constants as const
from scipy.integrate import simpson, solve_ivp
from scipy.linalg import solve_banded
from scipy.special import exprel, wrightomega

from .core import Param, Result, solver

TWO_SOLVERS = "a second, unrelated solver"


def solve_twice(rate, start, t, first="LSODA", second="Radau"):
    answers = []
    for method in (first, second):
        sol = solve_ivp(rate, (t[0], t[-1]), start, t_eval=t, method=method,
                        rtol=1e-9, atol=1e-10)
        if not sol.success:
            raise RuntimeError(sol.message)
        answers.append(sol.y)
    return answers


def spikes(t, v, level):
    """Interpolated times at which v rises through a level."""
    i = np.flatnonzero((v[:-1] < level) & (v[1:] >= level))
    return t[i] + (level - v[i]) / (v[i + 1] - v[i]) * (t[i + 1] - t[i])


# --- thermodynamics ---

@solver(
    "engine_cycle", "thermodynamics",
    "Ideal Otto (petrol engine) cycle: efficiency against compression ratio, from the "
    "pressure-volume work integral. Real engines lose more.",
    max_compression=Param(14.0, "", 2, 30),
    heat_capacity_ratio=Param(1.4, "", 1.05, 1.67),
    heat_added=Param(1800.0, "kJ/kg", 1, 1e4),
    intake_temperature=Param(300.0, "K", 200, 500),
)
def engine_cycle(max_compression, heat_capacity_ratio, heat_added, intake_temperature) -> Result:
    g, gas = heat_capacity_ratio, 0.287  # kJ/(kg K), air
    cv = gas / (g - 1)
    ratio = np.linspace(1.5, max_compression, 60)
    efficiency = []
    for r in ratio:
        v = np.geomspace(1 / r, 1, 401)  # volume relative to intake
        # Isentropes from p v^g = constant; work is the integral of p dv.
        low = gas * intake_temperature * v**-g
        t2 = low[0] * v[0] / gas
        t3 = t2 + heat_added / cv
        high = gas * t3 / v[0] * (v / v[0]) ** -g
        work = simpson((high - low) * v, x=np.log(v))
        efficiency.append(work / heat_added)
    efficiency = np.array(efficiency) * 100
    exact = (1 - ratio ** (1 - g)) * 100
    return Result(ratio, efficiency, "Compression ratio", "Efficiency (%)", exact, 100, 1e-5,
                  {"efficiency_at_max_percent": float(efficiency[-1])})


# --- chemistry ---

@solver(
    "reaction_chain", "chemistry",
    "Two first-order reactions in a row, A to B to C; gives the concentration of B.",
    k1=Param(0.5, "1/s", 1e-9, 1e6),
    k2=Param(0.2, "1/s", 1e-9, 1e6),
    concentration=Param(1.0, "mol/L", 1e-9, 1000),
    time=Param(20.0, "s", 1e-9, 1e10),
)
def reaction_chain(k1, k2, concentration, time) -> Result:
    if max(k1, k2) * time > 1e6:
        raise ValueError("time is too long for reactions this fast; shorten it")
    t = np.linspace(0, time, 301)
    sol = solve_ivp(lambda _, s: [-k1 * s[0], k1 * s[0] - k2 * s[1]], (0, time), [1, 0],
                    t_eval=t, method="Radau", rtol=1e-9, atol=1e-12)
    b = sol.y[1] * concentration
    exact = (concentration * k1 * t * np.exp(-min(k1, k2) * t) * exprel(-abs(k2 - k1) * t))
    return Result(t, b, "Time (s)", "Concentration of B (mol/L)", exact, concentration, 1e-6,
                  {"highest_B_mol_per_L": float(b.max()), "time_of_highest_s": float(t[b.argmax()])})


@solver(
    "electrode_current", "electrochemistry",
    "Current at a flat electrode after a voltage step, limited by diffusion "
    "(chronoamperometry). Checked against the Cottrell equation.",
    electrons=Param(1, "", 1, 8, integer=True),
    area=Param(0.1, "cm^2", 1e-6, 1e4),
    diffusivity=Param(1e-5, "cm^2/s", 1e-9, 1e-3),
    concentration=Param(1.0, "mmol/L", 1e-6, 1e4),
    time=Param(10.0, "s", 1e-6, 1e5),
)
def electrode_current(electrons, area, diffusivity, concentration, time) -> Result:
    # Scaled so that diffusivity, time and bulk concentration are all 1.
    nx, nt = 1200, 4000
    dx, dt = 7 / nx, 1 / nt
    c = np.ones(nx + 1)
    c[0] = 0
    r = dt / dx**2
    bands = np.zeros((3, nx - 1))
    bands[0, 1:] = bands[2, :-1] = -r
    bands[1] = 1 + 2 * r
    flux = []
    for _ in range(nt):
        rhs = c[1:-1].copy()
        rhs[-1] += r
        c[1:-1] = solve_banded((1, 1), bands, rhs)
        flux.append((4 * c[1] - c[2]) / (2 * dx))
    skip = nt // 20  # the current is infinite at the instant of the step
    s = np.arange(1, nt + 1)[skip:] * dt
    faraday = const.N_A * const.e
    unit = (electrons * faraday * area * concentration * 1e-6
            * np.sqrt(diffusivity / time) * 1e6)  # microamperes
    y, exact = np.array(flux[skip:]) * unit, unit / np.sqrt(np.pi * s)
    return Result(s * time, y, "Time (s)", "Current (uA)", exact, float(exact[0]), 1e-2,
                  {"final_current_uA": float(y[-1])})


# --- biology ---

@solver(
    "heart_rhythm", "biology",
    "Electrical rhythm of one heart pacemaker (Purkinje) cell, Noble 1962 model: the cell "
    "voltage that fires by itself. A teaching model, not for diagnosis.",
    time=Param(3000.0, "ms", 10, 20000),
    sodium=Param(1.0, "x normal sodium conductance", 0.2, 2),
    potassium=Param(1.0, "x normal potassium conductance", 0.5, 2),
)
def heart_rhythm(time, sodium, potassium) -> Result:
    def rate(_, state):
        v, m, h, n = state
        am, bm = 1.5 / exprel((-v - 48) / 15), 0.6 / exprel((v + 8) / 5)
        ah, bh = 0.17 * np.exp((-v - 90) / 20), 1 / (1 + np.exp((-v - 42) / 10))
        an, bn = 0.001 / exprel((-v - 50) / 10), 0.002 * np.exp((-v - 90) / 80)
        g_k = 1.2 * np.exp((-v - 90) / 50) + 0.015 * np.exp((v + 90) / 60) + 1.2 * n**4
        i_na = (400 * sodium * m**3 * h + 0.14) * (v - 40)
        i_k = potassium * g_k * (v + 100)
        return [-(i_na + i_k) / 12, am * (1 - m) - bm * m,
                ah * (1 - h) - bh * h, an * (1 - n) - bn * n]

    t = np.linspace(0, time, max(1001, int(time) + 1))
    y, check = solve_twice(rate, [-80, 0.05, 0.8, 0.01], t)
    beats = spikes(t, y[0], -20)
    summary = {"beats": float(len(beats)), "highest_mV": float(y[0].max()),
               "lowest_mV": float(y[0].min())}
    if len(beats) > 1:
        summary["beats_per_minute"] = float(60000 / np.diff(beats)[-1])
    return Result(t, y[0], "Time (ms)", "Cell voltage (mV)", check[0], 100.0, 1e-3, summary,
                  check=TWO_SOLVERS)


@solver(
    "nerve_impulse", "biology",
    "Nerve cell firing under a steady current, Hodgkin-Huxley 1952 squid axon model at "
    "6.3 C.",
    current=Param(10.0, "uA/cm^2", 0, 150),
    time=Param(100.0, "ms", 1, 2000),
)
def nerve_impulse(current, time) -> Result:
    def rate(_, state):
        v, m, h, n = state
        am, bm = 1 / exprel(-(v + 40) / 10), 4 * np.exp(-(v + 65) / 18)
        ah, bh = 0.07 * np.exp(-(v + 65) / 20), 1 / (1 + np.exp(-(v + 35) / 10))
        an, bn = 0.1 / exprel(-(v + 55) / 10), 0.125 * np.exp(-(v + 65) / 80)
        ionic = (120 * m**3 * h * (v - 50) + 36 * n**4 * (v + 77) + 0.3 * (v + 54.387))
        return [current - ionic, am * (1 - m) - bm * m,
                ah * (1 - h) - bh * h, an * (1 - n) - bn * n]

    t = np.linspace(0, time, max(1001, int(time * 20) + 1))
    y, check = solve_twice(rate, [-65, 0.0529, 0.5961, 0.3177], t)
    fired = spikes(t, y[0], 0)
    summary = {"impulses": float(len(fired)), "highest_mV": float(y[0].max())}
    if len(fired) > 1:
        summary["firing_rate_Hz"] = float(1000 / np.diff(fired)[-1])
    return Result(t, y[0], "Time (ms)", "Cell voltage (mV)", check[0], 100.0, 1e-3, summary,
                  check=TWO_SOLVERS)


@solver(
    "enzyme_reaction", "biology",
    "Substrate used up by an enzyme (Michaelis-Menten kinetics).",
    substrate=Param(10.0, "mmol/L", 1e-6, 1e4),
    max_rate=Param(1.0, "mmol/L/min", 1e-9, 1e6),
    michaelis_constant=Param(2.0, "mmol/L", 1e-6, 1e4),
    time=Param(20.0, "min", 1e-6, 1e6),
)
def enzyme_reaction(substrate, max_rate, michaelis_constant, time) -> Result:
    s0, km = substrate / michaelis_constant, max_rate / michaelis_constant
    if km * time > 1e6:
        raise ValueError("time is too long for a reaction this fast; shorten it")
    t = np.linspace(0, time, 301)
    sol = solve_ivp(lambda _, s: -km * s / (1 + s), (0, time), [s0], t_eval=t,
                    method="Radau", rtol=1e-9, atol=1e-12 * s0)
    exact = michaelis_constant * wrightomega(np.log(s0) + s0 - km * t).real
    y = sol.y[0] * michaelis_constant
    return Result(t, y, "Time (min)", "Substrate (mmol/L)", exact, substrate, 1e-6,
                  {"substrate_left_mmol_per_L": float(y[-1])})


@solver(
    "epidemic", "biology",
    "Spread of an infection through a well-mixed population (SIR model).",
    reproduction_number=Param(2.5, "", 0.1, 20),
    infectious_days=Param(7.0, "days", 0.1, 365),
    first_infected=Param(0.001, "fraction", 1e-9, 0.5),
    time=Param(150.0, "days", 1, 3650),
)
def epidemic(reproduction_number, infectious_days, first_infected, time) -> Result:
    def rate(_, state):
        s, i = state
        new = reproduction_number / infectious_days * s * i
        return [-new, new - i / infectious_days]

    t = np.linspace(0, time, 601)
    y, check = solve_twice(rate, [1 - first_infected, first_infected], t)
    return Result(t, y[1] * 100, "Time (days)", "Infected (% of people)", check[1] * 100,
                  100, 1e-5, {"peak_infected_percent": float(y[1].max() * 100),
                              "peak_day": float(t[y[1].argmax()]),
                              "ever_infected_percent": float((1 - y[0, -1]) * 100)},
                  check=TWO_SOLVERS)


# --- mathematics ---

@solver(
    "lorenz_chaos", "mathematics",
    "Lorenz system, the standard example of chaos. Limited to times over which two solvers "
    "can still agree.",
    sigma=Param(10.0, "", 0.1, 50),
    rho=Param(28.0, "", 0, 100),
    beta=Param(8 / 3, "", 0.1, 10),
    time=Param(15.0, "", 0.1, 20),
)
def lorenz_chaos(sigma, rho, beta, time) -> Result:
    def rate(_, s):
        return [sigma * (s[1] - s[0]), s[0] * (rho - s[2]) - s[1], s[0] * s[1] - beta * s[2]]

    t = np.linspace(0, time, 2001)
    y, check = solve_twice(rate, [1, 1, 1], t, first="DOP853")
    return Result(t, y[0], "Time", "x", check[0], 20, 1e-2,
                  {"final_x": float(y[0, -1])}, check=TWO_SOLVERS)


@solver(
    "chaos_analysis", "mathematics",
    "Finds where a simple growth rule, x -> r x (1 - x), turns chaotic. A positive value means "
    "tiny differences grow, so long-range prediction is impossible.",
    lowest=Param(2.8, "", 1.1, 3.99),
    highest=Param(4.0, "", 1.2, 4),
    steps=Param(20000, "", 1000, 200000, integer=True),
)
def chaos_analysis(lowest, highest, steps) -> Result:
    if highest <= lowest:
        raise ValueError("highest must be above lowest")
    r = np.linspace(lowest, highest, 601)
    x, slope, growth, gap = np.full_like(r, 0.4), np.zeros_like(r), np.zeros_like(r), 1e-7
    for i in range(steps + 1000):
        new = r * x * (1 - x)
        if i >= 1000:  # after settling: exact slope, and two runs started close together
            slope += np.log(np.maximum(abs(r * (1 - 2 * x)), 1e-5))
            above, below = (r * (x + s) * (1 - x - s) for s in (gap, -gap))
            growth += np.log(np.maximum(abs(above - below) / (2 * gap), 1e-5))
        x = new
    y, check = slope / steps, growth / steps
    return Result(r, y, "Growth setting r", "Growth of small differences (per step)", check, 1.0,
                  1e-4, {"first_chaotic_r": float(r[np.argmax(y > 0.01)] if (y > 0.01).any()
                                                  else np.nan),
                         "chaotic_percent_of_range": float((y > 0.01).mean() * 100),
                         "growth_at_highest_r": float(y[-1])},
                  check="two runs started almost together")
