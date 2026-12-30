"""Medicine, networks of neurons, artificial neural networks and AI growth.

Teaching models. None of them is suitable for diagnosis, treatment or choosing a dose.
"""
from __future__ import annotations

import numpy as np
from scipy.integrate import solve_ivp
from scipy.special import exprel

from .core import Param, Result, solver
from .life import TWO_SOLVERS, solve_twice, spikes


@solver(
    "drug_level", "medicine",
    "Drug concentration in blood with repeated swallowed doses (one-compartment model). "
    "Values are generic examples, not dosing advice.",
    dose=Param(100.0, "mg", 1e-3, 1e5),
    interval=Param(8.0, "h", 0.5, 168),
    doses=Param(6, "", 1, 50, integer=True),
    absorption=Param(1.2, "1/h", 0.01, 20),
    half_life=Param(6.0, "h", 0.1, 1000),
    volume=Param(40.0, "L", 1, 5000),
    fraction_absorbed=Param(0.9, "", 0.01, 1),
)
def drug_level(dose, interval, doses, absorption, half_life, volume, fraction_absorbed) -> Result:
    out = np.log(2) / half_life
    per_dose = dose * fraction_absorbed / volume
    gut, blood, t_all, y_all = 0.0, 0.0, [], []
    for i in range(doses):  # restart at each dose, where the input jumps
        gut += per_dose
        t = np.linspace(0, interval, 101)
        sol = solve_ivp(lambda _, s: [-absorption * s[0], absorption * s[0] - out * s[1]],
                        (0, interval), [gut, blood], t_eval=t, method="Radau",
                        rtol=1e-9, atol=1e-12 * per_dose)
        gut, blood = sol.y[:, -1]
        t_all.append(t[:-1] + i * interval)
        y_all.append(sol.y[1, :-1])
    t, y = np.concatenate(t_all), np.concatenate(y_all)
    exact = np.zeros_like(t)
    for i in range(doses):  # add up the single-dose answers
        s = np.maximum(t - i * interval, 0)
        exact += (per_dose * absorption * s * np.exp(-min(absorption, out) * s)
                  * exprel(-abs(absorption - out) * s))
    last = y[-100:]
    return Result(t, y, "Time (h)", "Concentration (mg/L)", exact, float(exact.max()), 1e-6,
                  {"highest_mg_per_L": float(y.max()),
                   "lowest_in_last_interval_mg_per_L": float(last.min())})


@solver(
    "blood_pressure", "medicine",
    "Artery pressure over heartbeats, treating the arteries as an elastic tank with a leak "
    "(two-element Windkessel model).",
    heart_rate=Param(70.0, "beats/min", 30, 220),
    stroke_volume=Param(70.0, "mL", 10, 200),
    resistance=Param(1.1, "mmHg s/mL", 0.1, 5),
    compliance=Param(1.3, "mL/mmHg", 0.1, 5),
)
def blood_pressure(heart_rate, stroke_volume, resistance, compliance) -> Result:
    beat = 60 / heart_rate
    push = 0.35 * beat  # part of the beat in which blood is ejected
    w, tau = np.pi / push, resistance * compliance
    peak = stroke_volume * w / 2

    # Start on the exact repeating solution; the solver must then stay on it.
    # During ejection: p = c e^(-t/tau) + a sin(wt) + b cos(wt).
    a = peak * resistance / (1 + (w * tau) ** 2)
    b = -a * w * tau
    decay = np.exp(-push / tau)
    rest = np.exp(-(beat - push) / tau)
    c = (-b * rest - b) / (1 - decay * rest)
    start = p = c + b
    t_all, y_all, exact_all = [], [], []
    beats = 4
    for i in range(beats):
        for begin, end, flow in ((0, push, peak), (push, beat, 0)):
            t = np.linspace(begin, end, 101)
            sol = solve_ivp(lambda s, y: (flow * np.sin(w * s) - y / resistance) / compliance,
                            (begin, end), [p], t_eval=t, method="DOP853", rtol=1e-10, atol=1e-10)
            p = sol.y[0, -1]
            t_all.append(t[:-1] + i * beat)
            y_all.append(sol.y[0, :-1])
            exact_all.append((c * np.exp(-t / tau) + a * np.sin(w * t) + b * np.cos(w * t)
                              if flow else (c * decay - b) * np.exp(-(t - push) / tau))[:-1])
    t, y, exact = map(np.concatenate, (t_all, y_all, exact_all))
    return Result(t, y, "Time (s)", "Artery pressure (mmHg)", exact, float(exact.max()), 1e-7,
                  {"systolic_mmHg": float(y.max()), "diastolic_mmHg": float(y.min()),
                   "mean_mmHg": float(stroke_volume / beat * resistance),
                   "cardiac_output_L_per_min": stroke_volume * heart_rate / 1000})


@solver(
    "tumour_growth", "medicine",
    "Tumour size under the Gompertz growth law, with an optional constant kill rate from "
    "treatment.",
    start_volume=Param(0.1, "cm^3", 1e-6, 1000),
    limit_volume=Param(100.0, "cm^3", 1e-3, 1e5),
    growth=Param(0.01, "1/day", 1e-5, 1),
    treatment=Param(0.0, "1/day", 0, 1),
    time=Param(365.0, "days", 1, 10000),
)
def tumour_growth(start_volume, limit_volume, growth, treatment, time) -> Result:
    t = np.linspace(0, time, 401)
    sol = solve_ivp(lambda _, v: v * (growth * np.log(limit_volume / np.maximum(v, 1e-300))
                                      - treatment), (0, time), [start_volume], t_eval=t,
                    method="Radau", rtol=1e-9, atol=1e-13)
    limit = np.log(limit_volume) - treatment / growth
    exact = np.exp(limit + (np.log(start_volume) - limit) * np.exp(-growth * t))
    return Result(t, sol.y[0], "Time (days)", "Volume (cm^3)", exact, float(exact.max()), 1e-6,
                  {"final_volume_cm3": float(sol.y[0, -1])})


@solver(
    "neuron_network", "neural networks",
    "Chain of living nerve cells (Hodgkin-Huxley) joined by synapses: the first is "
    "stimulated and the signal passes along. Shows the last cell.",
    neurons=Param(5, "", 2, 50, integer=True),
    synapse_strength=Param(0.5, "mS/cm^2", 0, 5),
    current=Param(10.0, "uA/cm^2", 0, 100),
    time=Param(60.0, "ms", 5, 300),
)
def neuron_network(neurons, synapse_strength, current, time) -> Result:
    drive = np.zeros(neurons)
    drive[0] = current

    def rate(_, state):
        v, m, h, n, g = state.reshape(5, neurons)
        am, bm = 1 / exprel(-(v + 40) / 10), 4 * np.exp(-(v + 65) / 18)
        ah, bh = 0.07 * np.exp(-(v + 65) / 20), 1 / (1 + np.exp(-(v + 35) / 10))
        an, bn = 0.1 / exprel(-(v + 55) / 10), 0.125 * np.exp(-(v + 65) / 80)
        ionic = 120 * m**3 * h * (v - 50) + 36 * n**4 * (v + 77) + 0.3 * (v + 54.387)
        received = np.concatenate([[0], g[:-1]])  # opened by the cell before
        released = 1 / (1 + np.exp(-(v - 2) / 5))
        return np.concatenate([
            drive - ionic - synapse_strength * received * v,
            am * (1 - m) - bm * m, ah * (1 - h) - bh * h, an * (1 - n) - bn * n,
            1.1 * released * (1 - g) - 0.19 * g])

    start = np.repeat([-65, 0.0529, 0.5961, 0.3177, 0], neurons)
    t = np.linspace(0, time, max(601, int(time * 20) + 1))
    y, check = solve_twice(rate, start, t, first="DOP853", second="LSODA")
    first = [spikes(t, y[i], 0) for i in range(neurons)]
    summary = {"cells_that_fired": float(sum(len(s) > 0 for s in first))}
    if len(first[-1]):
        summary["delay_first_to_last_ms"] = float(first[-1][0] - first[0][0])
    return Result(t, y[neurons - 1], "Time (ms)", "Last cell voltage (mV)", check[neurons - 1],
                  100.0, 1e-3, summary, check=TWO_SOLVERS,
                  tracks={f"cell {i + 1}": y[i] for i in range(neurons)})


@solver(
    "neural_network_training", "neural networks",
    "Artificial neural network with one hidden layer learning a sine wave by gradient "
    "descent. Backpropagation is checked against gradients found by nudging every weight.",
    hidden=Param(8, "neurons", 1, 32, integer=True),
    learning_rate=Param(0.1, "", 1e-4, 1),
    steps=Param(1000, "", 10, 3000, integer=True),
    seed=Param(1, "", 0, 1e9, integer=True),
)
def neural_network_training(hidden, learning_rate, steps, seed) -> Result:
    x = np.linspace(-1, 1, 32)
    target = np.sin(np.pi * x)
    size = 3 * hidden + 1

    def loss(w):  # w has shape (..., size): input weights, biases, output weights, bias
        a, b, c, d = (w[..., :hidden, None], w[..., hidden:2 * hidden, None],
                      w[..., 2 * hidden:-1, None], w[..., -1:])
        output = (c * np.tanh(a * x + b)).sum(axis=-2) + d
        return ((output - target) ** 2).mean(axis=-1)

    def backpropagation(w):
        a, b, c, d = w[:hidden, None], w[hidden:2 * hidden, None], w[2 * hidden:-1, None], w[-1]
        z = np.tanh(a * x + b)
        error = 2 * ((c * z).sum(axis=0) + d - target) / x.size
        back = error * c * (1 - z**2)
        return np.concatenate([(back * x).sum(1), back.sum(1), (error * z).sum(1), [error.sum()]])

    def nudging(w):  # complex-step derivative, accurate to rounding error
        return loss(w + 1e-30j * np.eye(size)).imag / 1e-30

    start = np.random.default_rng(seed).normal(size=size)
    curves = []
    for gradient in (backpropagation, nudging):
        w, curve = start.copy(), [loss(start)]
        for _ in range(steps):
            w = w - learning_rate * gradient(w)
            curve.append(loss(w))
        curves.append(np.array(curve))
    return Result(np.arange(steps + 1), curves[0], "Training step", "Error (mean square)",
                  curves[1], float(curves[1][0]), 1e-6,
                  {"first_error": float(curves[0][0]), "final_error": float(curves[0][-1])},
                  check="gradients found by nudging every weight")


@solver(
    "ai_growth_scenario", "what if",
    "Thought experiment, not a prediction: capability that improves itself at rate "
    "k x capability^power. Power below 1 slows down, 1 is exponential, above 1 runs away. "
    "Nobody knows the true power or rate, or whether this form is right.",
    rate=Param(0.3, "1/year", 1e-3, 10),
    power=Param(1.0, "", 0, 2),
    time=Param(10.0, "years", 0.1, 100),
)
def ai_growth_scenario(rate, power, time) -> Result:
    if power > 1 and rate * (power - 1) * time > 0.99:
        raise ValueError(f"these settings run away to infinity after "
                         f"{1 / (rate * (power - 1)):.1f} years; shorten the time")
    if rate * time > 100:
        raise ValueError("growth is too large to compute; lower the rate or the time")
    t = np.linspace(0, time, 301)
    # Solve for the logarithm, which stays a sensible size.
    sol = solve_ivp(lambda _, s: rate * np.exp((power - 1) * s), (0, time), [0], t_eval=t,
                    method="DOP853", rtol=1e-11, atol=1e-12)
    e = 1 - power
    # (1 + e k t)^(1/e), which becomes exp(k t) as e goes to 0.
    exact = np.exp(rate * t if abs(e) < 1e-9 else np.log1p(e * rate * t) / e)
    return Result(t, np.exp(sol.y[0]), "Time (years)", "Capability (today = 1)", exact,
                  float(exact[-1]), 1e-6, {"final_capability": float(exact[-1])},
                  check="the exact solution of this assumption")
