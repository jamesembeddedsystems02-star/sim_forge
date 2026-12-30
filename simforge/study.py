"""Issue analysis: sweeps, sensitivity, uncertainty and failure data, on all CPU cores."""
from __future__ import annotations

import itertools
import multiprocessing
import os
import threading
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import norm

from .core import SOLVERS, Param, Result, check_params, run, solver

THREAD_LIMITS = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")


def _follow_parent():
    """Make a pool process exit if the process that started it is killed."""
    parent = multiprocessing.parent_process()
    threading.Thread(target=lambda: (parent.join(), os._exit(1)), daemon=True).start()


def _one(job):
    name, params = job
    try:
        _, result = run(name, params)
        return {**result.summary, "passed": result.passed, "problem": ""}
    except (ValueError, RuntimeError) as exc:
        return {"passed": False, "problem": str(exc)}


def run_many(name: str, inputs: list[dict], cores: int | None = None) -> list[dict]:
    """Run a solver for many inputs. Uses every CPU core once that is worth it."""
    cores = cores or os.cpu_count() or 1
    jobs = [(name, p) for p in inputs]
    done, start = [], time.perf_counter()
    while len(done) < len(jobs) and (cores == 1 or time.perf_counter() - start < 1):
        done.append(_one(jobs[len(done)]))
    left = jobs[len(done):]
    if not left:
        return done
    # One maths thread for each process, so they do not compete.
    before = {k: os.environ.get(k) for k in THREAD_LIMITS}
    os.environ.update(dict.fromkeys(THREAD_LIMITS, "1"))
    pool = ProcessPoolExecutor(min(cores, len(left)), multiprocessing.get_context("spawn"),
                               initializer=_follow_parent)
    try:
        return done + list(pool.map(_one, left, chunksize=max(1, len(left) // (8 * cores))))
    finally:
        pool.shutdown(cancel_futures=True)
        for k, v in before.items():
            os.environ.pop(k) if v is None else os.environ.update({k: v})


def _check_output(name, output, row):
    if row["problem"]:
        raise ValueError(row["problem"])
    if output not in row:
        names = [k for k in row if k not in ("passed", "problem")]
        raise ValueError(f"{name} has no output {output!r}; choose from {names}")


def sweep(name: str, inputs: dict, cores: int | None = None) -> list[dict]:
    """Run every combination of the listed values, e.g. {"angle": [10, 20, 30]}."""
    lists = {k: np.atleast_1d(v).tolist() for k, v in inputs.items()}
    if np.prod([len(v) for v in lists.values()], dtype=float) > 100_000:
        raise ValueError("more than 100,000 combinations; use fewer values")
    combos = [dict(zip(lists, c)) for c in itertools.product(*lists.values())]
    for c in combos:
        check_params(SOLVERS[name], c)
    return [{**c, **r} for c, r in zip(combos, run_many(name, combos, cores))]


def sensitivity(name: str, output: str, inputs: dict | None = None, change: float = 0.05,
                cores: int | None = None) -> list[dict]:
    """Rank the inputs by how strongly they affect an output.

    Each input is moved down and up by the given fraction, one at a time. effect is the
    percentage change of the output for a 1% change of the input.
    """
    spec = SOLVERS[name]
    base = check_params(spec, inputs or {})
    centre = _one((name, base))
    _check_output(name, output, centre)
    if centre[output] == 0:
        raise ValueError(f"{output} is zero at this point, so percentages are undefined")
    names = [k for k, p in spec.params.items() if not p.integer and base[k] != 0]
    jobs, moves = [], []
    for k in names:
        p = spec.params[k]
        pair = [min(max(base[k] * (1 + s * change), p.low), p.high) for s in (-1, 1)]
        moves.append((pair[1] - pair[0]) / base[k])
        jobs += [{**base, k: v} for v in pair]
    rows = run_many(name, jobs, cores)
    found = []
    for i, k in enumerate(names):
        low, high = rows[2 * i], rows[2 * i + 1]
        problem = low["problem"] or high["problem"] or (
            "" if output in low and output in high else f"{output} not reached")
        effect = float("nan") if problem else (
            (high[output] - low[output]) / centre[output] / moves[i])
        found.append({"input": k, "effect": effect, "problem": problem})
    return sorted(found, key=lambda r: -np.nan_to_num(abs(r["effect"]), nan=-1))


def uncertainty(name: str, output: str, spread: dict, inputs: dict | None = None,
                limit: float | None = None, runs: int = 500, seed: int = 1,
                cores: int | None = None) -> dict:
    """Chance of trouble when inputs are not known exactly.

    spread gives the standard deviation of each uncertain input as a fraction, such as
    {"load": 0.1}. Returns the output's mean, spread, 5-95% range and the chance of being
    above the limit.
    """
    spec = SOLVERS[name]
    base = check_params(spec, inputs or {})
    if unknown := set(spread) - set(base):
        raise ValueError(f"unknown inputs {sorted(unknown)}")
    if not 10 <= runs <= 100_000:
        raise ValueError("runs must be between 10 and 100,000")
    _check_output(name, output, _one((name, base)))
    rng = np.random.default_rng(seed)
    draws = {k: base[k] * (1 + s * rng.standard_normal(runs)) for k, s in spread.items()}
    rows = run_many(name, [{**base, **{k: float(v[i]) for k, v in draws.items()}}
                           for i in range(runs)], cores)
    values = np.array([r[output] for r in rows if r["passed"] and output in r])
    if len(values) < runs / 2:
        raise ValueError("more than half of the runs could not be computed; reduce the spread")
    result = {"runs": len(values), "runs_not_computed": runs - len(values),
              "mean": float(values.mean()), "standard_deviation": float(values.std(ddof=1)),
              "5%": float(np.quantile(values, 0.05)), "95%": float(np.quantile(values, 0.95))}
    if limit is not None:
        k, n = int((values > limit).sum()), len(values)
        result["chance_above_limit"] = k / n
        # Wilson score interval: sensible even when no run fails.
        z = 1.96
        centre, half = (k + z**2 / 2) / (n + z**2), (
            z / (n + z**2) * np.sqrt(k * (n - k) / n + z**2 / 4))
        result["chance_95%_range"] = (max(0.0, float(centre - half)), float(centre + half))
    return result


# --- failure records ---

def failure_model(condition, failed):
    """Fit the chance of failure against a condition (logistic regression), two ways."""
    x, y = np.asarray(condition, float), np.asarray(failed, float)
    if x.shape != y.shape or x.ndim != 1 or len(x) < 5:
        raise ValueError("give at least five records, each with a condition and an outcome")
    if not np.isfinite(x).all() or not np.isin(y, (0, 1)).all():
        raise ValueError("conditions must be numbers and outcomes 0 (fine) or 1 (failed)")
    if y.min() == y.max() or x.min() == x.max():
        raise ValueError("the records need both failures and successes, at different conditions")
    if x[y == 1].max() <= x[y == 0].min() or x[y == 0].max() <= x[y == 1].min():
        raise ValueError("failures and successes do not overlap, so no finite model fits")
    middle, width = x.mean(), x.std()
    design = np.column_stack([np.ones_like(x), (x - middle) / width])
    w = np.zeros(2)
    for _ in range(100):  # Newton's method
        p = expit(design @ w)
        information = design.T @ (design * (p * (1 - p))[:, None])
        step = np.linalg.solve(information, design.T @ (y - p))
        w = w + step
        if np.abs(step).max() < 1e-12:
            break
    other = minimize(lambda b: np.logaddexp(0, design @ b).sum() - y @ (design @ b), [0, 0],
                     method="Nelder-Mead", options={"xatol": 1e-10, "fatol": 1e-13,
                                                    "maxiter": 5000}).x
    covariance = np.linalg.inv(information)

    def chance(at, coefficients=w):
        z = (np.asarray(at, float) - middle) / width
        return expit(coefficients[0] + coefficients[1] * z)

    def interval(at):  # 95% confidence
        d = np.array([1, (at - middle) / width])
        half = norm.ppf(0.975) * np.sqrt(d @ covariance @ d)
        return expit(d @ w - half), expit(d @ w + half)

    slope = w[1] / width
    return {"chance": chance, "second_chance": lambda at: chance(at, other),
            "interval": interval, "slope": slope, "intercept": w[0] - slope * middle,
            "p_value": 2 * norm.sf(abs(w[1]) / np.sqrt(covariance[1, 1]))}


def analyze_failures(condition, failed, at: float) -> dict:
    """What do past records say about the chance of failure at a new condition?"""
    model = failure_model(condition, failed)
    low, high = model["interval"](at)
    x = np.asarray(condition, float)
    return {"chance_of_failure": float(model["chance"](at)),
            "95%_range": (float(low), float(high)),
            "p_value_of_trend": float(model["p_value"]),
            "outside_past_experience": bool(at < x.min() or at > x.max()),
            "past_range": (float(x.min()), float(x.max()))}


# Launch temperature (F) of the 23 flights before Challenger with recovered boosters, and
# whether any booster joint O-ring showed heat damage. Dalal, Fowlkes and Hoadley (1989);
# UCI Machine Learning Repository, dataset 92 (CC BY 4.0).
ORING_TEMPERATURE = (66, 70, 69, 68, 67, 72, 73, 70, 57, 63, 70, 78, 67, 53, 67, 75, 70, 81,
                     76, 79, 75, 76, 58)
ORING_DAMAGE = (0, 1, 0, 0, 0, 0, 0, 0, 1, 1, 1, 0, 0, 1, 0, 0, 0, 0, 0, 0, 1, 0, 1)


@solver(
    "challenger_oring", "failure analysis",
    "Chance of O-ring heat damage against launch temperature, from the 23 Shuttle flights "
    "before Challenger. Damage is not the same as loss of the vehicle.",
    launch_temperature=Param(31.0, "F", 20, 90),
)
def challenger_oring(launch_temperature) -> Result:
    model = failure_model(ORING_TEMPERATURE, ORING_DAMAGE)
    low, high = model["interval"](launch_temperature)
    x = np.linspace(20, 90, 141)
    return Result(x, model["chance"](x), "Launch temperature (F)", "Chance of O-ring damage",
                  model["second_chance"](x), 1.0, 1e-6,
                  {"chance_of_damage": float(model["chance"](launch_temperature)),
                   "chance_low_95": float(low), "chance_high_95": float(high),
                   "coldest_earlier_launch_F": float(min(ORING_TEMPERATURE)),
                   "intercept": float(model["intercept"]), "slope": float(model["slope"])},
                  check="a second, unrelated fitting method")
