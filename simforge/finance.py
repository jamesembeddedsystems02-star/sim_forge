"""Market risk analysis. It measures risk; it does not predict prices or give advice."""
from __future__ import annotations

import numpy as np
from scipy.special import ndtr

from .core import Param, Result, solver


@solver(
    "option_price", "finance",
    "Fair price of a call option from many random price paths, against the Black-Scholes "
    "formula. Assumes steady volatility and no jumps, which real markets break. Not advice.",
    price=Param(100.0, "", 0.01, 1e7),
    strike=Param(100.0, "", 0.01, 1e7),
    volatility=Param(20.0, "% per year", 0.1, 300),
    interest=Param(5.0, "% per year", -10, 50),
    years=Param(1.0, "", 0.003, 30),
    paths=Param(200000, "", 1000, 5000000, integer=True),
    seed=Param(1, "", 0, 1e9, integer=True),
)
def option_price(price, strike, volatility, interest, years, paths, seed) -> Result:
    sigma, rate = volatility / 100, interest / 100
    random = np.random.default_rng(seed).standard_normal(paths // 2)
    today = np.linspace(0.6, 1.4, 41) * price
    spread = sigma * np.sqrt(years)
    # Each random number is used with both signs, which halves the noise.
    ends = [np.exp((rate - sigma**2 / 2) * years + s * spread * random) for s in (1, -1)]
    y, noise = [], []
    for s in today:
        pay = np.exp(-rate * years) * sum(np.maximum(s * e - strike, 0) for e in ends) / 2
        y.append(pay.mean())
        noise.append(pay.std() / np.sqrt(len(pay)))
    d1 = (np.log(today / strike) + (rate + sigma**2 / 2) * years) / spread
    exact = today * ndtr(d1) - strike * np.exp(-rate * years) * ndtr(d1 - spread)
    y = np.array(y)
    # Random sampling, so the limit is five standard errors.
    return Result(today, y, "Price today", "Option value", exact, price,
                  float(5 * max(noise) / price + 1e-12),
                  {"option_value": float(y[20]), "black_scholes_value": float(exact[20]),
                   "chance_of_paying_out": float(ndtr(d1[20] - spread))})


def analyze_prices(prices, per_year: int = 252) -> dict:
    """Risk measures of a price history (one price per period, oldest first)."""
    p = np.asarray(prices, float)
    if p.ndim != 1 or len(p) < 30 or not (p > 0).all():
        raise ValueError("give at least 30 prices, all above zero, oldest first")
    change = p[1:] / p[:-1] - 1
    logs = np.diff(np.log(p))
    fall = 1 - p / np.maximum.accumulate(p)
    worst = np.quantile(change, 0.05)
    n = len(logs)
    centred = logs - logs.mean()
    echo = float((centred[1:] * centred[:-1]).sum() / max((centred**2).sum(), 1e-300))
    return {"periods": n,
            "volatility_percent_per_year": float(logs.std(ddof=1) * np.sqrt(per_year) * 100),
            "total_change_percent": float((p[-1] / p[0] - 1) * 100),
            "largest_fall_from_peak_percent": float(fall.max() * 100),
            "bad_period_loss_percent_(1_in_20)": float(-worst * 100),
            "average_loss_beyond_that_percent": float(-change[change <= worst].mean() * 100),
            "link_between_one_period_and_the_next": echo,
            "link_is_distinguishable_from_chance": bool(abs(echo) > 1.96 / np.sqrt(n))}
