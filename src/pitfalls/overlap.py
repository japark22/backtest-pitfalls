"""Pitfall 5: overlapping returns with textbook standard errors.

A persistent signal (like a valuation ratio) is regressed on the next 20 days'
return, sampled every day. Consecutive 20-day windows share 19 days, so the
residuals are strongly autocorrelated and the textbook standard error is far too
small. The signal is independent of returns by construction: a 5% test should
reject 5% of the time.
"""
from __future__ import annotations

import numpy as np

from .common import Result, newey_west_t, ols_t, rng

KEY, TITLE = "overlap", "Overlapping returns, textbook t-statistics"
H, YEARS, PHI, ALPHA_Z = 20, 10, 0.95, 1.959963984540054


def one_sample(g: np.random.Generator, days: int = YEARS * 252, h: int = H, phi: float = PHI):
    e = g.normal(size=days)
    x = np.empty(days)
    x[0] = e[0] / np.sqrt(1 - phi ** 2)
    for t in range(1, days):
        x[t] = phi * x[t - 1] + e[t]
    r = g.normal(0.0, 0.01, size=days)
    c = np.concatenate([[0.0], np.cumsum(r)])
    fwd = c[h + 1:] - c[1:-h]                 # return over t+1 .. t+h, known at t+h
    xs = x[:len(fwd)]
    t_ols = ols_t(xs, fwd)
    t_nw = newey_west_t(xs, fwd, h - 1)
    t_non = ols_t(xs[::h], fwd[::h])
    return t_ols, t_nw, t_non


def run(n_trials: int = 1000, seed: int = 5) -> Result:
    g = rng(seed)
    t = np.array([one_sample(g) for _ in range(n_trials)])
    rej = (np.abs(t) > ALPHA_Z).mean(0)
    return Result(KEY, TITLE, "false-positive rate of a 5% test", float(rej[0]), float(rej[1]), 0.05,
                  "daily overlapping, textbook errors", "Newey-West errors, 19 lags", n_trials,
                  dict(non_overlapping=float(rej[2]), horizon=H, phi=PHI, years=YEARS))
