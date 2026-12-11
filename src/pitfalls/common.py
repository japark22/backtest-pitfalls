"""Shared pieces: synthetic markets whose answer is known, and the statistics used to judge them.

Every experiment in this package starts from a market where the truth is fixed by
construction (usually: nothing is predictable, so the true Sharpe ratio is zero).
The naive backtest and the honest backtest then run on the same data. Whatever the
naive one reports above the truth was manufactured by the mistake.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from statistics import NormalDist

import numpy as np

DAYS = 252
_N = NormalDist()


def rng(seed: int) -> np.random.Generator:
    return np.random.default_rng(seed)


def random_walk_returns(g: np.random.Generator, n_days: int, n_paths: int = 1,
                        vol: float = 0.01) -> np.ndarray:
    """i.i.d. normal daily log returns with zero mean: nothing in them is predictable."""
    return g.normal(0.0, vol, size=(n_paths, n_days))


def sharpe(r: np.ndarray, axis: int = -1) -> np.ndarray:
    """Annualised Sharpe ratio of daily returns (zero risk-free rate)."""
    r = np.asarray(r, float)
    sd = r.std(axis=axis, ddof=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(sd > 0, r.mean(axis=axis) / sd * np.sqrt(DAYS), np.nan)


def ols_t(x: np.ndarray, y: np.ndarray) -> float:
    """t statistic of the slope in y = a + b x with the textbook (i.i.d.) standard error."""
    x = x - x.mean()
    b = (x @ (y - y.mean())) / (x @ x)
    e = (y - y.mean()) - b * x
    s2 = (e @ e) / (len(y) - 2)
    return float(b / np.sqrt(s2 / (x @ x)))


def newey_west_t(x: np.ndarray, y: np.ndarray, lags: int) -> float:
    """t statistic of the slope with a Newey-West (Bartlett) standard error."""
    x = x - x.mean()
    b = (x @ (y - y.mean())) / (x @ x)
    u = x * ((y - y.mean()) - b * x)
    s = u @ u
    for j in range(1, lags + 1):
        s += 2.0 * (1.0 - j / (lags + 1.0)) * (u[j:] @ u[:-j])
    return float(b / (np.sqrt(max(s, 1e-300)) / (x @ x)))


def two_sided_p(t: float) -> float:
    return 2.0 * (1.0 - _N.cdf(abs(t)))


@dataclass
class Result:
    """What one experiment found. `naive` and `honest` are in the units named by `metric`."""
    key: str
    title: str
    metric: str                  # "annualised Sharpe" | "false-positive rate at 5%" | ...
    naive: float
    honest: float
    truth: float
    naive_label: str
    honest_label: str
    n_trials: int
    detail: dict = field(default_factory=dict)
