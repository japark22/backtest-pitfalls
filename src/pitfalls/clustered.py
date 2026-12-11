"""Pitfall 6: pooling observations that share a date.

Events cluster: on one day many companies report, and on that day the market moves
for all of them, while the signal (say, the tone of the reports) also has a common
mood that day. Pooling every event into one rank correlation and using the textbook
standard error 1/sqrt(n-1) treats them as independent. Correlating within each date
and testing the mean across dates (Fama-MacBeth) does not. The signal is unrelated to
returns by construction: a 5% test should reject 5% of the time.
"""
from __future__ import annotations

import numpy as np

from .common import Result, rng

KEY, TITLE = "clustered", "Pooling events that share a date"
DATES, PER_DATE, MKT_VOL, IDIO_VOL, MOOD = 250, 20, 0.02, 0.03, 1.0
Z = 1.959963984540054


def _ranks(a: np.ndarray, axis: int = -1) -> np.ndarray:
    return np.argsort(np.argsort(a, axis=axis), axis=axis).astype(float)


def _corr(a: np.ndarray, b: np.ndarray, axis: int = -1) -> np.ndarray:
    a = a - a.mean(axis=axis, keepdims=True)
    b = b - b.mean(axis=axis, keepdims=True)
    return (a * b).sum(axis) / np.sqrt((a * a).sum(axis) * (b * b).sum(axis))


def one_panel(g: np.random.Generator):
    ret = g.normal(0, MKT_VOL, (DATES, 1)) + g.normal(0, IDIO_VOL, (DATES, PER_DATE))
    sig = g.normal(0, MOOD, (DATES, 1)) + g.normal(0, 1.0, (DATES, PER_DATE))
    n = ret.size
    rho = _corr(_ranks(sig.ravel()), _ranks(ret.ravel()))
    t_pooled = rho * np.sqrt(n - 1)
    ic = _corr(_ranks(sig), _ranks(ret))                  # one rank correlation per date
    t_bydate = ic.mean() / (ic.std(ddof=1) / np.sqrt(DATES))
    return float(t_pooled), float(t_bydate)


def run(n_trials: int = 1000, seed: int = 6) -> Result:
    g = rng(seed)
    t = np.array([one_panel(g) for _ in range(n_trials)])
    rej = (np.abs(t) > Z).mean(0)
    return Result(KEY, TITLE, "false-positive rate of a 5% test", float(rej[0]), float(rej[1]), 0.05,
                  "pooled rank correlation, 1/sqrt(n-1)", "by-date correlation, tested across dates",
                  n_trials, dict(dates=DATES, per_date=PER_DATE))
