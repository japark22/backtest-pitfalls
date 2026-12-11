"""Checks to run on your own backtest. The experiments show how big each mistake is;
these functions look for the mistakes in code and results you bring.

    from pitfalls import audit

    audit.future_leak(make_signal, prices)          # does the signal change when the future does?
    audit.deflated_sharpe(best_returns, trial_sharpes)   # is the best of N trials better than luck?
    audit.overlap_t(signal, forward_returns, horizon)    # t-statistic that survives overlapping windows
    audit.ic_by_date(frame, "signal", "ret", "date")     # rank IC tested across dates, not pooled
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from statistics import NormalDist
from typing import Callable, Sequence

import numpy as np

from .common import DAYS, newey_west_t, ols_t
from .selection import EULER

_N = NormalDist()


# ------------------------------------------------------------------ lookahead
@dataclass
class LeakReport:
    leaks: bool
    checked_cutoffs: list
    first_leak_at: object
    max_abs_change: float
    message: str


def future_leak(make_signal: Callable, data, cutoffs: Sequence[int] | None = None, n_cutoffs: int = 5,
                seed: int = 0, atol: float = 1e-9) -> LeakReport:
    """Rewrite everything after a cutoff and check that the signal up to the cutoff is unchanged.

    `make_signal(data) -> signal` is your own function. `data` is a pandas DataFrame or
    Series indexed by time (or a NumPy array with time on axis 0); the signal must come
    back aligned to the same time index. For each cutoff the rows after it are rewritten
    twice: shuffled (same values, new order) and resampled with replacement (new mean and
    spread). A signal that only uses the past cannot move at or before the cutoff. If it
    does, it is reading the future: a full-sample mean or scaler, a centred window, a
    backward fill, or a label shifted the wrong way.
    """
    try:
        import pandas as pd
        frames = (pd.DataFrame, pd.Series)
    except ImportError:                     # NumPy input works without pandas
        frames = ()

    g = np.random.default_rng(seed)
    n = len(data)
    if cutoffs is None:
        cutoffs = sorted({int(n * q) for q in np.linspace(0.3, 0.9, n_cutoffs)})
    base = np.asarray(_values(make_signal(data)), dtype=float)
    worst, first = 0.0, None
    for c in cutoffs:
        tail = n - c - 1
        for rows in (c + 1 + g.permutation(tail), c + 1 + g.integers(0, tail, tail)):
            if frames and isinstance(data, frames):
                altered = data.copy()
                altered.iloc[c + 1:] = data.iloc[rows].to_numpy()
            else:
                altered = np.array(data, copy=True)
                altered[c + 1:] = np.asarray(data)[rows]
            sig = np.asarray(_values(make_signal(altered)), dtype=float)
            a, b = base[: c + 1], sig[: c + 1]
            nan_mismatch = np.isnan(a) != np.isnan(b)
            both = ~np.isnan(a) & ~np.isnan(b)
            gap = np.zeros(len(a))
            gap[both] = np.abs(a[both] - b[both])
            gap[nan_mismatch] = np.inf
            if gap.max(initial=0.0) > atol and first is None:
                i = int(np.argmax(gap > atol))
                first = data.index[i] if hasattr(data, "index") else i
            worst = max(worst, float(gap.max(initial=0.0)))
    leaks = worst > atol
    size = "a value appeared or vanished" if np.isinf(worst) else f"by up to {worst:.3g}"
    msg = (f"LEAK: the signal at or before a cutoff changed ({size}) when only later data changed; "
           f"first affected point: {first}" if leaks else
           f"no leak found at {len(cutoffs)} cutoffs: the signal up to each cutoff ignored later data")
    return LeakReport(leaks, list(cutoffs), first, worst, msg)


def _values(x):
    return x.to_numpy() if hasattr(x, "to_numpy") else x


# ------------------------------------------------------------------ selection
def deflated_sharpe(returns: Sequence[float], trial_sharpes: Sequence[float], periods_per_year: int = DAYS) -> dict:
    """Deflated Sharpe ratio (Bailey and Lopez de Prado, 2014) for the strategy you picked.

    `returns`: the chosen strategy's per-period returns. `trial_sharpes`: the annualised
    Sharpe ratios of every variant you tried, including the chosen one. Returns the
    probability that the chosen Sharpe ratio beats the best one expected from luck
    alone. Treat anything below 0.95 as not established.
    """
    r = np.asarray(returns, float)
    r = r[np.isfinite(r)]
    tr = np.asarray(trial_sharpes, float) / math.sqrt(periods_per_year)
    tr = tr[np.isfinite(tr)]
    if len(r) < 10 or len(tr) < 2:
        raise ValueError("need at least 10 returns and 2 trials")
    sr = r.mean() / r.std(ddof=1)
    z = (r - r.mean()) / r.std(ddof=0)
    skew, kurt = float((z ** 3).mean()), float((z ** 4).mean())
    n = len(tr)
    sr0 = math.sqrt(float(np.var(tr, ddof=1))) * ((1 - EULER) * _N.inv_cdf(1 - 1 / n)
                                                  + EULER * _N.inv_cdf(1 - 1 / (n * math.e)))
    den = math.sqrt(max(1 - skew * sr + (kurt - 1) / 4 * sr ** 2, 1e-12))
    return {"sharpe_annual": sr * math.sqrt(periods_per_year), "expected_max_from_luck_annual":
            sr0 * math.sqrt(periods_per_year), "dsr": _N.cdf((sr - sr0) * math.sqrt(len(r) - 1) / den),
            "psr_vs_zero": _N.cdf(sr * math.sqrt(len(r) - 1) / den), "n_trials": n, "n_obs": len(r)}


# ------------------------------------------------------------------ inference
def overlap_t(signal: Sequence[float], forward_returns: Sequence[float], horizon: int) -> dict:
    """Slope t-statistics of forward returns on a signal, when the return windows overlap.

    Reports the textbook t (wrong when windows overlap), a Newey-West t with horizon - 1
    lags, and the t from non-overlapping windows only. Rows with a missing value are
    dropped first. With a persistent signal, prefer the non-overlapping number.
    """
    x, y = np.asarray(signal, float), np.asarray(forward_returns, float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if len(x) < 3 * horizon:
        raise ValueError("too few observations for this horizon")
    return {"t_textbook": ols_t(x, y), "t_newey_west": newey_west_t(x, y, max(horizon - 1, 0)),
            "t_non_overlapping": ols_t(x[::horizon], y[::horizon]), "n": len(x),
            "n_non_overlapping": len(x[::horizon])}


def ic_by_date(frame, signal: str, ret: str, date: str, min_names: int = 5) -> dict:
    """Rank IC within each date, then its mean and t across dates (Fama-MacBeth style).

    Also returns the pooled rank IC with its naive t, to show how far apart they are.
    """
    import pandas as pd

    d = frame[[signal, ret, date]].dropna()
    ics = []
    for _, g in d.groupby(date):
        if len(g) >= min_names and g[signal].nunique() > 1 and g[ret].nunique() > 1:
            ics.append(g[signal].rank().corr(g[ret].rank()))
    ics = np.asarray(ics, float)
    pooled = d[signal].rank().corr(d[ret].rank())
    out = {"ic_by_date": float(ics.mean()) if len(ics) else float("nan"), "n_dates": int(len(ics)),
           "ic_pooled": float(pooled), "t_pooled_naive": float(pooled * math.sqrt(len(d) - 1)), "n_obs": int(len(d))}
    out["t_by_date"] = (float(ics.mean() / (ics.std(ddof=1) / math.sqrt(len(ics)))) if len(ics) > 2
                        else float("nan"))
    return out
