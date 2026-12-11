"""Pitfall 2: scaling a feature with statistics of the whole sample.

A mean-reversion rule bets that the price returns to its average. The naive backtest
computes that average over the whole history, including prices that had not happened
yet (the same leak as fitting a scaler on the full dataset). The honest one uses only
the prices up to the decision. Positions are applied to the next bar in both, so the
only difference is where the average came from. Random walk: true Sharpe zero.
"""
from __future__ import annotations

import numpy as np

from .common import Result, random_walk_returns, rng, sharpe

KEY, TITLE = "fullsample", "Scaling with the whole sample"
WARMUP, YEARS = 252, 10


def strategy_returns(r: np.ndarray, warmup: int = WARMUP) -> tuple[np.ndarray, np.ndarray]:
    logp = np.cumsum(r, axis=-1)
    full_mean = logp.mean(axis=-1, keepdims=True)                     # uses the future
    n = np.arange(1, logp.shape[-1] + 1)
    expanding = np.cumsum(logp, axis=-1) / n                         # uses only the past
    naive_pos = -np.sign(logp - full_mean)
    honest_pos = -np.sign(logp - expanding)
    naive = naive_pos[..., :-1] * r[..., 1:]
    honest = honest_pos[..., :-1] * r[..., 1:]
    return naive[..., warmup:], honest[..., warmup:]


def run(n_trials: int = 200, seed: int = 2) -> Result:
    r = random_walk_returns(rng(seed), YEARS * 252, n_trials)
    naive, honest = strategy_returns(r)
    sn, sh = sharpe(naive), sharpe(honest)
    return Result(KEY, TITLE, "annualised Sharpe", float(sn.mean()), float(sh.mean()), 0.0,
                  "average over the whole history", "average up to the decision", n_trials,
                  dict(naive_p05=float(np.quantile(sn, .05)), naive_p95=float(np.quantile(sn, .95)),
                       honest_p05=float(np.quantile(sh, .05)), honest_p95=float(np.quantile(sh, .95)),
                       share_naive_above_1=float((sn > 1).mean()), years=YEARS))
