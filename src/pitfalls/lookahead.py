"""Pitfall 1: trading on the bar that made the signal.

A moving-average rule looks at today's close and decides to be long or short. The
naive backtest applies that position to today's return, the very move that produced
the signal. The honest one applies it to tomorrow's return, the first one it could
have earned. The market is a pure random walk, so the true Sharpe ratio is zero.
"""
from __future__ import annotations

import numpy as np

from .common import Result, random_walk_returns, rng, sharpe

KEY, TITLE = "lookahead", "Trading on the bar that made the signal"
WINDOW, YEARS = 20, 10


def positions(logp: np.ndarray, window: int = WINDOW) -> np.ndarray:
    """+1 above the trailing moving average (which includes today), -1 below; 0 in warm-up."""
    c = np.cumsum(logp, axis=-1)
    ma = np.full_like(logp, np.nan)
    ma[..., window - 1] = c[..., window - 1] / window
    ma[..., window:] = (c[..., window:] - c[..., :-window]) / window
    pos = np.sign(logp - ma)
    return np.nan_to_num(pos)


def strategy_returns(r: np.ndarray, window: int = WINDOW) -> tuple[np.ndarray, np.ndarray]:
    """(naive, honest) daily strategy returns on returns r (paths x days)."""
    logp = np.cumsum(r, axis=-1)
    pos = positions(logp, window)
    naive = pos[..., 1:] * r[..., 1:]            # position from close t applied to the move into close t
    honest = pos[..., :-1] * r[..., 1:]          # position from close t-1 applied to the move into close t
    return naive[..., window:], honest[..., window:]


def run(n_trials: int = 200, seed: int = 1) -> Result:
    r = random_walk_returns(rng(seed), YEARS * 252, n_trials)
    naive, honest = strategy_returns(r)
    sn, sh = sharpe(naive), sharpe(honest)
    return Result(KEY, TITLE, "annualised Sharpe", float(sn.mean()), float(sh.mean()), 0.0,
                  "position applied to the same bar", "position applied to the next bar", n_trials,
                  dict(naive_p05=float(np.quantile(sn, .05)), naive_p95=float(np.quantile(sn, .95)),
                       honest_p05=float(np.quantile(sh, .05)), honest_p95=float(np.quantile(sh, .95)),
                       window=WINDOW, years=YEARS))
