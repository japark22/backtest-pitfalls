"""Pitfall 7: backtesting on traded prices that bounce between bid and ask.

The true value of a small, illiquid stock follows a random walk. Each day's closing
trade lands on the bid or the ask at random, half a 1% spread away from the value.
A short-term reversal rule (buy after a down close, sell after an up close),
correctly lagged, looks profitable on those closing prices because the bounce
reverses by construction (Roll, 1984). Measured on the value it could actually
capture, it earns nothing; paying the spread to trade, it loses.
"""
from __future__ import annotations

import numpy as np

from .common import Result, rng, sharpe

KEY, TITLE = "bounce", "Backtesting on prices that bounce"
YEARS, VOL, SPREAD = 10, 0.02, 0.01


def strategy_returns(g: np.random.Generator, n_paths: int, days: int = YEARS * 252):
    mid = np.cumsum(g.normal(0, VOL, (n_paths, days)), axis=1)           # log value
    side = g.choice([-1.0, 1.0], size=(n_paths, days))                    # closing trade at bid or ask
    trade = mid + side * SPREAD / 2
    rt, rm = np.diff(trade, axis=1), np.diff(mid, axis=1)
    pos = -np.sign(rt)                                                    # reversal, known at the close
    naive = pos[:, :-1] * rt[:, 1:]
    on_value = pos[:, :-1] * rm[:, 1:]
    turnover = np.abs(np.diff(pos[:, :-1], axis=1, prepend=0.0))
    executable = on_value - turnover * SPREAD / 2
    return naive, on_value, executable


def run(n_trials: int = 200, seed: int = 7) -> Result:
    naive, on_value, executable = strategy_returns(rng(seed), n_trials)
    sn, sv, se = sharpe(naive), sharpe(on_value), sharpe(executable)
    return Result(KEY, TITLE, "annualised Sharpe", float(sn.mean()), float(sv.mean()), 0.0,
                  "on closing trade prices", "on the value it could capture", n_trials,
                  dict(after_paying_the_spread=float(se.mean()), spread=SPREAD, vol=VOL,
                       naive_p05=float(np.quantile(sn, .05)), naive_p95=float(np.quantile(sn, .95))))
