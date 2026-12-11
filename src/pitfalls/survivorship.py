"""Pitfall 3: building the universe from today's survivors.

500 stocks with zero expected return. A stock is delisted when it loses 80% of its
starting price. The naive backtest takes the stocks still listed at the end (today's
index, applied backwards) and holds them equally weighted over the whole period. The
honest one holds, each day, the stocks listed on that day, including those that will
later be delisted, and takes their losses. True expected return, and Sharpe: zero.
"""
from __future__ import annotations

import numpy as np

from .common import Result, rng, sharpe

KEY, TITLE = "survivorship", "Today's survivors as the universe"
N_STOCKS, YEARS, IDIO_VOL, MKT_VOL, DELIST_AT = 500, 10, 0.025, 0.01, 0.2


def simulate(g: np.random.Generator, n: int = N_STOCKS, days: int = YEARS * 252):
    """Simple daily returns with mean zero, a delisting threshold, and who was listed when."""
    sig2 = IDIO_VOL ** 2 + MKT_VOL ** 2
    mkt = g.normal(0.0, MKT_VOL, size=days)
    logr = mkt[None, :] + g.normal(0.0, IDIO_VOL, size=(n, days)) - 0.5 * sig2   # E[exp(logr)] = 1
    simple = np.expm1(logr)
    level = np.exp(np.cumsum(logr, axis=1))
    dead = np.maximum.accumulate(level < DELIST_AT, axis=1)
    # listed on day t if not delisted before t (the delisting day's loss is still taken)
    listed = np.ones_like(dead)
    listed[:, 1:] = ~dead[:, :-1]
    return simple, listed, ~dead[:, -1]


def portfolio_returns(simple, listed, survivor):
    honest = (simple * listed).sum(0) / np.maximum(listed.sum(0), 1)
    naive = simple[survivor].mean(0)
    return naive, honest


def run(n_trials: int = 40, seed: int = 3) -> Result:
    g = rng(seed)
    sn, sh, share = [], [], []
    for _ in range(n_trials):
        simple, listed, survivor = simulate(g)
        naive, honest = portfolio_returns(simple, listed, survivor)
        sn.append(sharpe(naive))
        sh.append(sharpe(honest))
        share.append(1 - survivor.mean())
    sn, sh = np.array(sn), np.array(sh)
    return Result(KEY, TITLE, "annualised Sharpe", float(sn.mean()), float(sh.mean()), 0.0,
                  "stocks listed at the end", "stocks listed on each day", n_trials,
                  dict(delisted_share=float(np.mean(share)), naive_p05=float(np.quantile(sn, .05)),
                       naive_p95=float(np.quantile(sn, .95)), honest_p05=float(np.quantile(sh, .05)),
                       honest_p95=float(np.quantile(sh, .95)), n_stocks=N_STOCKS, years=YEARS))
