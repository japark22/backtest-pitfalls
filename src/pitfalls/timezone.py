"""Pitfall 8: reading a timestamp in the wrong time zone.

Companies publish news either before the open (06:00-09:00 New York) or after the
close (16:05-20:00). The market prices it at the next open. A trader reads the news
and takes the first price after it was published, so the true edge is zero.

The data vendor stamps times in New York time; the naive backtest parses them as UTC
and converts to New York, which moves every stamp five hours earlier (winter). A
17:30 release now looks like 12:30, inside the session, so the backtest buys at that
day's close, before the market has seen the news. The opposite mistake (UTC read as
New York time) only makes news look later: it delays trades and leaks nothing. Real
SEC EDGAR timestamps are UTC in the submissions JSON and Eastern on the filing pages.
"""
from __future__ import annotations

import numpy as np

from .common import Result, rng, sharpe

KEY, TITLE = "timezone", "A timestamp read in the wrong time zone"
EVENTS, JUMP, NOISE, SHIFT_H = 2520, 0.03, 0.015, 5.0
OPEN, CLOSE = 9.5, 16.0


def simulate(g: np.random.Generator, n: int = EVENTS):
    """One event a day. Hours are New York time on the event's calendar day."""
    after_close = g.random(n) < 0.5
    hour = np.where(after_close, g.uniform(16 + 5 / 60, 20.0, n), g.uniform(6.0, 9.0, n))
    news = g.normal(size=n)                                  # readable from the release itself
    jump = JUMP * news                                       # priced at the next open
    intraday = g.normal(0, NOISE, n)                         # open to close on the reaction day
    return after_close, hour, news, jump, intraday


def trade_returns(after_close, hour_seen, news, jump, intraday):
    """Return of trading sign(news) at the first price after `hour_seen`, held to the reaction day's close.

    Seen during the session of the release day (or before an after-close release):
    entry at that day's close, before the jump. Otherwise: entry at the open of the
    reaction day, after the jump.
    """
    entry_before_jump = after_close & (hour_seen < CLOSE)
    move = np.where(entry_before_jump, jump + intraday, intraday)
    return np.sign(news) * move


def run(n_trials: int = 200, seed: int = 8) -> Result:
    g = rng(seed)
    sn, sh, ss, leaked = [], [], [], []
    for _ in range(n_trials):
        ac, hour, news, jump, intra = simulate(g)
        leaked.append(float((ac & (hour - SHIFT_H < CLOSE)).mean()))
        sn.append(sharpe(trade_returns(ac, hour - SHIFT_H, news, jump, intra)))   # ET read as UTC
        sh.append(sharpe(trade_returns(ac, hour, news, jump, intra)))             # correct
        ss.append(sharpe(trade_returns(ac, hour + SHIFT_H, news, jump, intra)))   # UTC read as ET
    sn, sh, ss = map(np.array, (sn, sh, ss))
    return Result(KEY, TITLE, "annualised Sharpe", float(sn.mean()), float(sh.mean()), 0.0,
                  "New York stamps parsed as UTC", "stamps in the right zone", n_trials,
                  dict(utc_read_as_new_york=float(ss.mean()), shift_hours=SHIFT_H, jump=JUMP,
                       share_of_trades_entered_before_the_news=float(np.mean(leaked))))
