"""Pitfall 4: trying many rules and reporting the best.

On one random-walk market, a researcher tries a few hundred ordinary trading rules
(price against a moving average, moving-average crossovers, momentum, each with
several lookbacks), every one correctly lagged. The naive report is the best rule's
in-sample Sharpe ratio. The honest number is what that same rule earns on the next,
unseen five years. The deflated Sharpe ratio (Bailey and Lopez de Prado, 2014) is
then asked whether the winner would have been declared real.
"""
from __future__ import annotations

import math
from statistics import NormalDist

import numpy as np

from .common import Result, random_walk_returns, rng, sharpe

KEY, TITLE = "selection", "Reporting the best of many backtests"
LOOKBACKS = (5, 10, 15, 20, 30, 40, 50, 60, 80, 100, 120, 150, 200, 250)
YEARS_IN, YEARS_OUT = 5, 5
_N = NormalDist()
EULER = 0.5772156649015329


def _moving_average(logp, w):
    c = np.cumsum(logp)
    ma = np.full_like(logp, np.nan)
    ma[w - 1] = c[w - 1] / w
    ma[w:] = (c[w:] - c[:-w]) / w
    return ma


def rule_positions(logp: np.ndarray) -> np.ndarray:
    """Positions (rules x days) known at each close; applied to the next day's return."""
    mas = {w: _moving_average(logp, w) for w in LOOKBACKS}
    rules = []
    for w in LOOKBACKS:
        rules.append(np.sign(logp - mas[w]))                              # price vs its average
        mom = np.full_like(logp, np.nan)
        mom[w:] = logp[w:] - logp[:-w]
        rules.append(np.sign(mom))                                        # time-series momentum
    for i, f in enumerate(LOOKBACKS):
        for s in LOOKBACKS[i + 1:]:
            rules.append(np.sign(mas[f] - mas[s]))                        # crossover
    pos = np.array(rules)
    return np.nan_to_num(np.concatenate([pos, -pos]))                   # every rule and its reverse


def deflated_sharpe(sr: float, sr_trials: np.ndarray, n_obs: int, skew: float, kurt: float) -> float:
    """Probability that the selected per-period Sharpe `sr` beats the best expected by luck.

    sr and sr_trials are per-period (not annualised). kurt is ordinary kurtosis (3 for normal).
    The number of trials is taken as the number of rules tried, which overstates the number
    of independent trials when rules are correlated; the test is therefore conservative.
    """
    n = len(sr_trials)
    v = float(np.var(sr_trials, ddof=1))
    sr0 = math.sqrt(v) * ((1 - EULER) * _N.inv_cdf(1 - 1 / n) + EULER * _N.inv_cdf(1 - 1 / (n * math.e)))
    den = math.sqrt(max(1 - skew * sr + (kurt - 1) / 4 * sr ** 2, 1e-12))
    return _N.cdf((sr - sr0) * math.sqrt(n_obs - 1) / den)


def probabilistic_sharpe(sr: float, n_obs: int, skew: float, kurt: float) -> float:
    """Same test against zero, as if the winner had been the only rule tried."""
    den = math.sqrt(max(1 - skew * sr + (kurt - 1) / 4 * sr ** 2, 1e-12))
    return _N.cdf(sr * math.sqrt(n_obs - 1) / den)


def one_market(r: np.ndarray, warm: int = max(LOOKBACKS)) -> dict:
    logp = np.cumsum(r)
    pos = rule_positions(logp)
    strat = pos[:, :-1] * r[None, 1:]
    split = YEARS_IN * 252
    ins, out = strat[:, warm:split], strat[:, split:]
    s_in = sharpe(ins)
    best = int(np.nanargmax(s_in))
    x = ins[best]
    per = x.mean() / x.std(ddof=1)
    z = (x - x.mean()) / x.std(ddof=0)
    skew, kurt = float((z ** 3).mean()), float((z ** 4).mean())
    trials_per = s_in / np.sqrt(252)
    return dict(best_in=float(s_in[best]), best_out=float(sharpe(out[best])), n_rules=len(s_in),
                dsr=deflated_sharpe(per, trials_per[np.isfinite(trials_per)], len(x), skew, kurt),
                psr=probabilistic_sharpe(per, len(x), skew, kurt))


def run(n_trials: int = 100, seed: int = 4) -> Result:
    r = random_walk_returns(rng(seed), (YEARS_IN + YEARS_OUT) * 252, n_trials)
    rows = [one_market(r[i]) for i in range(n_trials)]
    bi = np.array([x["best_in"] for x in rows])
    bo = np.array([x["best_out"] for x in rows])
    dsr = np.array([x["dsr"] for x in rows])
    psr = np.array([x["psr"] for x in rows])
    return Result(KEY, TITLE, "annualised Sharpe", float(bi.mean()), float(bo.mean()), 0.0,
                  "best rule, in sample", "same rule, next five years", n_trials,
                  dict(n_rules=rows[0]["n_rules"], share_declared_real_naive=float((psr > 0.95).mean()),
                       share_declared_real_deflated=float((dsr > 0.95).mean()),
                       naive_p05=float(np.quantile(bi, .05)), naive_p95=float(np.quantile(bi, .95)),
                       honest_p05=float(np.quantile(bo, .05)), honest_p95=float(np.quantile(bo, .95))))
