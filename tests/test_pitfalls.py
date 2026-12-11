"""Each experiment must show the mistake, and the honest version must land near the truth.

The trial counts here are small so the suite runs in seconds; the thresholds leave room
for that noise. The full runs behind the README use the default trial counts.
"""
import numpy as np
import pytest

import pitfalls
from pitfalls import bounce, clustered, fullsample, lookahead, overlap, selection, survivorship, timezone
from pitfalls.common import newey_west_t, ols_t, sharpe


@pytest.mark.parametrize("mod,n", [(lookahead, 40), (fullsample, 60), (survivorship, 8), (selection, 20),
                                   (bounce, 40), (timezone, 40)])
def test_sharpe_pitfalls_inflate_and_the_fix_removes_it(mod, n):
    r = mod.run(n_trials=n)
    assert r.metric == "annualised Sharpe" and r.truth == 0.0
    assert r.naive > r.honest + 0.25
    assert abs(r.honest) < 0.3


@pytest.mark.parametrize("mod,n", [(overlap, 200), (clustered, 200)])
def test_inference_pitfalls_over_reject(mod, n):
    r = mod.run(n_trials=n)
    assert r.truth == 0.05
    assert r.naive > 0.2 and r.honest < 0.15


def test_honest_positions_do_not_change_when_the_future_does():
    g = np.random.default_rng(0)
    r = g.normal(0, 0.01, (1, 600))
    r2 = r.copy()
    r2[0, 400:] = g.normal(0, 0.01, 200)                       # rewrite the future
    p1 = lookahead.positions(np.cumsum(r, axis=-1))
    p2 = lookahead.positions(np.cumsum(r2, axis=-1))
    assert np.array_equal(p1[0, :400], p2[0, :400])           # a rule that only sees the past
    _, h1 = fullsample.strategy_returns(r, warmup=50)
    _, h2 = fullsample.strategy_returns(r2, warmup=50)
    assert np.array_equal(h1[0, :349], h2[0, :349])           # expanding mean: past unchanged
    n1, _ = fullsample.strategy_returns(r, warmup=50)
    n2, _ = fullsample.strategy_returns(r2, warmup=50)
    assert not np.array_equal(n1[0, :349], n2[0, :349])       # full-sample mean: the past moves


def test_survivorship_takes_the_delisting_loss_then_drops_the_stock():
    g = np.random.default_rng(1)
    simple, listed, survivor = survivorship.simulate(g, n=200, days=1500)
    level = np.cumprod(1 + simple, axis=1)
    for i in np.where(~survivor)[0][:20]:
        first = int(np.argmax(level[i] < survivorship.DELIST_AT))
        assert listed[i, first] and not listed[i, first + 1:].any()
    assert (~survivor).any()


def test_deflated_sharpe_is_stricter_than_the_plain_test():
    trials = np.random.default_rng(2).normal(0, 0.03, 200)
    best = float(trials.max())
    psr = selection.probabilistic_sharpe(best, 1000, 0.0, 3.0)
    dsr = selection.deflated_sharpe(best, trials, 1000, 0.0, 3.0)
    assert psr > 0.95 and dsr < psr


def test_timezone_rule():
    ac = np.array([True, True, False])
    news = np.array([1.0, -1.0, 1.0])
    jump = np.array([0.03, -0.03, 0.03])
    intra = np.zeros(3)
    right = timezone.trade_returns(ac, np.array([17.5, 18.0, 7.0]), news, jump, intra)
    wrong = timezone.trade_returns(ac, np.array([12.5, 13.0, 2.0]), news, jump, intra)
    assert np.allclose(right, 0) and np.allclose(wrong, [0.03, 0.03, 0.0])


def test_statistics():
    g = np.random.default_rng(3)
    x, y = g.normal(size=500), g.normal(size=500)
    assert abs(newey_west_t(x, y, 0) - ols_t(x, y)) < 0.05 * abs(ols_t(x, y)) + 0.05
    assert abs(sharpe(np.full(10, 0.01) + g.normal(0, 1e-9, 10))) > 100
    assert len(pitfalls.PITFALLS) == 8 and len(pitfalls.run_all(fast=True)) == 8
