"""The audit tools must flag the mistakes the experiments describe, and pass clean code."""
import numpy as np
import pandas as pd
import pytest

from pitfalls import audit, overlap, selection


def _prices(n=600, seed=0):
    r = np.random.default_rng(seed).normal(0, 0.01, n)
    return pd.DataFrame({"close": 100 * np.exp(np.cumsum(r))},
                        index=pd.bdate_range("2020-01-01", periods=n))


def test_future_leak_flags_the_classic_leaks_and_passes_clean_signals():
    p = _prices()
    clean = {
        "trailing average": lambda d: d["close"] / d["close"].rolling(20).mean() - 1,
        "expanding z-score": lambda d: (d["close"] - d["close"].expanding().mean()) / d["close"].expanding().std(),
        "lagged return": lambda d: d["close"].pct_change().shift(1),
    }
    leaky = {
        "full-sample z-score": lambda d: (d["close"] - d["close"].mean()) / d["close"].std(),
        "centred window": lambda d: d["close"].rolling(21, center=True).mean(),
        "backward fill": lambda d: d["close"].where(d.index.dayofweek == 4).bfill(),
        "next return as a feature": lambda d: d["close"].pct_change().shift(-1),
    }
    for name, f in clean.items():
        rep = audit.future_leak(f, p)
        assert not rep.leaks, name
    for name, f in leaky.items():
        rep = audit.future_leak(f, p)
        assert rep.leaks, name
        assert "LEAK" in rep.message
    arr = audit.future_leak(lambda x: x - x.mean(), np.arange(100.0))
    assert arr.leaks and isinstance(arr.first_leak_at, int)


def test_deflated_sharpe_on_a_user_style_search():
    g = np.random.default_rng(4)
    trials = g.normal(0, 0.01, (200, 1260))                    # 200 variants with no edge
    sharpes = trials.mean(1) / trials.std(1, ddof=1) * np.sqrt(252)
    best = trials[np.argmax(sharpes)]
    out = audit.deflated_sharpe(best, sharpes)
    assert out["sharpe_annual"] > 0.8 and out["psr_vs_zero"] > 0.95
    assert out["dsr"] < 0.95 and out["expected_max_from_luck_annual"] > 0.5
    with pytest.raises(ValueError):
        audit.deflated_sharpe([0.01] * 5, sharpes)


def test_overlap_t_matches_the_experiment():
    g = np.random.default_rng(5)
    t = overlap.one_sample(g)
    g = np.random.default_rng(5)
    e = g.normal(size=2520)
    x = np.empty(2520)
    x[0] = e[0] / np.sqrt(1 - 0.95 ** 2)
    for i in range(1, 2520):
        x[i] = 0.95 * x[i - 1] + e[i]
    r = g.normal(0, 0.01, 2520)
    c = np.concatenate([[0.0], np.cumsum(r)])
    fwd = c[21:] - c[1:-20]
    out = audit.overlap_t(x[:len(fwd)], fwd, 20)
    assert out["t_textbook"] == pytest.approx(t[0]) and out["t_newey_west"] == pytest.approx(t[1])
    assert out["n_non_overlapping"] == len(fwd[::20])


def test_ic_by_date_separates_pooled_from_by_date():
    g = np.random.default_rng(6)
    rows = []
    for d in range(120):
        mood, mkt = g.normal(), g.normal(0, 0.02)
        for _ in range(15):
            rows.append(dict(date=d, signal=mood + g.normal(), ret=mkt + 0.5 * mood * 0.02 + g.normal(0, 0.03)))
    out = audit.ic_by_date(pd.DataFrame(rows), "signal", "ret", "date")
    assert out["n_dates"] == 120 and abs(out["t_pooled_naive"]) > abs(out["t_by_date"])
