# backtest-pitfalls

[![tests](https://github.com/japark22/backtest-pitfalls/actions/workflows/tests.yml/badge.svg)](https://github.com/japark22/backtest-pitfalls/actions/workflows/tests.yml)
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/japark22/backtest-pitfalls/blob/main/examples/tour.ipynb)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)
[![MIT licence](https://img.shields.io/badge/licence-MIT-green)](LICENSE)

**How backtests lie, in eight experiments you can run.**

Each experiment builds a market where the right answer is known in advance (usually: nothing is predictable, so the true Sharpe ratio is zero), then backtests the same strategy twice, once with a common mistake and once without it. Whatever the first backtest reports above the truth was made by the mistake.

![Strategies with no edge, backtested two ways](results/figures/how_backtests_lie.png)

<!-- table:start -->
| # | Pitfall | What the naive backtest reports | What the honest one reports | Truth | Trials |
|---:|---|---|---|---|---:|
| 1 | [Trading on the bar that made the signal](#1-trading-on-the-bar-that-made-the-signal) | **+5.11** Sharpe (position applied to the same bar) | +0.00 (position applied to the next bar) | 0 | 200 |
| 2 | [Scaling with the whole sample](#2-scaling-with-the-whole-sample) | **+0.32** Sharpe (average over the whole history) | -0.02 (average up to the decision) | 0 | 200 |
| 3 | [Today's survivors as the universe](#3-todays-survivors-as-the-universe) | **+0.52** Sharpe (stocks listed at the end) | -0.04 (stocks listed on each day) | 0 | 40 |
| 4 | [Reporting the best of many backtests](#4-reporting-the-best-of-many-backtests) | **+1.15** Sharpe (best rule, in sample) | +0.03 (same rule, next five years) | 0 | 100 |
| 5 | [Overlapping returns, textbook t-statistics](#5-overlapping-returns-textbook-t-statistics) | **62.1%** false positives (daily overlapping, textbook errors) | 10.7% (Newey-West errors, 19 lags) | 5% | 1,000 |
| 6 | [Pooling events that share a date](#6-pooling-events-that-share-a-date) | **31.3%** false positives (pooled rank correlation, 1/sqrt(n-1)) | 5.5% (by-date correlation, tested across dates) | 5% | 1,000 |
| 7 | [Backtesting on prices that bounce](#7-backtesting-on-prices-that-bounce) | **+0.75** Sharpe (on closing trade prices) | +0.03 (on the value it could capture) | 0 | 200 |
| 8 | [A timestamp read in the wrong time zone](#8-a-timestamp-read-in-the-wrong-time-zone) | **+8.26** Sharpe (New York stamps parsed as UTC) | +0.01 (stamps in the right zone) | 0 | 200 |
<!-- table:end -->

Every number on this page is written by [`scripts/run_all.py`](scripts/run_all.py) from fixed random seeds, and CI fails if a rerun does not reproduce them.

## Why this exists

A backtest is usually the only evidence behind a trading idea, and the ways it can mislead are well known: lookahead, survivorship, data snooping. Knowing the names does not stop them. They hide in one missing `shift(1)`, in a scaler fitted before the data was split, in a universe file downloaded today, or in a timestamp without a time zone, and none of them raises an error. The backtest simply looks better than the strategy is.

What is rarely shown is how much better. Here each mistake is measured on a market where the true answer is fixed in advance, so the size of the error is visible: a rule with no edge at all reports a Sharpe ratio of 5 when it trades on its own signal bar, and a 5% test finds a non-existent effect 62% of the time when its return windows overlap.

The repository then turns that into something you can apply:

- **On your own code.** `pitfalls.audit` runs checks on a backtest you bring: whether a signal changes when only future data changes, whether the best of your variants beats what luck would give, and what your t-statistic is once overlapping windows and shared dates are accounted for.
- **With a coding agent.** [`skills/backtest-audit`](skills/backtest-audit/SKILL.md) is a review procedure an AI coding agent can follow: find where a backtest can lie, run the checks, and report each mistake as pass, fail or not checkable, with evidence and a fix. More and more backtests are written with such agents; this gives them a reviewer.
- **For learning.** Each experiment is one short module with a docstring that states the mistake and the market, which makes the set a compact, runnable syllabus for quant interviews and research courses.

## Check your own backtest

```bash
pip install "backtest-pitfalls[audit] @ git+https://github.com/japark22/backtest-pitfalls"
```

```python
from pitfalls import audit

# 1. Does my signal read the future? Rewrites everything after several cutoffs and
#    checks that the signal up to each cutoff does not move.
rep = audit.future_leak(lambda d: (d["close"] - d["close"].mean()) / d["close"].std(), prices)
print(rep.message)        # "LEAK: the signal at or before a cutoff changed ..." (the full-sample
                          # mean and std are computed with prices that come later)

# 2. Is my best variant better than luck, given how many I tried?
audit.deflated_sharpe(best_strategy_returns, sharpe_of_every_variant)["dsr"]   # below 0.95: not established

# 3. t-statistics that survive overlapping windows and events that share a date
audit.overlap_t(signal, forward_20d_returns, horizon=20)
audit.ic_by_date(events, "signal", "ret", "date")
```

`future_leak` catches full-sample statistics, centred windows, backward fills and labels shifted the wrong way; it cannot see a leak that lives outside the function you pass it, such as a universe file built today.

## Use it with a coding agent

[`skills/backtest-audit/SKILL.md`](skills/backtest-audit/SKILL.md) follows the SKILL.md format that several AI coding agents read. Copy the `skills/backtest-audit` folder into your agent's skills directory, or paste the file into its instructions, then ask it to audit a backtest. It returns one row per mistake with a verdict, the evidence (file and line, or the output of a check) and the fix.

## Run it

No install: [open the tour in Colab](https://colab.research.google.com/github/japark22/backtest-pitfalls/blob/main/examples/tour.ipynb).

```bash
git clone https://github.com/japark22/backtest-pitfalls && cd backtest-pitfalls
pip install -e ".[dev]"
python scripts/run_all.py     # all eight experiments, about ten seconds
pytest -q                      # each mistake must show, and each fix must land near the truth
```

```python
import pitfalls
from pitfalls import lookahead

r = lookahead.run(n_trials=200)
print(r.naive, r.honest)       # Sharpe with and without the mistake
```

---

## 1. Trading on the bar that made the signal

**The mistake.** A rule reads today's close (here: is the price above its 20-day average?) and the backtest applies the resulting position to today's return, the very move that produced the signal.

**The fix.** A position decided at the close of day *t* earns the return from *t* to *t+1*: `pos.shift(1) * returns`.

<!-- result-lookahead:start -->
**Result.** Naive: **+5.11**. Honest: +0.00. Truth: 0. Across 200 markets the naive Sharpe ranged from 4.83 to 5.42 (5th to 95th percentile); the honest one from -0.52 to +0.49.
<!-- result-lookahead:end -->

[`src/pitfalls/lookahead.py`](src/pitfalls/lookahead.py)

## 2. Scaling with the whole sample

**The mistake.** A feature is normalised with the mean and standard deviation of the whole history, the same leak as fitting a scaler on the full dataset before splitting it. Here a mean-reversion rule bets that the price returns to its average; the backtest computes that average over all ten years. Positions are correctly lagged, so the only leak is the average.

**The fix.** Statistics from data up to the decision only: an expanding or rolling window, or a scaler fitted on the training period.

<!-- result-fullsample:start -->
**Result.** Naive: **+0.32**. Honest: -0.02. Truth: 0. The naive Sharpe ranged from -0.06 to +0.75; the honest one from -0.59 to +0.55.
<!-- result-fullsample:end -->

[`src/pitfalls/fullsample.py`](src/pitfalls/fullsample.py)

## 3. Today's survivors as the universe

**The mistake.** The backtest takes today's index members and applies the list backwards. Every stock that was delisted along the way, usually after a collapse, is missing. Here 500 stocks have zero expected return and are delisted after losing 80%.

**The fix.** A point-in-time universe: on each date, the stocks listed on that date, with the losses of those later delisted.

<!-- result-survivorship:start -->
**Result.** Naive: **+0.52**. Honest: -0.04. Truth: 0. On average 48% of the 500 stocks were delisted within 10 years, and the naive universe never holds any of them.
<!-- result-survivorship:end -->

[`src/pitfalls/survivorship.py`](src/pitfalls/survivorship.py)

## 4. Reporting the best of many backtests

**The mistake.** Try a few hundred ordinary rules (moving averages, crossovers, momentum, each with several lookbacks), keep the best, report its Sharpe ratio. Every rule here is correctly lagged; the bias comes only from choosing.

**The fix.** Judge the winner on data it was not chosen on, and correct its significance for the number of rules tried. The deflated Sharpe ratio (Bailey and López de Prado, 2014) does the second; here it is computed with the number of rules tried as the number of trials, which is conservative because the rules are correlated.

<!-- result-selection:start -->
**Result.** Naive: **+1.15**. Honest: +0.03. Truth: 0. 238 rules per market. A plain test of the winner against zero declared it real in 92% of markets; the deflated Sharpe ratio did so in 0%.
<!-- result-selection:end -->

[`src/pitfalls/selection.py`](src/pitfalls/selection.py)

## 5. Overlapping returns, textbook t-statistics

**The mistake.** A persistent signal is regressed on the next 20 days' return, sampled every day. Consecutive windows share 19 days, so the errors are strongly autocorrelated and the textbook standard error is far too small. The signal here is unrelated to returns.

**The fix.** Newey-West (or Hansen-Hodrick) standard errors with at least *h - 1* lags, or non-overlapping windows. With a very persistent signal, even Newey-West is not enough, as the numbers show.

<!-- result-overlap:start -->
**Result.** Naive: **62.1%**. Honest: 10.7%. Truth: 5%. Newey-West errors still reject 10.7% of the time with a signal this persistent; sampling every 20th day so the windows do not overlap brings it to 5.1%.
<!-- result-overlap:end -->

[`src/pitfalls/overlap.py`](src/pitfalls/overlap.py)

## 6. Pooling events that share a date

**The mistake.** Events cluster on dates, and on each date the market moves for all of them while the signal shares a common mood. Pooling every event into one correlation and using 1/sqrt(n - 1) as its standard error treats them as independent.

**The fix.** Correlate within each date and test the average across dates (Fama-MacBeth), or cluster the standard errors by date.

<!-- result-clustered:start -->
**Result.** Naive: **31.3%**. Honest: 5.5%. Truth: 5%. 250 dates with 20 events each: the pooled test behaves as if it had 5,000 independent observations when the information is closer to 250.
<!-- result-clustered:end -->

In real data: in [an 8-K tone study](https://github.com/japark22/8-K-sentiment-Google-Trends-Signal-pipeline), the pooled estimator reported t = +2.19 on a sample where the by-date estimator gave t = +0.50.

[`src/pitfalls/clustered.py`](src/pitfalls/clustered.py)

## 7. Backtesting on prices that bounce

**The mistake.** Closing prices of an illiquid stock land on the bid or the ask. Those jumps reverse by construction (Roll, 1984), so a short-term reversal rule looks profitable on closing prices even when the value underneath is a random walk. Here the spread is 1% and daily volatility 2%.

**The fix.** Backtest on midpoints or on the prices you could actually trade at, and charge the spread.

<!-- result-bounce:start -->
**Result.** Naive: **+0.75**. Honest: +0.03. Truth: 0. Paying half the spread on every change of position turns it into -3.99.
<!-- result-bounce:end -->

[`src/pitfalls/bounce.py`](src/pitfalls/bounce.py)

## 8. A timestamp read in the wrong time zone

**The mistake.** News published after the close (16:05 to 20:00 New York) is stamped in New York time, but the backtest parses the stamps as UTC and converts them to New York, moving each one five hours earlier. A 17:30 release now looks like 12:30, inside the session, and the backtest buys at that day's close, before the market has seen the news.

**The fix.** Store and compare times with their zone attached, and check one known event by hand against its source.

<!-- result-timezone:start -->
**Result.** Naive: **+8.26**. Honest: +0.01. Truth: 0. 50% of trades were entered before the market saw the news. Reading UTC stamps as New York time (the safe direction) gives +0.01, the same as the correct handling.
<!-- result-timezone:end -->

In real data: SEC EDGAR's submissions JSON stamps a filing's acceptance time in UTC, while the filing's own index page shows Eastern time. One filing accepted at 16:16 Eastern appears as `21:16:23.000Z` in the JSON.

[`src/pitfalls/timezone.py`](src/pitfalls/timezone.py)

---

## Add a pitfall

Each pitfall is one module with a `run(n_trials, seed)` that returns a `Result` (naive, honest, truth), one test, and one README section. [CONTRIBUTING.md](CONTRIBUTING.md) has the checklist. Candidates not yet covered: dividend and split adjustment, fill prices at the signal bar's close, ignoring borrow costs on shorts, rebalancing on dates chosen after the fact.

## Layout

```
src/pitfalls/   one module per pitfall · audit.py (checks for your own backtest) · common.py (markets, statistics)
skills/         backtest-audit/SKILL.md: the review procedure for a coding agent
scripts/        run_all.py: runs everything, writes results/, the figure and the tables above
tests/          each mistake must show, each fix must land near the truth; the audit must flag leaks and pass clean code
examples/       tour.ipynb (the Colab notebook)
results/        summary.csv and the figure, both generated
```

## References

- Bailey, D. H. and López de Prado, M. (2014). The deflated Sharpe ratio: correcting for selection bias, backtest overfitting and non-normality. *Journal of Portfolio Management* 40(5).
- Brown, S. J., Goetzmann, W., Ibbotson, R. G. and Ross, S. A. (1992). Survivorship bias in performance studies. *Review of Financial Studies* 5(4).
- Fama, E. F. and MacBeth, J. D. (1973). Risk, return, and equilibrium: empirical tests. *Journal of Political Economy* 81(3).
- Harvey, C. R., Liu, Y. and Zhu, H. (2016). ... and the cross-section of expected returns. *Review of Financial Studies* 29(1).
- Newey, W. K. and West, K. D. (1987). A simple, positive semi-definite, heteroskedasticity and autocorrelation consistent covariance matrix. *Econometrica* 55(3).
- Petersen, M. A. (2009). Estimating standard errors in finance panel data sets. *Review of Financial Studies* 22(1).
- Roll, R. (1984). A simple implicit measure of the effective bid-ask spread in an efficient market. *Journal of Finance* 39(4).

MIT licence.
