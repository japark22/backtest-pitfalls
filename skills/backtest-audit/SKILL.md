---
name: backtest-audit
description: Review a trading backtest for the eight mistakes that most often fake a result (lookahead, full-sample scaling, survivorship, selection, overlapping returns, pooled clustered events, bid-ask bounce, time zones), run the checks that can be run, and report each as pass, fail or not checkable with evidence and a fix. Use when someone asks whether a backtest, a strategy result or a research notebook can be trusted.
---

# Backtest audit

You are reviewing someone's backtest. Your job is to find what would make its result look better than it is, show the evidence, and say how to fix it. Do not praise or summarise the strategy; audit it.

The reference for each mistake, with a measured example of how much it inflates a result, is https://github.com/japark22/backtest-pitfalls. The checks below use its `pitfalls.audit` module (`pip install "backtest-pitfalls[audit] @ git+https://github.com/japark22/backtest-pitfalls"`).

## 1. Find the four places a backtest can lie

Read the code and locate, with file and line:

1. **Signal construction**: every feature, the window it uses, and any normalisation.
2. **Timing**: when a signal is known, when the position is taken, which return it earns, and how event timestamps are parsed.
3. **Universe**: how the list of instruments is chosen, and on what date.
4. **Evaluation**: which statistic is reported, on which sample, after how many variants were tried, and how its standard error is computed.

If one of these cannot be found, say so; it becomes "not checkable".

## 2. Check each mistake

| # | Mistake | What to look for | How to check |
|---|---|---|---|
| 1 | Trading on the bar that made the signal | Position from bar *t* multiplied by the return *into* bar *t*; missing `shift(1)`; fills at the close that produced the signal | Read the alignment. Run `audit.future_leak` on the signal function. |
| 2 | Scaling with the whole sample | `.mean()`, `.std()`, `fit()` on the full history; scalers fitted before the train/test split; `center=True`; `bfill` | `audit.future_leak(make_signal, data)` flags all of these. |
| 3 | Survivorship | Universe taken from a current index list or a current file of tickers; delisted names absent | Ask for the universe's as-of dates. Current membership applied backwards is a fail unless disclosed and bounded. |
| 4 | Reporting the best of many | Parameter grids, many variants, repeated reruns; only the winner reported | Collect the Sharpe ratio of every variant tried and run `audit.deflated_sharpe(best_returns, all_sharpes)`. Below 0.95 is not established. Also ask for an untouched holdout. |
| 5 | Overlapping returns | *h*-day forward returns sampled daily, with OLS or 1/sqrt(n) standard errors | `audit.overlap_t(signal, fwd_returns, h)`; prefer the non-overlapping t for a persistent signal. |
| 6 | Pooled events that share a date | One correlation or regression over all events, with events clustered on dates | `audit.ic_by_date(df, signal, ret, date)`; report the by-date t, or cluster by date. |
| 7 | Bid-ask bounce | Short-horizon reversal on last-trade or closing prices of illiquid instruments; no spread charged | Re-run on midpoints or with half the spread charged per trade. |
| 8 | Time zones | Naive timestamps; UTC and exchange time mixed; events after the close treated as same-day | Check one known event by hand against its source. SEC EDGAR's submissions JSON is UTC; its filing pages show Eastern time. |

Run every check that can be run on the code and data you have. Do not run code that places orders or contacts a broker.

## 3. Report

One table, one row per mistake:

| # | Mistake | Verdict | Evidence | Fix |
|---|---|---|---|---|

- **Verdict** is `pass`, `fail` or `not checkable`. "Not checkable" names what is missing.
- **Evidence** is a file and line, or the output of a check (quote the numbers).
- **Fix** is the specific change, as code where possible.

Then, in at most three sentences: which failures change the conclusion, and what the result would need to show after the fixes to be believed. Do not estimate the corrected result unless you have rerun it.
