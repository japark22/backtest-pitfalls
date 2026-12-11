"""Run every experiment, then write results/summary.csv, the figure and the README tables.

    python scripts/run_all.py            # rerun everything and rewrite the outputs
    python scripts/run_all.py --check    # rerun and fail if any number differs from results/summary.csv

Every number in the README comes from here. Nothing in the generated blocks is typed by hand.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pitfalls  # noqa: E402

SUMMARY = ROOT / "results" / "summary.csv"
FIGURE = ROOT / "results" / "figures" / "how_backtests_lie.png"
README = ROOT / "README.md"
FIELDS = ["key", "title", "metric", "naive", "honest", "truth", "naive_label", "honest_label", "n_trials", "detail"]
DECIMALS = 3


def rows(results) -> list[dict]:
    out = []
    for r in results:
        out.append(dict(key=r.key, title=r.title, metric=r.metric, naive=round(r.naive, DECIMALS),
                        honest=round(r.honest, DECIMALS), truth=r.truth, naive_label=r.naive_label,
                        honest_label=r.honest_label, n_trials=r.n_trials,
                        detail=json.dumps({k: (round(v, DECIMALS) if isinstance(v, float) else v)
                                           for k, v in r.detail.items()}, sort_keys=True)))
    return out


def write_summary(table: list[dict]) -> None:
    SUMMARY.parent.mkdir(parents=True, exist_ok=True)
    with open(SUMMARY, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(table)


def read_summary() -> list[dict]:
    with open(SUMMARY, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def figure(table: list[dict]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, ink2, grid, surface = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
    bad, good = "#eb6834", "#2a78d6"
    plt.rcParams.update({"figure.facecolor": surface, "axes.facecolor": surface, "savefig.facecolor": surface,
                         "axes.edgecolor": grid, "axes.labelcolor": ink2, "xtick.color": ink2,
                         "ytick.color": ink2, "axes.grid": True, "grid.color": grid, "grid.linewidth": 0.6,
                         "axes.spines.top": False, "axes.spines.right": False, "font.size": 9.5,
                         "axes.titlesize": 10.5, "axes.titleweight": "bold", "axes.titlecolor": ink,
                         "legend.frameon": False})
    sh = [r for r in table if r["metric"] == "annualised Sharpe"]
    fp = [r for r in table if r["metric"] != "annualised Sharpe"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.6), gridspec_kw={"width_ratios": [3, 1.25]})
    y = range(len(sh))[::-1]
    a1.barh([v + 0.2 for v in y], [float(r["naive"]) for r in sh], height=0.38, color=bad, label="Naive backtest")
    a1.barh([v - 0.2 for v in y], [float(r["honest"]) for r in sh], height=0.38, color=good, label="Honest backtest")
    for v, r in zip(y, sh):
        a1.text(float(r["naive"]) + 0.08, v + 0.2, f"{float(r['naive']):.2f}", va="center", fontsize=8.5, color=ink2)
        a1.text(max(float(r["honest"]), 0) + 0.08, v - 0.2, f"{float(r['honest']):+.2f}", va="center",
                fontsize=8.5, color=ink2)
    a1.set_yticks(list(y))
    a1.set_yticklabels([r["title"] for r in sh])
    a1.axvline(0, color=ink2, lw=1)
    a1.set_xlabel("Annualised Sharpe ratio (true value: 0 in every market)")
    a1.set_title("Strategies with no edge, backtested two ways", loc="left")
    a1.legend(loc="upper right")
    x = range(len(fp))
    a2.bar([v - 0.2 for v in x], [100 * float(r["naive"]) for r in fp], width=0.38, color=bad)
    a2.bar([v + 0.2 for v in x], [100 * float(r["honest"]) for r in fp], width=0.38, color=good)
    a2.axhline(5, color=ink2, lw=1, ls=":", label="Nominal 5%")
    a2.legend(loc="upper right", fontsize=8.5)
    for v, r in zip(x, fp):
        a2.text(v - 0.2, 100 * float(r["naive"]) + 1, f"{100 * float(r['naive']):.0f}%", ha="center",
                fontsize=8.5, color=ink2)
        a2.text(v + 0.2, 100 * float(r["honest"]) + 1, f"{100 * float(r['honest']):.0f}%", ha="center",
                fontsize=8.5, color=ink2)
    a2.set_xticks(list(x))
    a2.set_xticklabels([r["title"].replace(", ", ",\n").replace(" that ", "\nthat ") for r in fp], fontsize=8)
    a2.set_ylabel("How often a 5% test finds an effect that is not there")
    a2.set_title("Tests that cry wolf", loc="left")
    fig.tight_layout()
    FIGURE.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURE, dpi=150)
    plt.close(fig)


def fmt(r: dict, which: str) -> str:
    v = float(r[which])
    return f"{v:+.2f}" if r["metric"] == "annualised Sharpe" else f"{100 * v:.1f}%"


def table_md(table: list[dict]) -> str:
    L = ["| # | Pitfall | What the naive backtest reports | What the honest one reports | Truth | Trials |",
         "|---:|---|---|---|---|---:|"]
    for i, r in enumerate(table, 1):
        unit = "Sharpe" if r["metric"] == "annualised Sharpe" else "false positives"
        truth = "0" if r["metric"] == "annualised Sharpe" else "5%"
        L.append(f"| {i} | [{r['title']}](#{i}-{anchor(r['title'])}) | **{fmt(r, 'naive')}** {unit} "
                 f"({r['naive_label']}) | {fmt(r, 'honest')} ({r['honest_label']}) | {truth} | {int(r['n_trials']):,} |")
    return "\n".join(L)


def anchor(title: str) -> str:
    keep = "".join(c for c in title.lower() if c.isalnum() or c in " -")
    return keep.replace(" ", "-")


def detail_lines(table: list[dict]) -> dict:
    """One sentence of extra numbers per experiment, for the README sections."""
    d = {r["key"]: json.loads(r["detail"]) for r in table}
    by = {r["key"]: r for r in table}
    out = {
        "lookahead": f"Across {by['lookahead']['n_trials']} markets the naive Sharpe ranged from "
                     f"{d['lookahead']['naive_p05']:.2f} to {d['lookahead']['naive_p95']:.2f} (5th to 95th percentile); "
                     f"the honest one from {d['lookahead']['honest_p05']:+.2f} to {d['lookahead']['honest_p95']:+.2f}.",
        "fullsample": f"The naive Sharpe ranged from {d['fullsample']['naive_p05']:+.2f} to "
                      f"{d['fullsample']['naive_p95']:+.2f}; the honest one from {d['fullsample']['honest_p05']:+.2f} "
                      f"to {d['fullsample']['honest_p95']:+.2f}.",
        "survivorship": f"On average {100 * d['survivorship']['delisted_share']:.0f}% of the "
                        f"{d['survivorship']['n_stocks']} stocks were delisted within {d['survivorship']['years']} years, "
                        "and the naive universe never holds any of them.",
        "selection": f"{d['selection']['n_rules']} rules per market. A plain test of the winner against zero "
                     f"declared it real in {100 * d['selection']['share_declared_real_naive']:.0f}% of markets; "
                     f"the deflated Sharpe ratio did so in {100 * d['selection']['share_declared_real_deflated']:.0f}%.",
        "overlap": f"Newey-West errors still reject {100 * float(by['overlap']['honest']):.1f}% of the time with a "
                   f"signal this persistent; sampling every {d['overlap']['horizon']}th day so the windows do not "
                   f"overlap brings it to {100 * d['overlap']['non_overlapping']:.1f}%.",
        "clustered": f"{d['clustered']['dates']} dates with {d['clustered']['per_date']} events each: the pooled test "
                     f"behaves as if it had {d['clustered']['dates'] * d['clustered']['per_date']:,} independent "
                     f"observations when the information is closer to {d['clustered']['dates']}.",
        "bounce": f"Paying half the spread on every change of position turns it into "
                  f"{d['bounce']['after_paying_the_spread']:+.2f}.",
        "timezone": f"{100 * d['timezone']['share_of_trades_entered_before_the_news']:.0f}% of trades were entered "
                    f"before the market saw the news. Reading UTC stamps as New York time (the safe direction) gives "
                    f"{d['timezone']['utc_read_as_new_york']:+.2f}, the same as the correct handling.",
    }
    return out


def replace_block(text: str, name: str, body: str) -> str:
    start, end = f"<!-- {name}:start -->", f"<!-- {name}:end -->"
    a, b = text.find(start), text.find(end)
    if a < 0 or b < a:
        return text
    return text[:a] + start + "\n" + body.rstrip() + "\n" + text[b:]


def write_readme(table: list[dict]) -> None:
    if not README.exists():
        return
    text = README.read_text(encoding="utf-8")
    text = replace_block(text, "table", table_md(table))
    for key, line in detail_lines(table).items():
        r = next(x for x in table if x["key"] == key)
        body = (f"**Result.** Naive: **{fmt(r, 'naive')}**. Honest: {fmt(r, 'honest')}. "
                f"Truth: {'0' if r['metric'] == 'annualised Sharpe' else '5%'}. {line}")
        text = replace_block(text, f"result-{key}", body)
    README.write_text(text, encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="fail if a rerun does not reproduce results/summary.csv")
    a = ap.parse_args()
    table = rows(pitfalls.run_all())
    if a.check:
        old = read_summary()
        bad = [(n["key"], f) for o, n in zip(old, table) for f in ("naive", "honest")
               if abs(float(o[f]) - float(n[f])) > 10 ** -DECIMALS]
        if bad or len(old) != len(table):
            print(f"results do not reproduce: {bad}")
            return 1
        print(f"all {len(table)} experiments reproduce results/summary.csv")
        return 0
    write_summary(table)
    figure(table)
    write_readme(table)
    for r in table:
        print(f"{r['key']:13s} naive {fmt(r, 'naive'):>7}  honest {fmt(r, 'honest'):>7}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
