# Adding a pitfall

A pitfall earns a place here if it can be shown on a synthetic market where the right answer is known, so the size of the error is measured rather than argued.

1. **One module** in `src/pitfalls/`, named after the mistake. At the top, a docstring that states the mistake, the market, and what the truth is. A function `run(n_trials=..., seed=...)` returns a `pitfalls.common.Result` with the naive number, the honest number and the truth. Use a fixed default seed that no other module uses.
2. **Add it** to `PITFALLS` in `src/pitfalls/__init__.py`.
3. **One test** in `tests/` showing that the naive number departs from the truth and the honest one does not, with few trials so the suite stays fast. If the mistake is a rule seeing the future, also test that the honest rule does not change when future data is rewritten.
4. **One README section** with the mistake, the fix, and empty `<!-- result-<key>:start -->` / `<!-- result-<key>:end -->` markers, plus a sentence for it in `detail_lines()` in `scripts/run_all.py`.
5. Run `python scripts/run_all.py` and commit the regenerated `results/` and README. CI runs `python scripts/run_all.py --check`, which fails if the committed numbers cannot be reproduced.

Keep the market as simple as the mistake allows. The point is that a reader can see why the number moves.
