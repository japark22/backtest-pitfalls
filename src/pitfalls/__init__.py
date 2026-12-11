"""How backtests lie: runnable experiments on synthetic markets where the answer is known."""
from . import audit, bounce, clustered, fullsample, lookahead, overlap, selection, survivorship, timezone
from .common import Result, sharpe

PITFALLS = [lookahead, fullsample, survivorship, selection, overlap, clustered, bounce, timezone]

__all__ = ["PITFALLS", "Result", "audit", "sharpe", "run_all"]
__version__ = "0.1.0"


def run_all(fast: bool = False) -> list:
    """Run every experiment with its fixed seed. `fast` uses fewer trials (for a quick look)."""
    out = []
    for m in PITFALLS:
        kw = {}
        if fast:
            kw["n_trials"] = max(10, m.run.__defaults__[0] // 10)
        out.append(m.run(**kw))
    return out
