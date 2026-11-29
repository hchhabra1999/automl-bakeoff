"""Spend guard for phase 2: refuse any run whose estimated cost would push the phase past the cap.

Phase spend is the sum of est_cost_usd in the run ledger since PHASE_START. Estimates are conservative planning
figures, not billing data: the console is the source of truth (it lags by hours).
"""
import pandas as pd

from .ledger import LEDGER

PHASE_START = "2026-11-28T10:57:57"      # UTC, ISO format
CAP_USD = 275.0           # ledger-basis cap. History: INR 10,000 / $115 -> INR 12,500 / $143.7 (user, 2026-11-29, BigQuery ML at 1M rows)
                            # -> $160 (user chose the "minimum" Vertex trend option, clf 100k + fc 30 = $43.5; ledger was about $108)
                            # -> $225 (user asked for the 10k and 10-series Vertex cells too: 3 x $21.75 = $65.3; ledger was about $151)
                            # -> $275 (user approved BigQuery ML at 10M rows if the 3M probe looked safe; it did: list price about $34, expected
                            #    out-of-pocket $0 inside the 1 TB monthly free tier. The ledger prices BigQuery at list price, so it overstates.)
RESERVE_USD = 5.0           # always keep this much unspent


class BudgetError(RuntimeError):
    pass


def phase_spent_usd(ledger_path=LEDGER, since: str = PHASE_START) -> float:
    if not ledger_path.exists():
        return 0.0
    led = pd.read_csv(ledger_path)
    ts = pd.to_datetime(led["ts"], utc=True)
    return float(led.loc[ts >= pd.Timestamp(since, tz="UTC"), "est_cost_usd"].sum())


def require(estimate_usd: float, what: str, ledger_path=LEDGER, cap: float = CAP_USD) -> float:
    """Return the remaining budget after this run, or raise BudgetError."""
    spent = phase_spent_usd(ledger_path)
    remaining = cap - RESERVE_USD - spent - estimate_usd
    if remaining < 0:
        raise BudgetError(f"{what}: estimated ${estimate_usd:.2f} would exceed the phase cap "
                          f"(spent ${spent:.2f} of ${cap:.2f}, reserve ${RESERVE_USD:.2f})")
    return remaining
