"""Append-only ledger of contender runs: wall-clock time and estimated dollar cost."""
import csv
from datetime import UTC, datetime

from .config import RESULTS_DIR

LEDGER = RESULTS_DIR / "runs.csv"
FIELDS = ["ts", "contender", "task", "window", "wall_seconds", "est_cost_usd", "notes"]


def record(contender: str, task: str, window: str, wall_seconds: float, est_cost_usd: float,
           notes: str = "") -> None:
    RESULTS_DIR.mkdir(exist_ok=True)
    new = not LEDGER.exists()
    with LEDGER.open("a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        if new:
            w.writeheader()
        w.writerow({"ts": datetime.now(UTC).isoformat(timespec="seconds"),
                    "contender": contender, "task": task, "window": window,
                    "wall_seconds": round(wall_seconds, 1), "est_cost_usd": round(est_cost_usd, 4),
                    "notes": notes})
