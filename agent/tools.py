"""Tools for the AutoML-ops agent. Read tools are free; anything that spends money needs confirmation.

Every tool returns plain JSON-serialisable data so the LLM (or a test) can consume it.
"""
from __future__ import annotations

import subprocess
import sys

import pandas as pd

from bakeoff.config import RESULTS_DIR, ROOT
from bakeoff.leaderboard import DISPLAY, REFERENCE

# Rough, documented per-run cost estimates (USD). Vertex AutoML is $21.25 per node-hour, minimum 1.
COST_ESTIMATE = {"bqml": {"A": 0.02, "B": 13.6}, "autogluon": {"A": 0.05, "B": 0.05},
                 "traditional_ml": {"A": 0.0, "B": 0.0}, "vertex_automl": {"A": 21.3, "B": 21.3}}
AUTO_RUN_LIMIT_USD = 1.0  # the agent may start a run itself only below this cost
LAUNCHERS = {("bqml", "A"): ["-m", "contenders.bqml", "task-a"],
             ("traditional_ml", "A"): ["-m", "contenders.traditional_ml", "task-a"],
             ("traditional_ml", "B"): ["-m", "contenders.traditional_ml", "task-b"],
             ("autogluon", "A"): ["-m", "contenders.autogluon_vm", "run"]}


def _task(task: str) -> str:
    t = task.strip().upper()
    if t not in ("A", "B"):
        raise ValueError("task must be 'A' (demand forecasting) or 'B' (repeat purchase)")
    return t


def get_leaderboard(task: str) -> list[dict]:
    """Ranked results for task 'A' (forecasting, metric WAPE, lower is better) or 'B' (repeat purchase,
    metric PR-AUC, higher is better), with 95% bootstrap intervals."""
    t = _task(task)
    df = pd.read_csv(RESULTS_DIR / f"leaderboard_{t.lower()}.csv")
    cols = (["model", "wape_regular", "wape_ci_lo", "wape_ci_hi", "coverage80"] if t == "A"
            else ["model", "pr_auc", "pr_auc_lo", "pr_auc_hi", "roc_auc", "lift_top10"])
    out = df[cols].copy()
    out["model"] = out["model"].map(lambda m: DISPLAY.get(m, m))
    out = out.round(4).astype(object)
    return out.where(out.notna(), None).to_dict("records")  # NaN is not valid JSON


def explain_winner(task: str) -> dict:
    """Which model leads, whether the lead over the strongest simple baseline is statistically clear,
    and the caveats a reader must know."""
    t = _task(task)
    if t == "A":
        df = pd.read_csv(RESULTS_DIR / "leaderboard_a.csv")
        best = df.iloc[0]
        clear = bool(best["delta_ci_hi"] < 0) if best["model"] != REFERENCE else False
        return {"leader": DISPLAY.get(best["model"], best["model"]), "wape": round(float(best["wape_regular"]), 4),
                "baseline": DISPLAY[REFERENCE], "difference_vs_baseline": round(float(best["delta_vs_ref"]), 4),
                "lead_is_statistically_clear": clear,
                "caveats": ["Backtests end on 2026-11-14: a one-off surge in the last two weeks of the data is excluded.",
                            "Data is synthetic; results show method, not real retail behaviour."]}
    df = pd.read_csv(RESULTS_DIR / "leaderboard_b.csv")
    best = df.iloc[0]
    runner = df.iloc[1]
    overlap = bool(runner["pr_auc_hi"] >= best["pr_auc_lo"])
    return {"leader": DISPLAY.get(best["model"], best["model"]), "pr_auc": round(float(best["pr_auc"]), 4),
            "runner_up": DISPLAY.get(runner["model"], runner["model"]),
            "intervals_overlap_with_runner_up": overlap,
            "caveats": ["Almost all signal is one feature (days_since_signup).",
                        "The repeat rate drifts from 5% to 21%, so calibration is unreliable; compare ranking metrics."]}


def check_drift() -> dict:
    """Latest feature-drift report: which features exceed the PSI alert threshold, per scenario."""
    df = pd.read_csv(RESULTS_DIR / "drift_report.csv")
    return {s: {"alerts": g[g["alert"]][["feature", "psi"]].round(3).to_dict("records"), "n_features": len(g)}
            for s, g in df.groupby("scenario")}


def estimate_cost(contender: str, task: str) -> dict:
    """Estimated USD cost to run one contender on one task."""
    t = _task(task)
    if contender not in COST_ESTIMATE:
        return {"error": f"unknown contender {contender!r}; choose from {sorted(COST_ESTIMATE)}"}
    return {"contender": contender, "task": t, "estimated_usd": COST_ESTIMATE[contender][t]}


def compare_costs() -> list[dict]:
    """Estimated USD cost of every contender for tasks A and B in one call (cheapest first), plus the
    measured cost where a run exists in the ledger."""
    ledger = RESULTS_DIR / "cost.csv"
    measured = {}
    if ledger.exists():
        df = pd.read_csv(ledger)
        measured = {(r.contender, r.task): round(float(r.est_cost_usd), 3) for r in df.itertuples()}
    rows = [{"contender": c, "task": t, "estimated_usd": v, "measured_usd": measured.get((c, t))}
            for c, per_task in COST_ESTIMATE.items() for t, v in per_task.items()]
    return sorted(rows, key=lambda r: (r["estimated_usd"], r["contender"]))


def launch_contender(contender: str, task: str, confirm: bool = False) -> dict:
    """Start a contender run. Without confirm=True this only reports the estimated cost. Runs above the
    auto-run limit are never started by the agent: it returns the command for a human to run."""
    t = _task(task)
    est = estimate_cost(contender, t)
    if "error" in est:
        return est
    cost = est["estimated_usd"]
    cmd = LAUNCHERS.get((contender, t))
    if cmd is None:
        return {**est, "started": False, "reason": "no automated launcher for this combination; run it manually"}
    if cost > AUTO_RUN_LIMIT_USD:
        return {**est, "started": False,
                "reason": f"estimated ${cost:.2f} exceeds the ${AUTO_RUN_LIMIT_USD:.2f} auto-run limit; "
                          f"a human must run: uv run python {' '.join(cmd)}"}
    if not confirm:
        return {**est, "started": False, "reason": "dry run: call again with confirm=True to start"}
    proc = subprocess.Popen([sys.executable, *cmd], cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return {**est, "started": True, "pid": proc.pid}


TOOLS = [get_leaderboard, explain_winner, check_drift, estimate_cost, compare_costs, launch_contender]
