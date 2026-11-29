"""Shared constants. Cutoff and windows are fixed so every contender sees identical data."""
import os
from datetime import date
from pathlib import Path

PROJECT = os.environ.get("GCP_PROJECT", "your-gcp-project-id")   # export GCP_PROJECT=<your project id> before running
DATASET = "bakeoff_features"

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results"
CACHE_DIR = RESULTS_DIR / "cache"

CUTOFF = date(2026, 11, 27)          # last complete day in the snapshot
HORIZON = 28                          # forecast horizon (days)
SEASON = 7                            # weekly seasonality
INTERMITTENT_ZERO_SHARE = 0.30        # series with >30% zero days in training are "intermittent"

# Task B split (first-order date): train up to this date, test after it.
TASK_B_TRAIN_START = date(2022, 1, 1)
TASK_B_TRAIN_END = date(2026, 3, 31)
