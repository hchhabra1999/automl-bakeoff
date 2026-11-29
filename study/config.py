"""Shared constants for the phase-2 scaling study (NYC taxi data)."""
from pathlib import Path

from bakeoff.config import PROJECT, RESULTS_DIR

STUDY_DATASET = "bakeoff_study"
BUCKET = f"{PROJECT}-bakeoff"
GCS_PREFIX = f"gs://{BUCKET}/study"
DATA_DIR = RESULTS_DIR / "study" / "data"          # local parquet copies (gitignored with results/)
PRED_DIR = RESULTS_DIR / "study" / "preds"
SIZES = {"10k": 10_000, "100k": 100_000, "1m": 1_000_000, "10m": 10_000_000}
TEST_ROWS = 200_000

REG_CAT = ["pickup_location_id", "dropoff_location_id", "rate_code", "vendor_id"]
REG_NUM = ["hour", "dow", "month", "trip_distance", "passenger_count"]
REG_FEATURES = REG_NUM + REG_CAT                   # fare is excluded: it nearly encodes duration (leakage)
CLF_FEATURES = REG_FEATURES + ["fare_amount"]      # fare is known when the tip is decided
TARGET = {"reg": "duration_min", "clf": "low_tip"}
FEATURES = {"reg": REG_FEATURES, "clf": CLF_FEATURES}
CATEGORICAL = REG_CAT
ROOT = Path(__file__).resolve().parent.parent
