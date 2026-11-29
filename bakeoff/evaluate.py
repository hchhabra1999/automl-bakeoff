"""One scorer for every Task A contender.

Contenders write forecasts to results/forecasts/<contender>__<window>.parquet with columns
  category, ds, yhat [, yhat_lo, yhat_hi]   (80% interval optional)
and this module turns them into the same per-series rows the baselines use.
"""
import numpy as np
import pandas as pd

from .config import INTERMITTENT_ZERO_SHARE, RESULTS_DIR, SEASON
from .metrics import bias, mase, wape, zero_share
from .windows import ALL_WINDOWS, Window

FORECAST_DIR = RESULTS_DIR / "forecasts"


def score_series(w: Window, cat: str, model: str, train: np.ndarray, actual: np.ndarray,
                 fc: np.ndarray, lo: np.ndarray | None = None, hi: np.ndarray | None = None) -> dict:
    zs = zero_share(train)
    cover = float(np.mean((actual >= lo) & (actual <= hi))) if lo is not None and hi is not None else np.nan
    return {
        "window": w.name, "category": cat, "model": model,
        "sum_actual": actual.sum(), "sum_fc": fc.sum(), "abs_err": abs(actual - fc).sum(),
        "sq_err": float(((actual - fc) ** 2).sum()), "n_obs": len(actual),
        "wape": wape(actual, fc), "mase": mase(actual, fc, train, SEASON),
        "bias": bias(actual, fc), "train_zero_share": zs,
        "intermittent": zs > INTERMITTENT_ZERO_SHARE, "coverage80": cover,
    }


def score_forecast_frame(wide: pd.DataFrame, frame: pd.DataFrame, model: str) -> pd.DataFrame:
    """frame columns: window, category, ds, yhat [, yhat_lo, yhat_hi]. Negative forecasts clip to 0."""
    rows = []
    has_interval = {"yhat_lo", "yhat_hi"} <= set(frame.columns)
    for w in ALL_WINDOWS:
        sub = frame[frame["window"] == w.name]
        if sub.empty:
            continue
        sub = sub.assign(ds=pd.to_datetime(sub["ds"]).dt.normalize())
        days = pd.date_range(w.test_start, w.test_end)
        train = wide.loc[: pd.Timestamp(w.origin)]
        test = wide.loc[days]
        for cat in wide.columns:
            s = sub[sub["category"] == cat].drop_duplicates("ds").set_index("ds").reindex(days)
            if s["yhat"].isna().any():
                raise ValueError(f"{model} {w.name} {cat}: missing forecast days")
            fc = s["yhat"].clip(lower=0).to_numpy(float)
            lo = s["yhat_lo"].clip(lower=0).to_numpy(float) if has_interval else None
            hi = s["yhat_hi"].clip(lower=0).to_numpy(float) if has_interval else None
            rows.append(score_series(w, cat, model, train[cat].to_numpy(), test[cat].to_numpy(), fc, lo, hi))
    return pd.DataFrame(rows)


def load_contender_forecasts(contender: str) -> pd.DataFrame:
    parts = sorted(FORECAST_DIR.glob(f"{contender}__*.parquet"))
    if not parts:
        return pd.DataFrame()
    frames = []
    for p in parts:
        df = pd.read_parquet(p)
        df["window"] = p.stem.split("__")[1]
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def save_forecasts(contender: str, window: str, frame: pd.DataFrame) -> None:
    FORECAST_DIR.mkdir(parents=True, exist_ok=True)
    cols = [c for c in ["category", "ds", "yhat", "yhat_lo", "yhat_hi"] if c in frame.columns]
    frame[cols].to_parquet(FORECAST_DIR / f"{contender}__{window}.parquet", index=False)
