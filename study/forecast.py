"""Forecasting at scale: daily NYC taxi pickups per zone (real data), nested subsets of 10 / 30 / 95 series.

Backtest: three 28-day windows that end before Thanksgiving 2019 (holiday handling is not uniform across tools).
Local contenders here: baselines and the hand-built pooled gradient-boosting model (reused from phase 1).

    uv run python -m study.forecast fit --size 30 [--contender traditional]
    uv run python -m study.forecast score
"""
import argparse
import json
import resource
import time
from datetime import date

import numpy as np
import pandas as pd
from google.cloud import bigquery

from bakeoff.baselines import BASELINES
from bakeoff.config import HORIZON, PROJECT, RESULTS_DIR
from bakeoff.evaluate import score_series
from bakeoff.windows import Window
from contenders.traditional_ml import forecast_window

from .config import STUDY_DATASET

SERIES_SIZES = {"10": 10, "30": 30, "95": 95}
WINDOWS = [Window("W1", date(2019, 9, 5)), Window("W2", date(2019, 10, 3)), Window("W3", date(2019, 10, 31))]
OUT = RESULTS_DIR / "study" / "forecasts"
CACHE = RESULTS_DIR / "study" / "taxi_daily.parquet"


def load_daily() -> pd.DataFrame:
    """Long table (ds, category, units); category = taxi zone id."""
    if CACHE.exists():
        return pd.read_parquet(CACHE)
    df = bigquery.Client(project=PROJECT).query(
        f"SELECT ds, zone AS category, units FROM `{PROJECT}.{STUDY_DATASET}.taxi_daily`").to_dataframe()
    df["ds"], df["units"] = pd.to_datetime(df["ds"]), df["units"].astype("int64")
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(CACHE, index=False)
    return df


def zone_subset(zones: list[str], k: int) -> list[str]:
    """Nested subsets: a fixed shuffle (seed 0) of the zone ids, first k."""
    order = np.random.default_rng(0).permutation(sorted(zones))
    return sorted(order[:k].tolist())


def wide(size: str) -> pd.DataFrame:
    df = load_daily()
    keep = set(zone_subset(df["category"].unique().tolist(), SERIES_SIZES[size]))
    return df[df["category"].isin(keep)].pivot(index="ds", columns="category", values="units").sort_index()


def fit(size: str, contender: str) -> dict:
    w = wide(size)
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    for win in WINDOWS:
        L = w.index.get_loc(pd.Timestamp(win.origin))
        hist = w.to_numpy(float)[: L + 1]
        days = pd.date_range(win.test_start, win.test_end)
        if contender == "traditional":
            yhat, _ = forecast_window(hist, w.index[0])
        else:
            fn = BASELINES[contender]
            yhat = np.column_stack([fn(hist[:, j], HORIZON) for j in range(hist.shape[1])])
        frame = pd.DataFrame({"category": np.tile(w.columns, HORIZON), "ds": np.repeat(days, w.shape[1]),
                              "yhat": yhat.reshape(-1)})
        (OUT / size).mkdir(exist_ok=True)
        frame.to_parquet(OUT / size / f"{contender}__{win.name}.parquet", index=False)
    meta = {"contender": contender, "size": size, "n_series": w.shape[1], "seconds": time.time() - t0,
            "peak_rss_gb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9, "cost_usd": 0.0}
    (OUT / size / f"{contender}.json").write_text(json.dumps(meta))
    return meta


def score_all() -> pd.DataFrame:
    """Per-series rows for every saved forecast (same scorer as phase 1)."""
    rows = []
    for size in SERIES_SIZES:
        w = wide(size)
        for p in sorted((OUT / size).glob("*__W*.parquet")) if (OUT / size).exists() else []:
            contender, win_name = p.stem.split("__")
            win = next(x for x in WINDOWS if x.name == win_name)
            f = pd.read_parquet(p).assign(ds=lambda d: pd.to_datetime(d["ds"]))
            days = pd.date_range(win.test_start, win.test_end)
            train = w.loc[: pd.Timestamp(win.origin)]
            test = w.loc[days]
            for cat in w.columns:
                s = f[f["category"] == cat].drop_duplicates("ds").set_index("ds").reindex(days)["yhat"].clip(lower=0)
                r = score_series(win, cat, contender, train[cat].to_numpy(), test[cat].to_numpy(), s.to_numpy(float))
                r["size"] = size
                rows.append(r)
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["fit", "score"])
    ap.add_argument("--size", default="95")
    ap.add_argument("--contender", default="traditional", choices=["traditional", *BASELINES])
    a = ap.parse_args()
    if a.cmd == "fit":
        m = fit(a.size, a.contender)
        print(f"forecast {a.contender} {a.size} series: {m['seconds']:.0f}s peak {m['peak_rss_gb']:.2f} GB")
    else:
        df = score_all()
        df.to_csv(RESULTS_DIR / "study" / "forecast_per_series.csv", index=False)
        g = df.groupby(["size", "model"]).apply(lambda x: x["abs_err"].sum() / x["sum_actual"].sum(), include_groups=False)
        print(g.unstack().round(4).to_string())


if __name__ == "__main__":
    main()
