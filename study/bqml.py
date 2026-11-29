"""BigQuery ML cells for the scaling study.

Boosted trees are run ONLY at 10k and 100k rows, with few iterations: in phase 1 they billed about 4.3 KB per row per
iteration (43 GB for 50k rows x 200 iterations), so cost grows linearly with rows x iterations and is prohibitive at
1M+ rows. Every cell is priced and checked against the phase budget first. ARIMA_PLUS handles forecasting.

    uv run python -m study.bqml tab [--sizes 10k,100k] | ts
"""
import argparse
import json
import time

import pandas as pd
from google.cloud import bigquery

from bakeoff import budget
from bakeoff.config import HORIZON, PROJECT
from bakeoff.ledger import record

from .config import FEATURES, PRED_DIR, SIZES, STUDY_DATASET, TARGET
from .forecast import OUT as FC_OUT
from .forecast import SERIES_SIZES, WINDOWS, load_daily, zone_subset
from .io import load

DS = f"{PROJECT}.{STUDY_DATASET}"
ITERATIONS = 30
BYTES_PER_ROW_ITER = 4300            # measured in phase 1
USD_PER_TB = 312.5


FLOOR_USD = 5.0     # measured: a 10k-row boosted tree billed $4.11 and a 100k one $2.26, so small cells are NOT cheap


def estimate_usd(rows: int, iterations: int = ITERATIONS) -> float:
    """Conservative per-model estimate. The phase-1 linear model (4.3 KB per row per iteration) fits large data but badly
    under-estimated small cells (10k rows: estimated $0.40, billed $4.11), so a floor applies. Cost at 1M+ rows is unmeasured."""
    if rows <= 1_000_000 and iterations <= ITERATIONS:
        # Measured at 30 iterations (reg / clf): 10k $4.11 / $2.31, 100k $2.26 / about $2.18 (from the ledger), 1M reg $4.18
        # (the linear model estimated $40).
        # Cost is dominated by per-step overhead, not rows, up to 1M; above that it is unmeasured.
        return FLOOR_USD
    if iterations <= ITERATIONS and rows <= 10_000_000:
        # Measured above 1M rows (regression, 30 iterations): 3M probe $10.13, 10M run $5.44 (the probe's 10.8 KB per row was too
        # pessimistic: cost is not proportional to rows). Use the largest measured value plus a 20% margin.
        return 12.0
    return max(rows * iterations * BYTES_PER_ROW_ITER / 1e12 * USD_PER_TB, FLOOR_USD)


def tab_cell(bq: bigquery.Client, task: str, size: str) -> dict:
    rows = SIZES[size]
    est = estimate_usd(rows)
    budget.require(est, f"BigQuery ML {task} {size}")
    label = TARGET[task]
    kind = "BOOSTED_TREE_REGRESSOR" if task == "reg" else "BOOSTED_TREE_CLASSIFIER"
    model = f"`{DS}.bqml_{task}_{size}`"
    t0 = time.time()
    job = bq.query(f"""CREATE OR REPLACE MODEL {model}
        OPTIONS(model_type='{kind}', input_label_cols=['{label}'], max_iterations={ITERATIONS},
                data_split_method='NO_SPLIT')
        AS SELECT * FROM `{DS}.{task}_train_{size}`""")
    job.result()
    cost = (job.total_bytes_billed or 0) / 1e12 * USD_PER_TB
    out = bq.query(f"SELECT * FROM ML.PREDICT(MODEL {model}, (SELECT * FROM `{DS}.{task}_test`))").to_dataframe()
    if task == "reg":
        out["pred"] = out[f"predicted_{label}"].astype(float)
    else:
        out["pred"] = out[f"predicted_{label}_probs"].map(lambda ps: next(p["prob"] for p in ps if int(p["label"]) == 1))
    feats = FEATURES[task]
    uniq = out[feats + ["pred"]].drop_duplicates(subset=feats)         # identical rows -> identical predictions
    test = load(f"{task}_test")
    merged = test[feats].merge(uniq, on=feats, how="left")
    assert len(merged) == len(test) and merged["pred"].notna().all(), "prediction alignment failed"
    PRED_DIR.mkdir(parents=True, exist_ok=True)
    stem = f"{task}__bqml__{size}"
    merged[["pred"]].to_parquet(PRED_DIR / f"{stem}.parquet", index=False)
    meta = {"contender": "bqml", "task": task, "size": size, "n_train": rows, "seconds": time.time() - t0,
            "peak_rss_gb": float("nan"), "cost_usd": cost, "info": {"iterations": ITERATIONS, "estimate_usd": est}}
    (PRED_DIR / f"{stem}.json").write_text(json.dumps(meta))
    record("bqml", task, f"study-{size}", meta["seconds"], cost, f"boosted tree, {ITERATIONS} iterations, billed {job.total_bytes_billed} bytes")
    print(f"bqml {task} {size}: {meta['seconds']:.0f}s, billed ${cost:.2f} (estimated ${est:.2f})", flush=True)
    return meta


def ts_cells(bq: bigquery.Client) -> None:
    zones_all = load_daily()["category"].unique().tolist()
    for size, k in SERIES_SIZES.items():
        zones = zone_subset(zones_all, k)
        t0, billed = time.time(), 0
        (FC_OUT / size).mkdir(parents=True, exist_ok=True)
        for w in WINDOWS:
            model = f"`{DS}.bqml_arima_{size}_{w.name.lower()}`"
            cfg = bigquery.QueryJobConfig(query_parameters=[bigquery.ArrayQueryParameter("zones", "STRING", zones)])
            j = bq.query(f"""CREATE OR REPLACE MODEL {model}
                OPTIONS(model_type='ARIMA_PLUS', time_series_timestamp_col='ds', time_series_data_col='units',
                        time_series_id_col='category', horizon={HORIZON}, auto_arima=TRUE, data_frequency='DAILY')
                AS SELECT TIMESTAMP(ds) AS ds, zone AS category, units FROM `{DS}.taxi_daily`
                   WHERE zone IN UNNEST(@zones) AND ds <= DATE '{w.origin}'""", job_config=cfg)
            j.result()
            billed += j.total_bytes_billed or 0
            f = bq.query(f"""SELECT category, DATE(forecast_timestamp) AS ds, forecast_value AS yhat,
                    prediction_interval_lower_bound AS yhat_lo, prediction_interval_upper_bound AS yhat_hi
                FROM ML.FORECAST(MODEL {model}, STRUCT({HORIZON} AS horizon, 0.8 AS confidence_level))""").to_dataframe()
            f["ds"] = pd.to_datetime(f["ds"])
            f.to_parquet(FC_OUT / size / f"bqml__{w.name}.parquet", index=False)
        cost = billed / 1e12 * USD_PER_TB
        meta = {"contender": "bqml", "size": size, "n_series": k, "seconds": time.time() - t0, "peak_rss_gb": float("nan"), "cost_usd": cost}
        (FC_OUT / size / "bqml.json").write_text(json.dumps(meta))
        record("bqml", "A", f"study-{size}", meta["seconds"], cost, f"ARIMA_PLUS {k} series x {len(WINDOWS)} windows")
        print(f"bqml ARIMA_PLUS {size} series: {meta['seconds']:.0f}s, ${cost:.4f}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["tab", "ts", "estimate"])
    ap.add_argument("--sizes", default="10k,100k")
    a = ap.parse_args()
    if a.cmd == "estimate":
        for s in a.sizes.split(","):
            print(f"{s}: ${estimate_usd(SIZES[s]):.2f} per task, ${2 * estimate_usd(SIZES[s]):.2f} for both")
        return
    bq = bigquery.Client(project=PROJECT)
    if a.cmd == "ts":
        ts_cells(bq)
        return
    for size in a.sizes.split(","):
        for task in ("reg", "clf"):
            tab_cell(bq, task, size)


if __name__ == "__main__":
    main()
