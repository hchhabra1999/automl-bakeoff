"""Vertex AI AutoML cells for the scaling study (1-node-hour minimum budget each; about $21).

Cells: reg_100k, reg_1m, clf_1m (tabular, nested samples) and fc_95 (forecasting, 95 taxi zones). Not run at 10M rows:
at the 1-node-hour minimum Vertex is under-resourced for that much data, and the guide says so.

    uv run python -m study.vertex train --cell reg_1m      # blocks until training ends; run in the background
    uv run python -m study.vertex status
    uv run python -m study.vertex predict --cell reg_1m    # batch-scores the test set (idempotent, reuses finished jobs)
Cost control: the full committed cost (training cap + batch estimate) is written to the ledger AT LAUNCH, so the budget
guard sees in-flight work and parallel launches cannot all pass the check against a stale total.
"""
import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor

import google.cloud.aiplatform as aip
import pandas as pd
from google.cloud import bigquery

from bakeoff import budget
from bakeoff.bq import qualify_table
from bakeoff.config import HORIZON, PROJECT
from bakeoff.ledger import record
from contenders.vertex_automl import (
    CONTEXT,
    NODE_HOUR_USD,
    _get_or_create,
    _init,
    _succeeded_job,
    find_pipelines,
    parse_value,
    positive_score,
)

from .config import CATEGORICAL, FEATURES, PRED_DIR, SIZES, STUDY_DATASET, TARGET
from .forecast import OUT as FC_OUT
from .forecast import WINDOWS, load_daily, zone_subset
from .io import load

DS = f"{PROJECT}.{STUDY_DATASET}"
BATCH_USD = 0.5
CELLS = {"reg_100k": ("reg", "100k"), "reg_1m": ("reg", "1m"), "clf_1m": ("clf", "1m"), "fc_95": ("fc", "95"),
         "clf_100k": ("clf", "100k"), "fc_30": ("fc", "30"),     # added 2026-11-29 to give the Vertex lines a trend
         "reg_10k": ("reg", "10k"), "clf_10k": ("clf", "10k"), "fc_10": ("fc", "10")}   # added later the same day, at the user's request
NUMERIC = ["hour", "dow", "month", "trip_distance", "passenger_count"]


def display(cell: str) -> str:
    return f"study-automl-{cell}"


def _fc_names(size: str) -> tuple[str, str]:
    """(training table, input-table prefix) for a forecasting cell. The 95-zone cell keeps its original names; a zone
    subset gets a size suffix. The subset is the same nested zone_subset every other contender uses."""
    return ("vertex_taxi_train", "vertex_taxi_input") if size == "95" else (f"vertex_taxi_train_{size}", f"vertex_taxi_input_{size}")


def _zone_filter(size: str) -> str:
    if size == "95":
        return ""
    zones = zone_subset(load_daily()["category"].unique().tolist(), int(size))
    assert all(z.isdigit() for z in zones), "zone ids are expected to be numeric strings"
    return " AND zone IN (" + ", ".join(f"'{z}'" for z in zones) + ")"


def _prepare_fc_train(size: str) -> str:
    """Make the training table for this series count (the 95-zone table already exists) and return its name."""
    table, _ = _fc_names(size)
    if size != "95":
        bigquery.Client(project=PROJECT).query(
            f"CREATE OR REPLACE TABLE `{DS}.{table}` AS SELECT * FROM `{DS}.vertex_taxi_train` WHERE TRUE{_zone_filter(size)}").result()
    return table


def commit(cell: str) -> None:
    """Check the budget, then reserve the cost in the ledger so concurrent launches see it."""
    budget.require(NODE_HOUR_USD + BATCH_USD, f"Vertex study cell {cell}")
    task, size = CELLS[cell]
    record("vertex_automl", "A" if task == "fc" else task, f"study-{size}-committed", 0.0, NODE_HOUR_USD + BATCH_USD,
           f"committed at launch: {cell} training cap + batch estimate")


def train(cell: str) -> None:
    task, size = CELLS[cell]
    _init()
    if any(p.state.name not in ("PIPELINE_STATE_FAILED", "PIPELINE_STATE_CANCELLED") for p in find_pipelines(display(cell))):
        raise SystemExit(f"{display(cell)} already exists; not resubmitting")
    commit(cell)
    if task == "fc":
        ds = _get_or_create(aip.TimeSeriesDataset, f"study-{cell}-ds", f"bq://{DS}.{_prepare_fc_train(size)}")
        job = aip.AutoMLForecastingTrainingJob(display_name=display(cell), optimization_objective="minimize-wape-mae",
                                               column_specs={"ds": "timestamp", "units": "numeric"})
        job.run(dataset=ds, target_column="units", time_column="ds", time_series_identifier_column="zone",
                unavailable_at_forecast_columns=["units"], available_at_forecast_columns=["ds"], forecast_horizon=HORIZON,
                context_window=CONTEXT, data_granularity_unit="day", data_granularity_count=1,
                predefined_split_column_name="split", budget_milli_node_hours=1000,
                model_display_name=f"study-{cell}-model", sync=True)
    else:
        ds = _get_or_create(aip.TabularDataset, f"study-{cell}-ds", f"bq://{DS}.{task}_train_{size}")
        cols = [c for c in FEATURES[task]]
        transforms = [{"numeric": {"column_name": c}} if c in NUMERIC + ["fare_amount"] else {"categorical": {"column_name": c}} for c in cols]
        job = aip.AutoMLTabularTrainingJob(
            display_name=display(cell), optimization_prediction_type="regression" if task == "reg" else "classification",
            optimization_objective="minimize-mae" if task == "reg" else "maximize-au-prc", column_transformations=transforms)
        job.run(dataset=ds, target_column=TARGET[task], training_fraction_split=0.8, validation_fraction_split=0.1,
                test_fraction_split=0.1, budget_milli_node_hours=1000, model_display_name=f"study-{cell}-model", sync=True)
    print(f"{cell} training finished")


def status() -> None:
    for cell in CELLS:
        ps = find_pipelines(display(cell))
        if ps:
            p = ps[0]
            end = p.end_time.timestamp() if p.end_time is not None and p.end_time.timestamp() > 0 else time.time()   # None while running
            mins = (end - p.create_time.timestamp()) / 60
            print(f"{cell:9s} {p.state.name:26s} {mins:5.0f} min  model={p.model_to_upload.name.split('/')[-1] or '-'}")
            if p.error.message:
                print("   error:", p.error.message[:300])
        else:
            print(f"{cell:9s} not submitted")


def _model(cell: str):
    ps = [p for p in find_pipelines(display(cell)) if p.state.name == "PIPELINE_STATE_SUCCEEDED"]
    if not ps:
        raise SystemExit(f"{cell}: no succeeded training pipeline yet")
    p = ps[0]
    return aip.Model(p.model_to_upload.name), (p.end_time.timestamp() - p.start_time.timestamp())


def _batch(model, name: str, source: str):
    job = _succeeded_job(name)
    if job is not None:
        print(f"{name}: reusing finished batch job (no new cost)")
        return job, None
    t0 = time.time()
    job = model.batch_predict(job_display_name=name, instances_format="bigquery", predictions_format="bigquery",
                              bigquery_source=f"bq://{source}", bigquery_destination_prefix=f"bq://{DS}", sync=True)
    return job, time.time() - t0


def _out(job) -> pd.DataFrame:
    table = qualify_table(job.output_info.bigquery_output_table, job.output_info.bigquery_output_dataset)
    return bigquery.Client(project=PROJECT).query(f"SELECT * FROM `{table}`").to_dataframe()


def predict_tab(cell: str) -> None:
    task, size = CELLS[cell]
    _init()
    model, train_s = _model(cell)
    job, batch_s = _batch(model, f"study-batch-{cell}", f"{DS}.{task}_test_in")
    df = _out(job)
    pcol = next(c for c in df.columns if c.startswith("predicted_"))
    df["pred"] = df[pcol].map(parse_value if task == "reg" else positive_score)
    feats = FEATURES[task]
    test = load(f"{task}_test")
    for c in CATEGORICAL:
        df[c], test[c] = df[c].astype(str), test[c].astype(str)
    for c in NUMERIC + ["fare_amount"]:  # Vertex echoes numeric inputs back as strings
        if c in feats:
            df[c] = pd.to_numeric(df[c])
    merged = test[feats].merge(df[feats + ["pred"]].drop_duplicates(subset=feats), on=feats, how="left")
    assert len(merged) == len(test) and merged["pred"].notna().all(), f"{cell}: could not align {merged['pred'].isna().sum()} predictions"
    PRED_DIR.mkdir(parents=True, exist_ok=True)
    stem = f"{task}__vertex_automl__{size}"
    merged[["pred"]].to_parquet(PRED_DIR / f"{stem}.parquet", index=False)
    secs = train_s + (batch_s or 0)
    meta = {"contender": "vertex_automl", "task": task, "size": size, "n_train": SIZES[size], "seconds": secs, "peak_rss_gb": float("nan"),
            "cost_usd": NODE_HOUR_USD + BATCH_USD, "info": {"budget_node_hours": 1}}
    (PRED_DIR / f"{stem}.json").write_text(json.dumps(meta))
    record("vertex_automl", task, f"study-{size}", secs, 0.0, "wall time only; cost was committed at launch")
    print(f"{cell}: predictions saved ({secs / 60:.0f} min including training)")


def predict_fc(cell: str) -> None:
    _, size = CELLS[cell]
    _, prefix = _fc_names(size)
    zf = _zone_filter(size)
    _init()
    model, train_s = _model(cell)
    bq = bigquery.Client(project=PROJECT)
    for w in WINDOWS:
        bq.query(f"""CREATE OR REPLACE TABLE `{DS}.{prefix}_{w.name.lower()}` AS
            SELECT ds, zone, CAST(units AS FLOAT64) AS units FROM `{DS}.taxi_daily`
            WHERE ds BETWEEN DATE_SUB(DATE '{w.origin}', INTERVAL {CONTEXT - 1} DAY) AND DATE '{w.origin}'{zf}
            UNION ALL
            SELECT ds, zone, CAST(NULL AS FLOAT64) FROM `{DS}.taxi_daily` WHERE ds BETWEEN DATE '{w.test_start}' AND DATE '{w.test_end}'{zf}""").result()

    def one(w):
        return w, *_batch(model, f"study-batch-{cell}-{w.name.lower()}", f"{DS}.{prefix}_{w.name.lower()}")

    (FC_OUT / size).mkdir(parents=True, exist_ok=True)
    batch_s = 0.0
    with ThreadPoolExecutor(max_workers=3) as pool:
        for w, job, secs in pool.map(one, WINDOWS):
            df = _out(job)
            pcol = next(c for c in df.columns if c.startswith("predicted_"))
            f = pd.DataFrame({"category": df["zone"].astype(str), "ds": pd.to_datetime(df["ds"]), "yhat": df[pcol].map(parse_value)})
            f = f[(f["ds"] >= pd.Timestamp(w.test_start)) & (f["ds"] <= pd.Timestamp(w.test_end))]
            f.to_parquet(FC_OUT / size / f"vertex_automl__{w.name}.parquet", index=False)
            batch_s += secs or 0
    meta = {"contender": "vertex_automl", "size": size, "n_series": int(size), "seconds": train_s + batch_s, "peak_rss_gb": float("nan"), "cost_usd": NODE_HOUR_USD + BATCH_USD}
    (FC_OUT / size / "vertex_automl.json").write_text(json.dumps(meta))
    record("vertex_automl", "A", f"study-{size}", meta["seconds"], 0.0, "wall time only; cost was committed at launch")
    print(f"{cell}: forecasts saved")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train", "predict", "status"])
    ap.add_argument("--cell", choices=list(CELLS))
    a = ap.parse_args()
    if a.cmd == "status":
        status()
    elif a.cmd == "train":
        train(a.cell)
    else:
        (predict_fc if CELLS[a.cell][0] == "fc" else predict_tab)(a.cell)


if __name__ == "__main__":
    main()
