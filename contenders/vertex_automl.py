"""Vertex AI AutoML contender (Task A forecasting, Task B tabular classification).

Cost control: ONE training job per task at the minimum budget (1 node-hour, about $21 each).
Jobs run server-side; this CLI only submits them, polls them, and scores their batch predictions.

    uv run python -m contenders.vertex_automl train-a | train-b | status
"""
import argparse
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import google.cloud.aiplatform as aip
import numpy as np
import pandas as pd
from google.cloud import bigquery
from google.cloud.aiplatform_v1 import PipelineServiceClient

from bakeoff.bq import qualify_table
from bakeoff.config import DATASET, PROJECT, RESULTS_DIR
from bakeoff.evaluate import save_forecasts
from bakeoff.ledger import record
from bakeoff.windows import ALL_WINDOWS

REGION = "us-central1"
BUCKET = f"{PROJECT}-bakeoff"
HORIZON = 28
CONTEXT = 56
TABULAR_FEATURES_NUM = ["age", "days_since_signup", "first_order_dow", "first_order_month",
                        "n_items", "order_value", "avg_item_price", "max_item_price",
                        "n_categories", "n_brands", "women_share"]
TABULAR_FEATURES_CAT = ["gender", "country", "traffic_source"]


def _init() -> None:
    aip.init(project=PROJECT, location=REGION, staging_bucket=f"gs://{BUCKET}")


def _pipeline_client() -> PipelineServiceClient:
    return PipelineServiceClient(client_options={"api_endpoint": f"{REGION}-aiplatform.googleapis.com"})


def find_pipelines(display_name: str) -> list:
    """Training pipelines with this display name, newest first (the pipeline is the source of truth)."""
    ps = _pipeline_client().list_training_pipelines(parent=f"projects/{PROJECT}/locations/{REGION}")
    return sorted((p for p in ps if p.display_name == display_name),
                  key=lambda p: p.create_time, reverse=True)


def _already_submitted(display_name: str) -> None:
    live = [p for p in find_pipelines(display_name)
            if p.state.name not in ("PIPELINE_STATE_FAILED", "PIPELINE_STATE_CANCELLED")]
    if live:
        sys.exit(f"{display_name} already has a pipeline ({live[0].state.name}): {live[0].name}. Not resubmitting.")


def _get_or_create(dataset_cls, display_name: str, bq_source: str):
    existing = dataset_cls.list(filter=f'display_name="{display_name}"')
    return existing[0] if existing else dataset_cls.create(display_name=display_name, bq_source=bq_source)


def train_a() -> None:
    """Blocks until training ends (hours): run it in the background. Errors surface here."""
    _init()
    _already_submitted("bakeoff-automl-forecast")
    ds = _get_or_create(aip.TimeSeriesDataset, "bakeoff-forecast-ds-v2",
                        f"bq://{PROJECT}.{DATASET}.vertex_forecast_train")
    job = aip.AutoMLForecastingTrainingJob(
        display_name="bakeoff-automl-forecast",
        optimization_objective="minimize-wape-mae",
        column_specs={"ds": "timestamp", "units": "numeric"})  # identifier column needs no spec
    job.run(
        dataset=ds, target_column="units", time_column="ds",
        time_series_identifier_column="category",
        unavailable_at_forecast_columns=["units"], available_at_forecast_columns=["ds"],
        forecast_horizon=HORIZON, context_window=CONTEXT,
        data_granularity_unit="day", data_granularity_count=1,
        predefined_split_column_name="split", budget_milli_node_hours=1000,
        model_display_name="bakeoff-automl-forecast-model", sync=True)
    print("Task A finished:", job.resource_name)


def train_b() -> None:
    _init()
    _already_submitted("bakeoff-automl-tabular")
    ds = _get_or_create(aip.TabularDataset, "bakeoff-tabular-ds",
                        f"bq://{PROJECT}.{DATASET}.vertex_tabular")
    transforms = ([{"numeric": {"column_name": c}} for c in TABULAR_FEATURES_NUM]
                  + [{"categorical": {"column_name": c}} for c in TABULAR_FEATURES_CAT])
    job = aip.AutoMLTabularTrainingJob(
        display_name="bakeoff-automl-tabular",
        optimization_prediction_type="classification",
        optimization_objective="maximize-au-prc",
        column_transformations=transforms)
    job.run(
        dataset=ds, target_column="label", predefined_split_column_name="split",
        budget_milli_node_hours=1000, model_display_name="bakeoff-automl-tabular-model", sync=True)
    print("Task B finished:", job.resource_name)


def status() -> None:
    for display in ("bakeoff-automl-forecast", "bakeoff-automl-tabular"):
        for p in find_pipelines(display)[:1]:
            meta = dict(p.training_task_metadata) if p.training_task_metadata else {}
            print(f"{display}: {p.state.name}  pipeline={p.name.split('/')[-1]}"
                  f"  model={p.model_to_upload.name or '-'}"
                  f"  costMilliNodeHours={meta.get('costMilliNodeHours', '-')}")
            if p.error and p.error.message:
                print("   error:", p.error.message[:400])


NODE_HOUR_USD = 21.252  # Vertex AutoML training price per node-hour (verify on the pricing page)
BATCH_COST_USD = {"A": 0.25, "B": 0.25}  # rough per-job batch-prediction estimate


def parse_value(cell) -> float:
    """Forecast cell -> float. BigQuery returns a STRUCT (dict with 'value') or a bare number."""
    if isinstance(cell, dict):
        return float(cell["value"])
    return float(cell)


def positive_score(cell, positive: str = "1") -> float:
    """Classification output -> P(class == positive). Handles {'classes': [...], 'scores': [...]},
    a list of such pairs, or a bare number."""
    if isinstance(cell, dict) and "classes" in cell and "scores" in cell:
        classes = [str(c) for c in list(cell["classes"])]
        return float(list(cell["scores"])[classes.index(positive)])
    if isinstance(cell, (list, tuple, np.ndarray)):
        for item in cell:
            if isinstance(item, dict) and str(item.get("label", item.get("class"))) == positive:
                return float(item.get("score", item.get("prob")))
    return float(cell)


def _succeeded_job(display_name: str):
    """Newest SUCCEEDED batch job with this display name, or None. Lets scoring be re-run (e.g. after a
    parsing fix) without paying for the batch job again."""
    jobs = [j for j in aip.BatchPredictionJob.list(filter=f'display_name="{display_name}"')
            if j.state.name == "JOB_STATE_SUCCEEDED"]
    return max(jobs, key=lambda j: j.create_time) if jobs else None


def _succeeded(display: str):
    ps = find_pipelines(display)
    if not ps or ps[0].state.name != "PIPELINE_STATE_SUCCEEDED":
        sys.exit(f"{display} has not succeeded yet: {ps[0].state.name if ps else 'not submitted'}")
    return ps[0]


def _already_recorded(task: str, window: str) -> bool:
    from bakeoff.ledger import LEDGER
    if not LEDGER.exists():
        return False
    led = pd.read_csv(LEDGER)
    return bool(((led["contender"] == "vertex_automl") & (led["task"] == task) & (led["window"] == window)).any())


def record_training_cost(p, task: str) -> None:
    if _already_recorded(task, "train"):   # scoring can be re-run; never double-count the training bill
        return
    from google.protobuf import json_format
    try:
        meta = json_format.MessageToDict(p.training_task_metadata._pb)
        node_hours = float(meta.get("costMilliNodeHours", 1000)) / 1000
    except Exception:  # noqa: BLE001  fall back to the budget cap if metadata is not readable
        node_hours = 1.0
    wall = (p.end_time.timestamp() - p.start_time.timestamp())
    record("vertex_automl", task, "train", wall, node_hours * NODE_HOUR_USD,
           f"{node_hours:.2f} node-hours x ${NODE_HOUR_USD}")


def _bq_table(output_info) -> str:
    return qualify_table(output_info.bigquery_output_table, output_info.bigquery_output_dataset)


def predict_a() -> None:
    _init()
    p = _succeeded("bakeoff-automl-forecast")
    model = aip.Model(p.model_to_upload.name)
    bq = bigquery.Client(project=PROJECT)
    for w in ALL_WINDOWS:   # context rows (known target) + future rows (NULL target) per series
        bq.query(f"""CREATE OR REPLACE TABLE `{PROJECT}.{DATASET}.vertex_forecast_input_{w.name.lower()}` AS
            SELECT ds, category, CAST(units AS FLOAT64) AS units FROM `{PROJECT}.{DATASET}.daily_category_demand`
            WHERE ds BETWEEN DATE_SUB(DATE '{w.origin}', INTERVAL {CONTEXT - 1} DAY) AND DATE '{w.origin}'
            UNION ALL
            SELECT ds, category, CAST(NULL AS FLOAT64) FROM `{PROJECT}.{DATASET}.daily_category_demand`
            WHERE ds BETWEEN DATE '{w.test_start}' AND DATE '{w.test_end}'""").result()

    def one(w):
        name = f"bakeoff-forecast-{w.name.lower()}"
        existing = _succeeded_job(name)
        if existing is not None:
            print(f"{w.name}: reusing finished batch job (no new cost)")
            return w, existing, None
        t0 = time.time()
        job = model.batch_predict(
            job_display_name=name, instances_format="bigquery", predictions_format="bigquery",
            bigquery_source=f"bq://{PROJECT}.{DATASET}.vertex_forecast_input_{w.name.lower()}",
            bigquery_destination_prefix=f"bq://{PROJECT}.bakeoff_results", sync=True)
        return w, job, time.time() - t0

    with ThreadPoolExecutor(max_workers=4) as pool:
        for w, job, wall in pool.map(one, ALL_WINDOWS):
            df = bq.query(f"SELECT * FROM `{_bq_table(job.output_info)}`").to_dataframe()
            print(w.name, "output columns:", list(df.columns))
            pcol = next(c for c in df.columns if c.startswith("predicted_"))
            frame = pd.DataFrame({"category": df["category"], "ds": pd.to_datetime(df["ds"]),
                                  "yhat": df[pcol].map(parse_value)})
            frame = frame[(frame["ds"] >= pd.Timestamp(w.test_start)) & (frame["ds"] <= pd.Timestamp(w.test_end))]
            save_forecasts("vertex_automl", w.name, frame)
            if wall is not None:
                record("vertex_automl", "A", w.name, wall, BATCH_COST_USD["A"], "batch prediction with context rows")
    record_training_cost(p, "A")
    print("Task A forecasts saved")


def predict_b() -> None:
    _init()
    p = _succeeded("bakeoff-automl-tabular")
    model = aip.Model(p.model_to_upload.name)
    t0 = time.time()
    job = _succeeded_job("bakeoff-tabular-test")
    reused = job is not None
    if reused:
        print("reusing finished batch job (no new cost)")
    else:
        job = model.batch_predict(
            job_display_name="bakeoff-tabular-test", instances_format="bigquery", predictions_format="bigquery",
            bigquery_source=f"bq://{PROJECT}.{DATASET}.vertex_tabular_test",
            bigquery_destination_prefix=f"bq://{PROJECT}.bakeoff_results", sync=True)
    df = bigquery.Client(project=PROJECT).query(f"SELECT * FROM `{_bq_table(job.output_info)}`").to_dataframe()
    print("output columns:", list(df.columns))
    pcol = next(c for c in df.columns if c.startswith("predicted_"))
    out = RESULTS_DIR / "scores"
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"user_id": df["user_id"].to_numpy(), "score": df[pcol].map(positive_score).to_numpy()}
                 ).to_parquet(out / "vertex_automl.parquet", index=False)
    if not reused:
        record("vertex_automl", "B", "-", time.time() - t0, BATCH_COST_USD["B"], "batch prediction")
    record_training_cost(p, "B")
    print("Task B scores saved")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train-a", "train-b", "status", "predict-a", "predict-b"])
    args = ap.parse_args()
    {"train-a": train_a, "train-b": train_b, "status": status, "predict-a": predict_a,
     "predict-b": predict_b}[args.cmd]()


if __name__ == "__main__":
    main()
