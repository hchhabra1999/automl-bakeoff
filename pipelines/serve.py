"""Serving for the registered champion: batch prediction by default; a short-lived endpoint for demos.

    uv run python -m pipelines.serve batch      # score the test table via Vertex batch prediction
    uv run python -m pipelines.serve demo       # deploy, test, and ALWAYS undeploy (preferred)
    uv run python -m pipelines.serve deploy     # create endpoint + deploy champion (BILLS BY THE HOUR)
    uv run python -m pipelines.serve predict    # send a few live requests
    uv run python -m pipelines.serve undeploy   # delete the endpoint (always run after a demo)
"""
import argparse
import json
import time

import pandas as pd
from google.cloud import aiplatform, bigquery

from bakeoff import mlops
from bakeoff.bq import qualify_table
from bakeoff.config import DATASET, PROJECT, RESULTS_DIR
from pipelines.repeat_purchase_pipeline import MODEL_NAME, REGION, SERVICE_ACCOUNT

ENDPOINT_FILE = RESULTS_DIR / "endpoint.json"
USD_PER_HOUR = 0.10  # approx. n1-standard-2 on Vertex prediction


def _champion() -> aiplatform.Model:
    aiplatform.init(project=PROJECT, location=REGION)
    models = aiplatform.Model.list(filter=f'display_name="{MODEL_NAME}"')
    if not models:
        raise SystemExit("No registered model yet: run the pipeline first.")
    return aiplatform.Model(model_name=f"{models[0].resource_name}@champion")


def extract_user_id(instance):
    """Batch output keeps the input row: a dict, a JSON string, or the ordered list [user_id, *features]."""
    if isinstance(instance, str):
        instance = json.loads(instance)
    if isinstance(instance, dict):
        return instance["user_id"]
    return next(iter(instance))


def _batch_input_table() -> str:
    """Rows are sent to the container as ordered lists, so the column order is a contract with
    serving/app.py: user_id first, then mlops.FEATURES in order."""
    cols = ", ".join(["user_id", *mlops.FEATURES])
    table = f"{PROJECT}.{DATASET}.serving_batch_input"
    bigquery.Client(project=PROJECT).query(
        f"CREATE OR REPLACE TABLE `{table}` AS SELECT {cols} FROM `{PROJECT}.{DATASET}.vertex_tabular_test`").result()
    return table


def batch() -> None:
    model = _champion()
    t0 = time.time()
    job = model.batch_predict(
        job_display_name="repeat-purchase-batch", instances_format="bigquery",
        bigquery_source=f"bq://{_batch_input_table()}", predictions_format="bigquery",
        bigquery_destination_prefix=f"bq://{PROJECT}.bakeoff_results", machine_type="n1-standard-2",
        starting_replica_count=1, max_replica_count=1, service_account=SERVICE_ACCOUNT, sync=True)
    print("batch job finished in", f"{time.time() - t0:.0f}s")
    _collect(job)


def _collect(job) -> None:
    """Read a finished batch job's BigQuery output and save scores for the leaderboard."""
    table = qualify_table(job.output_info.bigquery_output_table, job.output_info.bigquery_output_dataset)
    df = bigquery.Client(project=PROJECT).query(f"SELECT * FROM `{table}`").to_dataframe()
    print("predictions table:", table, "|", len(df), "rows | columns:", list(df.columns)[:3], "...", df.columns[-1])
    pred = df["prediction"]
    score = pred.map(lambda x: x["value"] if isinstance(x, dict) else x) if pred.dtype == object else pred
    ids = df["user_id"] if "user_id" in df.columns else df["instance"].map(extract_user_id)
    out = RESULTS_DIR / "scores"
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"user_id": ids.astype("int64").to_numpy(), "score": score.astype(float).to_numpy()}
                 ).to_parquet(out / "pipeline_champion.parquet", index=False)
    print("scores saved for the leaderboard as 'pipeline_champion'")


def collect() -> None:
    """Re-read the newest SUCCEEDED batch job (no new job, no cost)."""
    aiplatform.init(project=PROJECT, location=REGION)
    jobs = [j for j in aiplatform.BatchPredictionJob.list(filter='display_name="repeat-purchase-batch"')
            if j.state.name == "JOB_STATE_SUCCEEDED"]
    if not jobs:
        raise SystemExit("no succeeded batch job found")
    _collect(max(jobs, key=lambda j: j.create_time))


def deploy() -> None:
    model = _champion()
    endpoint = aiplatform.Endpoint.create(display_name="repeat-purchase-demo")
    endpoint.deploy(model=model, deployed_model_display_name="champion", machine_type="n1-standard-2",
                    min_replica_count=1, max_replica_count=1, traffic_percentage=100,
                    service_account=SERVICE_ACCOUNT)
    ENDPOINT_FILE.write_text(json.dumps({"endpoint": endpoint.resource_name, "deployed_at": time.time()}))
    print("deployed:", endpoint.resource_name, "-- remember to run `undeploy`")


def predict() -> None:
    aiplatform.init(project=PROJECT, location=REGION)
    ep = aiplatform.Endpoint(json.loads(ENDPOINT_FILE.read_text())["endpoint"])
    df = bigquery.Client(project=PROJECT).query(
        f"SELECT * EXCEPT (user_id) FROM `{PROJECT}.{DATASET}.vertex_tabular_test` LIMIT 5").to_dataframe()
    instances = json.loads(df.to_json(orient="records"))
    print("live predictions:", [round(p, 4) for p in ep.predict(instances=instances).predictions])


def undeploy() -> None:
    aiplatform.init(project=PROJECT, location=REGION)
    if ENDPOINT_FILE.exists():
        info = json.loads(ENDPOINT_FILE.read_text())
        ep = aiplatform.Endpoint(info["endpoint"])
        hours = (time.time() - info["deployed_at"]) / 3600
        ep.undeploy_all()
        ep.delete()
        ENDPOINT_FILE.unlink()
        print(f"endpoint deleted; was up {hours * 60:.0f} min (~${hours * USD_PER_HOUR:.2f})")
    for ep in aiplatform.Endpoint.list(filter='display_name="repeat-purchase-demo"'):
        ep.undeploy_all()
        ep.delete()
        print("deleted stray endpoint", ep.resource_name)


def demo() -> None:
    """deploy -> predict -> ALWAYS undeploy, inside one process. A shell `trap` proved unreliable (an endpoint
    stayed up for 137 minutes), so cleanup is a `finally` block."""
    try:
        deploy()
        predict()
    finally:
        undeploy()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["batch", "collect", "demo", "deploy", "predict", "undeploy"])
    {"batch": batch, "collect": collect, "demo": demo, "deploy": deploy, "predict": predict, "undeploy": undeploy}[ap.parse_args().cmd]()


if __name__ == "__main__":
    main()
