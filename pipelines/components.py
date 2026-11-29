"""Vertex AI Pipelines components for the repeat-purchase retrain flow.
Logic lives in bakeoff.mlops (unit-tested); these are thin wrappers that run inside the base image."""
from typing import NamedTuple

from kfp import dsl
from kfp.dsl import Input, Metrics, Model, Output

from bakeoff.config import PROJECT

REGION = "us-central1"
BASE_IMAGE = f"{REGION}-docker.pkg.dev/{PROJECT}/bakeoff-images/pipeline-base:v3"
SERVING_IMAGE = f"{REGION}-docker.pkg.dev/{PROJECT}/bakeoff-images/repeat-serving:v3"


@dsl.component(base_image=BASE_IMAGE)
def validate_data(project: str, dataset: str, table: str, min_max_date: str,
                  metrics: Output[Metrics]) -> bool:
    from google.cloud import bigquery

    from bakeoff import mlops
    df = bigquery.Client(project=project).query(f"SELECT * FROM `{project}.{dataset}.{table}`").to_dataframe()
    problems = mlops.check_training_data(df, min_max_date)
    metrics.log_metric("rows", float(len(df)))
    metrics.log_metric("label_rate", float(df["label"].mean()))
    metrics.log_metric("violations", float(len(problems)))
    if problems:
        raise RuntimeError("Data contract violated: " + "; ".join(problems))
    return True


@dsl.component(base_image=BASE_IMAGE)
def train(project: str, dataset: str, table: str, train_end: str, model: Output[Model],
          metrics: Output[Metrics]) -> NamedTuple("Out", [("pr_auc", float), ("roc_auc", float)]):
    import json
    import os

    import joblib
    from google.cloud import bigquery

    from bakeoff import mlops
    df = bigquery.Client(project=project).query(f"SELECT * FROM `{project}.{dataset}.{table}`").to_dataframe()
    fitted, m = mlops.train_and_evaluate(df, train_end)
    os.makedirs(model.path, exist_ok=True)
    joblib.dump(fitted, os.path.join(model.path, "model.joblib"))
    with open(os.path.join(model.path, "meta.json"), "w") as fh:
        json.dump({"features": mlops.FEATURES, "numeric": mlops.NUMERIC, "metrics": m, "train_end": train_end}, fh)
    for k, v in m.items():
        metrics.log_metric(k, float(v))
    return (m["pr_auc"], m["roc_auc"])


@dsl.component(base_image=BASE_IMAGE)
def gate(project: str, region: str, model_name: str, new_pr_auc: float, margin: float
         ) -> NamedTuple("Gate", [("promote", bool), ("reason", str), ("champion_pr_auc", float)]):
    from google.cloud import aiplatform

    from bakeoff import mlops
    aiplatform.init(project=project, location=region)
    champion = None
    existing = aiplatform.Model.list(filter=f'display_name="{model_name}"')
    if existing:
        try:
            champ = aiplatform.Model(model_name=f"{existing[0].resource_name}@champion")
            champion = int(champ.labels["pr_auc_e4"]) / 1e4
        except Exception:  # noqa: BLE001  no champion alias yet
            champion = None
    promote, reason = mlops.gate_decision(new_pr_auc, champion, margin)
    return (promote, reason, -1.0 if champion is None else champion)


@dsl.component(base_image=BASE_IMAGE)
def register(project: str, region: str, model_name: str, serving_image: str, promote: bool,
             pr_auc: float, roc_auc: float, reason: str, model: Input[Model]) -> str:
    from google.cloud import aiplatform
    aiplatform.init(project=project, location=region)
    existing = aiplatform.Model.list(filter=f'display_name="{model_name}"')
    parent = existing[0].resource_name if existing else None
    uploaded = aiplatform.Model.upload(
        display_name=model_name, artifact_uri=model.uri, serving_container_image_uri=serving_image,
        serving_container_predict_route="/predict", serving_container_health_route="/health",
        serving_container_ports=[8080], parent_model=parent, is_default_version=promote,
        version_aliases=["champion"] if promote else ["challenger"],
        version_description=f"PR-AUC {pr_auc:.4f}, ROC-AUC {roc_auc:.4f}. Gate: {reason}",
        labels={"pr_auc_e4": str(round(pr_auc * 1e4)), "roc_auc_e4": str(round(roc_auc * 1e4))})
    return f"{uploaded.resource_name}@{uploaded.version_id}"
