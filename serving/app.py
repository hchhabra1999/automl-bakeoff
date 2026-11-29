"""Tiny online-prediction server for the repeat-purchase model (Vertex custom-container contract)."""
import json
import os
import tempfile
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, Request
from google.cloud import storage

app = FastAPI()
STATE: dict = {}


def instances_to_frame(instances: list, features: list[str], numeric: list[str] | None = None) -> pd.DataFrame:
    """Vertex sends online requests as we format them (dicts), but batch prediction from BigQuery sends
    each row as an ORDERED LIST in table-column order. Contract for lists: [user_id, *features] (the
    id first, as built by pipelines.serve) or just [*features]. Anything else is rejected loudly."""
    if not instances:
        raise ValueError("no instances")
    if isinstance(instances[0], dict):
        missing = [f for f in features if f not in instances[0]]
        if missing:
            raise ValueError(f"instance is missing features: {missing}")
        df = pd.DataFrame(instances)[features]
    else:
        width = len(instances[0])
        if width == len(features) + 1:
            df = pd.DataFrame([row[1:] for row in instances], columns=features)
        elif width == len(features):
            df = pd.DataFrame(instances, columns=features)
        else:
            raise ValueError(f"unexpected instance length {width}; expected {len(features) + 1} or {len(features)}")
    for col in numeric or []:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def _load() -> None:
    uri = os.environ["AIP_STORAGE_URI"]  # gs://bucket/path/to/model_dir
    bucket, _, prefix = uri.removeprefix("gs://").partition("/")
    tmp = Path(tempfile.mkdtemp())
    client = storage.Client()
    for name in ("model.joblib", "meta.json"):
        client.bucket(bucket).blob(f"{prefix.rstrip('/')}/{name}").download_to_filename(str(tmp / name))
    STATE["model"] = joblib.load(tmp / "model.joblib")
    meta = json.loads((tmp / "meta.json").read_text())
    STATE["features"] = meta["features"]
    STATE["numeric"] = meta.get("numeric", [])


@app.on_event("startup")
def startup() -> None:
    _load()


@app.get(os.environ.get("AIP_HEALTH_ROUTE", "/health"))
def health() -> dict:
    return {"status": "ok"}


@app.post(os.environ.get("AIP_PREDICT_ROUTE", "/predict"))
async def predict(request: Request) -> dict:
    body = await request.json()
    df = instances_to_frame(body["instances"], STATE["features"], STATE["numeric"])
    return {"predictions": STATE["model"].predict_proba(df)[:, 1].tolist()}
