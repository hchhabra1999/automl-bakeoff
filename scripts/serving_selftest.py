"""Run the REAL serving handler against the registered champion before spending on batch/endpoint runs.

Downloads the champion's model artifact, feeds the handler 200 real rows in both request shapes (ordered
lists as Vertex batch sends them, and dicts as online requests do) and checks the answers equal scoring the
same rows directly. Costs only a few BigQuery bytes.

    uv run python scripts/serving_selftest.py
"""
import asyncio
import json
import sys
import tempfile
from pathlib import Path

import joblib
import numpy as np
from google.cloud import aiplatform, bigquery, storage

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from bakeoff import mlops
from bakeoff.config import DATASET, PROJECT
from pipelines.repeat_purchase_pipeline import MODEL_NAME
from serving import app

TOLERANCE = 1e-6


class FakeRequest:
    def __init__(self, body):
        self._body = body

    async def json(self):
        return self._body


def main() -> int:
    aiplatform.init(project=PROJECT, location="us-central1")
    registry = aiplatform.Model.list(filter=f'display_name="{MODEL_NAME}"')[0]
    champion = aiplatform.Model(model_name=f"{registry.resource_name}@champion")
    bucket, _, prefix = champion.uri.removeprefix("gs://").partition("/")
    tmp = Path(tempfile.mkdtemp())
    client = storage.Client(project=PROJECT)
    for name in ("model.joblib", "meta.json"):
        client.bucket(bucket).blob(f"{prefix.rstrip('/')}/{name}").download_to_filename(str(tmp / name))
    meta = json.loads((tmp / "meta.json").read_text())
    app.STATE.update(model=joblib.load(tmp / "model.joblib"), features=meta["features"],
                     numeric=meta.get("numeric", []))

    rows = bigquery.Client(project=PROJECT).query(
        f"SELECT user_id, {', '.join(mlops.FEATURES)} FROM `{PROJECT}.{DATASET}.vertex_tabular_test` LIMIT 200"
    ).to_dataframe()
    reference = app.STATE["model"].predict_proba(rows[mlops.FEATURES])[:, 1]
    shapes = {"list": json.loads(rows.to_json(orient="values")),
              "dict": json.loads(rows.drop(columns="user_id").to_json(orient="records"))}
    ok = True
    for name, instances in shapes.items():
        try:
            got = np.array(asyncio.run(app.predict(FakeRequest({"instances": instances})))["predictions"])
            diff = float(np.abs(got - reference).max())
            status = "PASS" if diff < TOLERANCE else "FAIL"
        except Exception as exc:  # noqa: BLE001  report any failure as a failed check
            diff, status = float("nan"), f"FAIL ({type(exc).__name__}: {str(exc)[:80]})"
        ok &= status == "PASS"
        print(f"{status}: {name:4s} instances, max abs diff vs direct scoring = {diff:.2e}")
    print(f"champion version: {champion.version_id}, artifact: {champion.uri}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
