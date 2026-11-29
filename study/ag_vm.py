"""Drive ONE VM session that runs every AutoGluon study cell, then ALWAYS deletes the VM.

    uv run python -m study.ag_vm run [--max-hours 5.5] [--no-ts] [--only reg,clf]
Cost guard: the planned VM-hours are priced and checked against the phase budget before anything is created.
"""
import argparse
import json
import subprocess
import tempfile
import time
from pathlib import Path

from google.cloud import storage

from bakeoff import budget
from bakeoff.config import HORIZON, PROJECT, RESULTS_DIR
from bakeoff.ledger import record

from .config import BUCKET, CATEGORICAL, FEATURES, PRED_DIR, SIZES, TARGET
from .forecast import CACHE, SERIES_SIZES, WINDOWS, load_daily, zone_subset
from .forecast import OUT as FC_OUT

ZONE, MACHINE, VM = "us-central1-a", "e2-standard-16", "bakeoff-ag-study"
USD_PER_HOUR = 0.54                       # approximate on-demand e2-standard-16
SA = f"bakeoff-pipeline@{PROJECT}.iam.gserviceaccount.com"
TAB_LIMITS = {"10k": 120, "100k": 300, "1m": 900, "10m": 1800}   # medium_quality, seconds
BEST = {"100k": 600, "1m": 1200}                                  # best_quality extras
TS_LIMITS = {"10": 240, "30": 300, "95": 400}                     # seconds per window


def build_manifest(include_ts: bool = True, tasks: tuple[str, ...] = ("reg", "clf")) -> dict:
    cells = []
    for task in tasks:
        for size in SIZES:
            cells.append({"kind": "tab", "task": task, "size": size, "name": "autogluon", "preset": "medium_quality",
                          "time_limit": TAB_LIMITS[size]})
        for size, lim in BEST.items():
            cells.append({"kind": "tab", "task": task, "size": size, "name": "autogluon_best", "preset": "best_quality",
                          "time_limit": lim})
    zones_all = load_daily()["category"].unique().tolist()
    zones = {s: zone_subset(zones_all, k) for s, k in SERIES_SIZES.items()}
    if include_ts:
        cells += [{"kind": "ts", "size": s, "name": "autogluon", "preset": "medium_quality", "time_limit": TS_LIMITS[s]}
                  for s in SERIES_SIZES]
    return {"cells": cells, "features": FEATURES, "target": TARGET, "categorical": CATEGORICAL, "zones": zones,
            "horizon": HORIZON, "windows": [{"name": w.name, "origin": str(w.origin)} for w in WINDOWS]}


def planned_seconds(manifest: dict) -> float:
    return sum(c["time_limit"] * (len(manifest["windows"]) if c["kind"] == "ts" else 1) for c in manifest["cells"])


STARTUP = """#!/bin/bash
set -uxo pipefail
exec > >(tee -a /var/log/study.log) 2>&1
shutdown -h +{shutdown_min}   # safety net
B=gs://{bucket}/study
fail() {{ gcloud storage cp /var/log/study.log $B/ag_out/FAILED.log; exit 1; }}
apt-get update -y && apt-get install -y python3-venv python3-pip build-essential || fail
python3 -m venv /opt/ag && source /opt/ag/bin/activate
pip install -U pip wheel && pip install torch --index-url https://download.pytorch.org/whl/cpu || fail
pip install "autogluon.timeseries>=1.2,<2" "autogluon.tabular>=1.2,<2" pyarrow || fail
mkdir -p /work/data && cd /work
gcloud storage cp $B/ag_in/manifest.json $B/ag_in/ag_job.py $B/ag_in/taxi_daily.parquet . || fail
for t in {tables}; do gcloud storage cp -r "$B/$t" data/ || fail; done
python ag_job.py 2>&1 | tee /var/log/job.log
gcloud storage cp -r out $B/ag_out/ ; gcloud storage cp /var/log/job.log $B/ag_out/job.log
echo ok > DONE && gcloud storage cp DONE $B/ag_out/DONE
"""


def _sh(*a):
    return subprocess.run(a, capture_output=True, text=True, check=False)


def run(max_hours: float, include_ts: bool, tasks: tuple[str, ...]) -> None:
    manifest = build_manifest(include_ts, tasks)
    hours = planned_seconds(manifest) / 3600 * 1.35 + 0.4        # limits + overhead + install
    estimate = hours * USD_PER_HOUR
    print(f"planned: {len(manifest['cells'])} cells, about {hours:.1f} VM-hours, estimated ${estimate:.2f}")
    budget.require(estimate, "AutoGluon study VM")
    tables = sorted({f"{c['task']}_train_{c['size']}" for c in manifest["cells"] if c["kind"] == "tab"}
                    | {f"{t}_test" for t in tasks})
    bucket = storage.Client(project=PROJECT).bucket(BUCKET)
    bucket.blob("study/ag_in/manifest.json").upload_from_string(json.dumps(manifest))
    bucket.blob("study/ag_in/ag_job.py").upload_from_filename(str(Path(__file__).with_name("ag_job.py")))
    bucket.blob("study/ag_in/taxi_daily.parquet").upload_from_filename(str(CACHE))
    for b in bucket.list_blobs(prefix="study/ag_out/"):
        b.delete()
    script = Path(tempfile.mkdtemp()) / "startup.sh"
    script.write_text(STARTUP.format(bucket=BUCKET, tables=" ".join(tables), shutdown_min=int((max_hours + 0.5) * 60)))
    t0 = time.time()
    r = _sh("gcloud", "compute", "instances", "create", VM, f"--project={PROJECT}", f"--zone={ZONE}",
            f"--machine-type={MACHINE}", "--image-family=debian-12", "--image-project=debian-cloud", "--boot-disk-size=200GB",
            f"--service-account={SA}", "--scopes=cloud-platform", f"--metadata-from-file=startup-script={script}",
            "--labels=purpose=bakeoff-study")
    if r.returncode:
        raise RuntimeError(f"VM creation failed: {r.stderr[-500:]}")
    print("VM created; waiting...", flush=True)
    try:
        while time.time() - t0 < max_hours * 3600:
            time.sleep(90)
            if bucket.blob("study/ag_out/DONE").exists():
                break
            if bucket.blob("study/ag_out/FAILED.log").exists():
                raise RuntimeError("study job failed on the VM:\n" + bucket.blob("study/ag_out/FAILED.log").download_as_text()[-2500:])
        else:
            raise TimeoutError("study VM did not finish in time (results so far, if any, will still be collected)")
    finally:
        _sh("gcloud", "compute", "instances", "delete", VM, f"--project={PROJECT}", f"--zone={ZONE}", "--quiet")
        print(f"VM deleted after {(time.time() - t0) / 60:.0f} min", flush=True)
    collect((time.time() - t0) / 3600 * USD_PER_HOUR)


def collect(total_cost: float) -> None:
    """Download outputs, place them next to the local cells' outputs, and write ledger rows."""
    local = RESULTS_DIR / "study" / "ag_out"
    local.mkdir(parents=True, exist_ok=True)
    bucket = storage.Client(project=PROJECT).bucket(BUCKET)
    for b in bucket.list_blobs(prefix="study/ag_out/"):
        dest = local / b.name.removeprefix("study/ag_out/")
        dest.parent.mkdir(parents=True, exist_ok=True)
        b.download_to_filename(str(dest))
    PRED_DIR.mkdir(parents=True, exist_ok=True)
    metas = []
    for src in sorted((local / "out" / "preds").glob("*")) if (local / "out" / "preds").exists() else []:
        (PRED_DIR / src.name).write_bytes(src.read_bytes())
        if src.suffix == ".json":
            metas.append(json.loads(src.read_text()))
    for src in sorted((local / "out" / "forecasts").rglob("*")) if (local / "out" / "forecasts").exists() else []:
        if src.is_file():
            dest = FC_OUT / src.relative_to(local / "out" / "forecasts")
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(src.read_bytes())
            if src.suffix == ".json":
                metas.append(json.loads(src.read_text()))
    total = sum(m["seconds"] for m in metas) or 1.0
    for m in metas:
        share = total_cost * m["seconds"] / total
        record(m["contender"], m.get("task", "A"), f"study-{m.get('size', '')}", m["seconds"], share, f"AutoGluon study cell on {MACHINE}")
    print(f"collected {len(metas)} cells; VM cost about ${total_cost:.2f}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "collect", "plan"])
    ap.add_argument("--max-hours", type=float, default=5.5)
    ap.add_argument("--no-ts", action="store_true")
    ap.add_argument("--only", default="reg,clf")
    a = ap.parse_args()
    tasks = tuple(a.only.split(","))
    if a.cmd == "plan":
        m = build_manifest(not a.no_ts, tasks)
        print(f"{len(m['cells'])} cells, {planned_seconds(m) / 3600:.1f} h of AutoGluon time limits")
    elif a.cmd == "collect":
        collect(0.0)
    else:
        run(a.max_hours, not a.no_ts, tasks)


if __name__ == "__main__":
    main()
