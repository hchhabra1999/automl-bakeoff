"""AutoGluon contender, run on a throwaway Compute Engine VM and driven from here.

Flow: upload inputs to GCS -> create VM (startup script installs AutoGluon and runs the job) ->
poll GCS for DONE/FAILED -> download outputs -> ALWAYS delete the VM.
A standard e2-standard-8 is used because the free trial has 0 spot-VM quota. The VM also schedules
its own shutdown as a second safety net.

    uv run python -m contenders.autogluon_vm run
"""
import argparse
import json
import subprocess
import tempfile
import time
from pathlib import Path

import pandas as pd
from google.cloud import storage

from bakeoff.bq import read_table
from bakeoff.config import HORIZON, PROJECT, RESULTS_DIR
from bakeoff.evaluate import save_forecasts
from bakeoff.ledger import record
from bakeoff.task_b import CATEGORICAL, NUMERIC, split
from bakeoff.windows import ALL_WINDOWS

NAME = "autogluon"
ZONE = "us-central1-a"
MACHINE = "e2-standard-8"
USD_PER_HOUR = 0.27  # approximate on-demand e2-standard-8 price (compute only)
BUCKET = f"{PROJECT}-bakeoff"
SA = f"bakeoff-pipeline@{PROJECT}.iam.gserviceaccount.com"
PREFIX = "autogluon"
TS_LIMIT_S, TAB_LIMIT_S = 360, 360
VM = "bakeoff-autogluon"

STARTUP = """#!/bin/bash
set -uxo pipefail
exec > >(tee -a /var/log/bakeoff.log) 2>&1
shutdown -h +170   # safety net: power off after ~3h even if the driver never returns
B={bucket}/{prefix}
fail() {{ gcloud storage cp /var/log/bakeoff.log gs://$B/output/FAILED.log; exit 1; }}
apt-get update -y && apt-get install -y python3-venv python3-pip build-essential || fail
python3 -m venv /opt/ag && source /opt/ag/bin/activate
pip install -U pip wheel || fail
pip install torch --index-url https://download.pytorch.org/whl/cpu || fail
pip install "autogluon.timeseries>=1.2,<2" "autogluon.tabular>=1.2,<2" pyarrow || fail
mkdir -p /work && cd /work
gcloud storage cp -r "gs://$B/input/*" . || fail
python autogluon_job.py || fail
gcloud storage cp -r out/* gs://$B/output/ || fail
gcloud storage cp /var/log/bakeoff.log gs://$B/output/run.log
echo ok > DONE && gcloud storage cp DONE gs://$B/output/DONE
"""


def _sh(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(args, capture_output=True, text=True, check=False)


def _upload_inputs(bucket: storage.Bucket, preset: str, ts_limit: int, run_b: bool) -> None:
    demand = read_table("daily_category_demand")
    train, test = split(read_table("repeat_purchase"))
    cols = ["user_id", *NUMERIC, *CATEGORICAL, "label"]
    rep = pd.concat([train[cols].assign(split="train"), test[cols].assign(split="test")])
    windows = [{"name": w.name, "origin": str(w.origin), "test_start": str(w.test_start),
                "test_end": str(w.test_end)} for w in ALL_WINDOWS]
    settings = {"horizon": HORIZON, "ts_metric": "WAPE", "ts_time_limit_s": ts_limit, "ts_preset": preset,
                "tab_time_limit_s": TAB_LIMIT_S, "run_b": run_b}
    with tempfile.TemporaryDirectory() as tmp:
        t = Path(tmp)
        demand.assign(ds=pd.to_datetime(demand["ds"])).to_parquet(t / "demand.parquet", index=False)
        rep.to_parquet(t / "repeat.parquet", index=False)
        (t / "windows.json").write_text(json.dumps(windows))
        (t / "settings.json").write_text(json.dumps(settings))
        files = {"demand.parquet": t / "demand.parquet", "repeat.parquet": t / "repeat.parquet",
                 "windows.json": t / "windows.json", "settings.json": t / "settings.json",
                 "autogluon_job.py": Path(__file__).with_name("autogluon_job.py")}
        for name, path in files.items():
            bucket.blob(f"{PREFIX}/input/{name}").upload_from_filename(str(path))
    for old in bucket.list_blobs(prefix=f"{PREFIX}/output/"):
        old.delete()


def _create_vm() -> None:
    script = Path(tempfile.mkdtemp()) / "startup.sh"
    script.write_text(STARTUP.format(bucket=f"{BUCKET}", prefix=PREFIX))
    r = _sh("gcloud", "compute", "instances", "create", VM, f"--project={PROJECT}", f"--zone={ZONE}",
            f"--machine-type={MACHINE}", "--image-family=debian-12", "--image-project=debian-cloud",
            "--boot-disk-size=60GB", f"--service-account={SA}", "--scopes=cloud-platform",
            f"--metadata-from-file=startup-script={script}", "--labels=purpose=bakeoff")
    if r.returncode:
        raise RuntimeError(f"VM creation failed: {r.stderr[-600:]}")


def _delete_vm() -> None:
    _sh("gcloud", "compute", "instances", "delete", VM, f"--project={PROJECT}", f"--zone={ZONE}", "--quiet")


def _vm_exists() -> bool:
    r = _sh("gcloud", "compute", "instances", "list", f"--project={PROJECT}", f"--filter=name={VM}",
            "--format=value(status)")
    return bool(r.stdout.strip())


def run(max_minutes: int = 100, preset: str = "medium_quality", ts_limit: int = TS_LIMIT_S,
        name: str = NAME, run_b: bool = True) -> None:
    bucket = storage.Client(project=PROJECT).bucket(BUCKET)
    _upload_inputs(bucket, preset, ts_limit, run_b)
    t0 = time.time()
    _create_vm()
    print("VM created; waiting for the job (install takes ~10 min)...", flush=True)
    try:
        while time.time() - t0 < max_minutes * 60:
            time.sleep(45)
            if bucket.blob(f"{PREFIX}/output/DONE").exists():
                break
            if bucket.blob(f"{PREFIX}/output/FAILED.log").exists():
                log = bucket.blob(f"{PREFIX}/output/FAILED.log").download_as_text()[-3000:]
                raise RuntimeError(f"AutoGluon job failed on the VM. Log tail:\n{log}")
            if not _vm_exists():
                raise RuntimeError("VM disappeared before finishing")
        else:
            raise TimeoutError("AutoGluon job did not finish in time")
    finally:
        _delete_vm()
        print(f"VM deleted after {(time.time() - t0) / 60:.1f} min", flush=True)
    wall = time.time() - t0
    out = RESULTS_DIR / ("autogluon_out" if name == NAME else f"autogluon_out_{name}")
    out.mkdir(parents=True, exist_ok=True)
    for blob in bucket.list_blobs(prefix=f"{PREFIX}/output/"):
        blob.download_to_filename(str(out / Path(blob.name).name))
    meta = json.loads((out / "meta.json").read_text())
    cost = wall / 3600 * USD_PER_HOUR
    share = cost / (len(ALL_WINDOWS) + (1 if run_b else 0))
    for w in ALL_WINDOWS:
        save_forecasts(name, w.name, pd.read_parquet(out / f"forecast_{w.name}.parquet"))
        record(name, "A", w.name, meta["timings"][f"A_{w.name}"], share,
               f"{MACHINE} VM, AutoGluon {meta['autogluon_version']}, preset={preset}, limit={ts_limit}s, "
               f"best={meta['ts_best'][w.name]['model']}")
    if run_b:
        scores_dir = RESULTS_DIR / "scores"
        scores_dir.mkdir(exist_ok=True)
        pd.read_parquet(out / "scores.parquet").to_parquet(scores_dir / f"{name}.parquet", index=False)
        record(name, "B", "-", meta["timings"]["B"], share, f"{MACHINE} VM, best={meta['tab_best']}")
    print(f"Done: wall {wall / 60:.1f} min, est. VM cost ${cost:.2f}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "delete-vm"])
    ap.add_argument("--preset", default="medium_quality")
    ap.add_argument("--ts-limit", type=int, default=TS_LIMIT_S, help="seconds per backtest window")
    ap.add_argument("--name", default=NAME, help="contender name for the saved results")
    ap.add_argument("--skip-b", action="store_true", help="forecasting only")
    ap.add_argument("--max-minutes", type=int, default=100)
    args = ap.parse_args()
    if args.cmd == "delete-vm":
        _delete_vm()
    else:
        run(args.max_minutes, args.preset, args.ts_limit, args.name, not args.skip_b)


if __name__ == "__main__":
    main()
