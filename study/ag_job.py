"""Runs ON the VM (self-contained). Executes a manifest of AutoGluon cells, each in its own process so
peak memory is measured per cell.

  data/<table>/*.parquet   tabular samples        taxi_daily.parquet   (ds, category, units)
  manifest.json            {"cells": [...], "features": ..., "target": ..., "zones": ..., "windows": ...}
  out/preds/<task>__<name>__<size>.{parquet,json}     out/forecasts/<size>/<name>__<W>.parquet + <name>.json
"""
import json
import resource
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

DATA, OUT = Path("data"), Path("out")


def load(table: str) -> pd.DataFrame:
    return pd.concat([pd.read_parquet(s) for s in sorted((DATA / table).glob("*.parquet"))], ignore_index=True)


def peak_gb() -> float:   # Linux reports KB
    return max(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss) / 1e6


def run_tab(cell: dict, m: dict) -> dict:
    from autogluon.tabular import TabularPredictor
    task, size = cell["task"], cell["size"]
    feats, target = m["features"][task], m["target"][task]
    train, test = load(f"{task}_train_{size}"), load(f"{task}_test")
    for c in m["categorical"]:
        train[c], test[c] = train[c].astype(str), test[c].astype(str)
    t0 = time.time()
    pred = TabularPredictor(label=target, problem_type="regression" if task == "reg" else "binary",
                            eval_metric="mean_absolute_error" if task == "reg" else "average_precision",
                            path=f"ag_{task}_{size}_{cell['name']}", verbosity=1)
    pred.fit(train[feats + [target]], presets=cell["preset"], time_limit=cell["time_limit"])
    p = pred.predict(test[feats]) if task == "reg" else pred.predict_proba(test[feats])[1]
    secs = time.time() - t0
    (OUT / "preds").mkdir(parents=True, exist_ok=True)
    stem = f"{task}__{cell['name']}__{size}"
    pd.DataFrame({"pred": np.asarray(p, float)}).to_parquet(OUT / "preds" / f"{stem}.parquet", index=False)
    meta = {"contender": cell["name"], "task": task, "size": size, "n_train": len(train), "seconds": secs,
            "peak_rss_gb": peak_gb(), "info": {"best": str(pred.leaderboard(silent=True).iloc[0]["model"]),
                                              "preset": cell["preset"], "time_limit": cell["time_limit"]}}
    (OUT / "preds" / f"{stem}.json").write_text(json.dumps(meta))
    return meta


def run_ts(cell: dict, m: dict) -> dict:
    from autogluon.timeseries import TimeSeriesDataFrame, TimeSeriesPredictor
    size = cell["size"]
    daily = pd.read_parquet("taxi_daily.parquet")
    daily = daily[daily["category"].isin(m["zones"][size])]
    (OUT / "forecasts" / size).mkdir(parents=True, exist_ok=True)
    t0, best = time.time(), {}
    for w in m["windows"]:
        d = daily[pd.to_datetime(daily["ds"]) <= pd.Timestamp(w["origin"])].rename(
            columns={"category": "item_id", "ds": "timestamp", "units": "target"})
        data = TimeSeriesDataFrame.from_data_frame(d, id_column="item_id", timestamp_column="timestamp")
        pr = TimeSeriesPredictor(prediction_length=m["horizon"], target="target", eval_metric="WAPE",
                                 quantile_levels=[0.1, 0.9], path=f"ag_ts_{size}_{w['name']}", verbosity=1)
        pr.fit(data, presets=cell["preset"], time_limit=cell["time_limit"])
        f = pr.predict(data).reset_index()
        pd.DataFrame({"category": f["item_id"], "ds": f["timestamp"], "yhat": f["mean"], "yhat_lo": f["0.1"],
                      "yhat_hi": f["0.9"]}).to_parquet(OUT / "forecasts" / size / f"{cell['name']}__{w['name']}.parquet", index=False)
        best[w["name"]] = str(pr.leaderboard(silent=True).iloc[0]["model"])
    meta = {"contender": cell["name"], "size": size, "n_series": len(m["zones"][size]), "seconds": time.time() - t0,
            "peak_rss_gb": peak_gb(), "info": {"best": best, "preset": cell["preset"], "time_limit": cell["time_limit"]}}
    (OUT / "forecasts" / size / f"{cell['name']}.json").write_text(json.dumps(meta))
    return meta


def main() -> None:
    m = json.loads(Path("manifest.json").read_text())
    if len(sys.argv) > 2 and sys.argv[1] == "--cell":
        cell = json.loads(sys.argv[2])
        meta = run_tab(cell, m) if cell["kind"] == "tab" else run_ts(cell, m)
        print(f"CELL DONE {cell} {meta['seconds']:.0f}s peak {meta['peak_rss_gb']:.1f} GB", flush=True)
        return
    for cell in m["cells"]:
        r = subprocess.run([sys.executable, __file__, "--cell", json.dumps(cell)], check=False)
        print(f"cell {cell} exit {r.returncode}", flush=True)
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
