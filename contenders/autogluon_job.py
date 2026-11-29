"""Runs ON the VM (self-contained, no bakeoff imports). Inputs/outputs are plain files.

  in:  demand.parquet (ds, category, units)  repeat.parquet (user_id, split, features..., label)
       windows.json ([{name, origin, test_start, test_end}])  settings.json
  out: forecast_<W>.parquet, scores.parquet, importance.csv, meta.json
"""
import json
import time
from pathlib import Path

import pandas as pd

IN, OUT = Path("."), Path("out")
OUT.mkdir(exist_ok=True)
cfg = json.loads((IN / "settings.json").read_text())
meta = {"started": time.time(), "timings": {}}


def task_a() -> None:
    from autogluon.timeseries import TimeSeriesDataFrame, TimeSeriesPredictor
    demand = pd.read_parquet(IN / "demand.parquet")
    demand["ds"] = pd.to_datetime(demand["ds"])
    for w in json.loads((IN / "windows.json").read_text()):
        t0 = time.time()
        d = demand[demand["ds"] <= pd.Timestamp(w["origin"])].rename(
            columns={"category": "item_id", "ds": "timestamp", "units": "target"})
        data = TimeSeriesDataFrame.from_data_frame(d, id_column="item_id", timestamp_column="timestamp")
        metric = cfg["ts_metric"]
        try:
            predictor = TimeSeriesPredictor(prediction_length=cfg["horizon"], target="target",
                                            eval_metric=metric, quantile_levels=[0.1, 0.9],
                                            path=f"ag_ts_{w['name']}", verbosity=2)
        except Exception:  # noqa: BLE001 - older versions may lack the WAPE metric
            metric = "MASE"
            predictor = TimeSeriesPredictor(prediction_length=cfg["horizon"], target="target",
                                            eval_metric=metric, quantile_levels=[0.1, 0.9],
                                            path=f"ag_ts_{w['name']}", verbosity=2)
        predictor.fit(data, presets=cfg.get("ts_preset", "medium_quality"), time_limit=cfg["ts_time_limit_s"])
        pred = predictor.predict(data).reset_index()
        out = pd.DataFrame({"category": pred["item_id"], "ds": pred["timestamp"], "yhat": pred["mean"],
                            "yhat_lo": pred["0.1"], "yhat_hi": pred["0.9"]})
        out.to_parquet(OUT / f"forecast_{w['name']}.parquet", index=False)
        board = predictor.leaderboard(silent=True)
        meta.setdefault("ts_best", {})[w["name"]] = {"model": str(board.iloc[0]["model"]), "metric": metric}
        meta["timings"][f"A_{w['name']}"] = time.time() - t0
        print(f"window {w['name']} done in {time.time() - t0:.0f}s, best={board.iloc[0]['model']}", flush=True)


def task_b() -> None:
    from autogluon.tabular import TabularPredictor
    t0 = time.time()
    df = pd.read_parquet(IN / "repeat.parquet")
    feats = [c for c in df.columns if c not in ("user_id", "split", "label")]
    train = df[df["split"] == "train"][feats + ["label"]]
    test = df[df["split"] == "test"]
    predictor = TabularPredictor(label="label", problem_type="binary", eval_metric="average_precision",
                                 path="ag_tab", verbosity=2)
    predictor.fit(train, presets="medium_quality", time_limit=cfg["tab_time_limit_s"])
    proba = predictor.predict_proba(test[feats])
    pd.DataFrame({"user_id": test["user_id"].to_numpy(), "score": proba[1].to_numpy()}).to_parquet(
        OUT / "scores.parquet", index=False)
    imp = predictor.feature_importance(test[feats + ["label"]], time_limit=180)
    imp.reset_index().rename(columns={"index": "feature"}).to_csv(OUT / "importance.csv", index=False)
    meta["tab_best"] = str(predictor.leaderboard(silent=True).iloc[0]["model"])
    meta["timings"]["B"] = time.time() - t0
    print(f"task B done in {time.time() - t0:.0f}s, best={meta['tab_best']}", flush=True)


if __name__ == "__main__":
    import autogluon.core as agc
    meta["autogluon_version"] = agc.__version__
    if cfg.get("run_a", True):
        task_a()
    if cfg.get("run_b", True):
        task_b()
    meta["total_seconds"] = time.time() - meta["started"]
    (OUT / "meta.json").write_text(json.dumps(meta, indent=2))
    print("ALL DONE", flush=True)
