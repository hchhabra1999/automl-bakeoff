"""Turn all study cell outputs into scaling tables.

    uv run python -m study.aggregate
Writes results/study/scaling_tabular.csv and scaling_forecast.csv. Tabular: accuracy with 95% bootstrap intervals
(resampling the 200k test rows), plus time, peak memory and cost per cell. Forecast: pooled WAPE with intervals
(resampling zones), MASE, bias and 80%-interval coverage.
"""
import json

import numpy as np
import pandas as pd

from bakeoff.config import RESULTS_DIR
from bakeoff.evaluate import score_series  # noqa: F401  (documented dependency of forecast scoring)

from .config import PRED_DIR, SIZES
from .forecast import OUT as FC_OUT
from .forecast import SERIES_SIZES, WINDOWS, score_all
from .io import load
from .metrics import score

OUT_DIR = RESULTS_DIR / "study"


def tabular() -> pd.DataFrame:
    rows, truth = [], {}
    for meta_path in sorted(PRED_DIR.glob("*.json")):
        meta = json.loads(meta_path.read_text())
        task = meta["task"]
        if task not in truth:
            from .config import TARGET
            truth[task] = load(f"{task}_test")[TARGET[task]].to_numpy()
        pred = pd.read_parquet(meta_path.with_suffix(".parquet"))["pred"].to_numpy(float)
        assert len(pred) == len(truth[task]), f"{meta_path.stem}: prediction length mismatch"
        r = {"task": task, "contender": meta["contender"], "size": meta["size"], "n_train": meta["n_train"],
             "seconds": meta["seconds"], "peak_rss_gb": meta.get("peak_rss_gb"), "cost_usd": meta.get("cost_usd", 0.0)}
        for k, (v, lo, hi) in score(task, truth[task], pred).items():
            r[k], r[f"{k}_lo"], r[f"{k}_hi"] = v, lo, hi
        rows.append(r)
    df = pd.DataFrame(rows)
    order = {s: i for i, s in enumerate(SIZES)}
    return df.sort_values(["task", "contender", "size"], key=lambda c: c.map(order) if c.name == "size" else c).reset_index(drop=True)


def forecast(n_boot: int = 300) -> pd.DataFrame:
    per = score_all()
    if per.empty:
        return per
    per.to_csv(OUT_DIR / "forecast_per_series.csv", index=False)
    # Apples to apples: within a size, score every contender on the SAME windows only (those every contender has).
    common = {}
    for size, d in per.groupby("size"):
        sets = [set(x["window"]) for _, x in d.groupby("model")]
        common[size] = sorted(set.intersection(*sets))
        dropped = sorted(set.union(*sets) - set(common[size]))
        if dropped:
            print(f"NOTE forecast size {size}: windows {dropped} dropped for ALL contenders (not every contender has them); "
                  f"scoring on {common[size]} only")
    per = per[per.apply(lambda r: r["window"] in common[r["size"]], axis=1)]
    rng = np.random.default_rng(0)
    rows = []
    for (size, model), d in per.groupby(["size", "model"]):
        g = d.groupby("category").agg(abs_err=("abs_err", "sum"), act=("sum_actual", "sum"), fc=("sum_fc", "sum"),
                                      mase=("mase", "mean"), cov=("coverage80", "mean"))
        n = len(g)
        boots = [g["abs_err"].to_numpy()[i].sum() / g["act"].to_numpy()[i].sum()
                 for i in rng.integers(0, n, (n_boot, n))]
        lo, hi = np.quantile(boots, [0.025, 0.975])
        meta_path = FC_OUT / size / f"{model}.json"
        meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
        rows.append({"size": size, "n_series": n, "contender": model, "windows": "+".join(common[size]),
                     "wape": g["abs_err"].sum() / g["act"].sum(),
                     "wape_lo": lo, "wape_hi": hi, "mase": g["mase"].mean(), "bias": g["fc"].sum() / g["act"].sum() - 1,
                     "coverage80": g["cov"].mean(), "seconds": meta.get("seconds"), "peak_rss_gb": meta.get("peak_rss_gb"),
                     "cost_usd": meta.get("cost_usd", 0.0)})
    return pd.DataFrame(rows).sort_values(["contender", "n_series"]).reset_index(drop=True)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t = tabular()
    t.to_csv(OUT_DIR / "scaling_tabular.csv", index=False)
    f = forecast()
    f.to_csv(OUT_DIR / "scaling_forecast.csv", index=False)
    pd.set_option("display.width", 220)
    for task, col in (("reg", "mae"), ("clf", "pr_auc")):
        d = t[t["task"] == task]
        if not d.empty:
            print(f"\n== {task}: {col} by contender x size")
            print(d.pivot(index="contender", columns="size", values=col)[[s for s in SIZES if s in set(d["size"])]].round(4).to_string())
    print("\n== HEAD-TO-HEAD at 1M training rows (same train sample, same fixed test set, same scorer)")
    for task, col in (("reg", "mae"), ("clf", "pr_auc")):
        d = t[(t["task"] == task) & (t["size"] == "1m")].set_index("contender")
        if d.empty:
            continue
        cols = [col, f"{col}_lo", f"{col}_hi", "seconds", "cost_usd"] + (["rmse"] if task == "reg" else ["log_loss"])
        print(f"-- {task} (headline metric: {col}; "
              f"{'lower' if task == 'reg' else 'higher'} is better)")
        print(d[cols].round(4).to_string())
    print("NOTES: vertex_automl fits on 80% of the 1M rows supplied (its own 80/10/10 split); autogluon/bqml/traditional fit on "
          "100%. Budgets differ by design (Vertex 1 node-hour, autogluon 900s medium / 1200s best, bqml 30 iterations, "
          "traditional 6-config search): read accuracy together with seconds and cost_usd. Vertex and autogluon optimise MAE / "
          "PR-AUC directly; bqml and traditional regression train on squared error.")
    if not f.empty:
        print("\n== forecast WAPE by contender x number of series")
        print(f.pivot(index="contender", columns="n_series", values="wape").round(4).to_string())
    _ = (SERIES_SIZES, WINDOWS)


if __name__ == "__main__":
    main()
