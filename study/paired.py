"""Paired bootstrap tests for the scaling study (the decision rule fixed in docs/study_plan.md).

    uv run python -m study.paired
Writes results/study/paired_tests.csv. For every pair of contenders that ran on the SAME cell (same task and size, same fixed
test set; for forecasting the same series and the same windows) the SAME resampled test rows (or zones) are used for both,
so the interval is on the DIFFERENCE. A difference counts as real only if the 95% interval excludes zero AND the relative
gain is at least 2%; everything else is a tie.
"""
import itertools

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from bakeoff.config import RESULTS_DIR

from .config import PRED_DIR, SIZES, TARGET
from .io import load

OUT = RESULTS_DIR / "study" / "paired_tests.csv"
MAIN = ["autogluon", "autogluon_best", "traditional", "vertex_automl", "bqml"]
FC_MODELS = [*MAIN, "mean_28", "snaive_7"]
N_BOOT_TAB, N_BOOT_FC, MIN_REL = 300, 2000, 0.02
HIGHER_BETTER = {"reg": False, "clf": True, "fc": False}


def verdict(a: str, b: str, lo: float, hi: float, rel: float) -> str:
    """lo/hi: interval of (a better than b) so positive means a wins. rel: relative gain of a over b."""
    if lo > 0 and rel >= MIN_REL:
        return f"{a} better"
    if hi < 0 and rel <= -MIN_REL:
        return f"{b} better"
    if lo > 0 or hi < 0:
        return "tie (interval excludes 0, gain < 2%)"
    return "tie (interval includes 0)"


def rows_for(task: str, size: str, point: dict, boots: dict) -> list[dict]:
    out = []
    for a, b in itertools.combinations(sorted(point), 2):
        hb = HIGHER_BETTER[task]
        d = (boots[a] - boots[b]) if hb else (boots[b] - boots[a])     # positive = a better
        rel = ((point[a] - point[b]) if hb else (point[b] - point[a])) / abs(point[b])
        lo, hi = np.quantile(d, [0.025, 0.975])
        out.append({"task": task, "size": size, "a": a, "b": b, "metric_a": point[a], "metric_b": point[b],
                    "gain_a_over_b": rel, "diff_lo": lo, "diff_hi": hi, "verdict": verdict(a, b, lo, hi, rel)})
    return out


def tabular() -> list[dict]:
    rows = []
    for task in ("reg", "clf"):
        y = load(f"{task}_test")[TARGET[task]].to_numpy(float)
        preds = {}
        for p in sorted(PRED_DIR.glob(f"{task}__*.parquet")):
            _, contender, size = p.stem.split("__")
            if contender in MAIN:
                preds[(contender, size)] = pd.read_parquet(p)["pred"].to_numpy(float)
        metric = (lambda yy, pp: average_precision_score(yy, pp)) if task == "clf" else (lambda yy, pp: float(np.abs(yy - pp).mean()))
        point = {k: metric(y, p) for k, p in preds.items()}
        boots = {k: np.empty(N_BOOT_TAB) for k in preds}
        for i in range(N_BOOT_TAB):                      # one set of resampled rows shared by every contender
            idx = np.random.default_rng(1000 + i).integers(0, len(y), len(y))
            for k, p in preds.items():
                boots[k][i] = metric(y[idx], p[idx])
            if i % 50 == 0:
                print(f"{task}: bootstrap {i}/{N_BOOT_TAB}", flush=True)
        for size in SIZES:
            ks = [k for k in preds if k[1] == size]
            if len(ks) > 1:
                rows += rows_for(task, size, {k[0]: point[k] for k in ks}, {k[0]: boots[k] for k in ks})
    return rows


def forecasts() -> list[dict]:
    per = pd.read_csv(RESULTS_DIR / "study" / "forecast_per_series.csv")
    rows = []
    for size, d in per.groupby("size"):
        d = d[d["model"].isin(FC_MODELS)]
        common = set.intersection(*[set(x["window"]) for _, x in d.groupby("model")])
        d = d[d["window"].isin(common)]
        g = d.groupby(["model", "category"]).agg(err=("abs_err", "sum"), act=("sum_actual", "sum")).reset_index()
        zones = sorted(set.intersection(*[set(x["category"]) for _, x in g.groupby("model")]))
        err = {m: x.set_index("category").loc[zones, "err"].to_numpy() for m, x in g.groupby("model")}
        act = {m: x.set_index("category").loc[zones, "act"].to_numpy() for m, x in g.groupby("model")}
        point = {m: err[m].sum() / act[m].sum() for m in err}
        boots = {m: np.empty(N_BOOT_FC) for m in err}
        for i in range(N_BOOT_FC):
            idx = np.random.default_rng(2000 + i).integers(0, len(zones), len(zones))
            for m in err:
                boots[m][i] = err[m][idx].sum() / act[m][idx].sum()
        rows += rows_for("fc", str(size), point, boots)
    return rows


def main() -> None:
    df = pd.DataFrame(tabular() + forecasts())
    df.to_csv(OUT, index=False)
    pd.set_option("display.width", 250, "display.max_rows", 500)
    show = df.assign(gain=(df["gain_a_over_b"] * 100).round(1))[["task", "size", "a", "b", "gain", "diff_lo", "diff_hi", "verdict"]]
    print(show.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
