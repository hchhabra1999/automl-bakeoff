"""Multi-metric scorecard for the four contenders (plus one reference baseline per task).

Task A metrics are computed over the three regular backtest windows pooled, with 95% bootstrap intervals
that resample categories. Task B metrics use the test set, with intervals that resample customers.
Outputs: results/scorecard_a.csv, scorecard_b.csv, scorecard_ops.csv (long format: metric, model, value, lo, hi).
"""
import numpy as np
import pandas as pd

from .bq import read_table
from .config import RESULTS_DIR
from .leaderboard import REGULAR, collect_task_a
from .metrics import classification_extras
from .task_a import wide_demand
from .task_b import split

CONTENDERS = ["vertex_automl", "bqml", "autogluon", "traditional_ml"]
REFERENCE_A, REFERENCE_B = "mean_28", "logreg_log"
N_BOOT = 300
SHORT = {"vertex_automl": "Vertex AutoML", "bqml": "BigQuery ML", "autogluon": "AutoGluon",
         "traditional_ml": "Traditional ML", "mean_28": "28-day mean", "logreg_log": "Logistic regression"}

# key, label, which direction is better ('target80' = closest to the nominal 80%)
A_METRICS = [("wape", "WAPE", "lower"), ("mae", "MAE (units per category-day)", "lower"),
             ("rmse", "RMSE (units)", "lower"), ("mase", "MASE (below 1 beats a naive forecast)", "lower"),
             ("abs_bias", "Absolute bias (systematic over/under-forecast)", "lower"),
             ("coverage", "80% interval coverage", "target80")]
B_METRICS = [("pr_auc", "PR-AUC", "higher"), ("roc_auc", "ROC-AUC", "higher"), ("ks", "KS statistic", "higher"),
             ("log_loss", "Log loss", "lower"), ("brier", "Brier score", "lower"),
             ("ece", "Calibration error (ECE)", "lower"),
             ("precision_top10", "Precision, top 10% contacted", "higher"),
             ("recall_top10", "Recall, top 10% contacted", "higher")]


def _a_values(a: dict) -> dict:
    n, act = a["n"].sum(), a["act"].sum()
    bias = a["fc"].sum() / act - 1
    return {"wape": a["abs_err"].sum() / act, "mae": a["abs_err"].sum() / n, "rmse": float(np.sqrt(a["sq_err"].sum() / n)),
            "mase": float(np.nanmean(a["mase"])), "bias": bias, "abs_bias": abs(bias),
            "coverage": float(np.nanmean(a["cov"])) if not np.isnan(a["cov"]).all() else float("nan")}


def _a_arrays(per_series: pd.DataFrame, model: str) -> dict:
    d = per_series[(per_series["model"] == model) & per_series["window"].isin(REGULAR)]
    g = d.groupby("category").agg(abs_err=("abs_err", "sum"), sq_err=("sq_err", "sum"), n=("n_obs", "sum"),
                                  act=("sum_actual", "sum"), fc=("sum_fc", "sum"), mase=("mase", "mean"),
                                  cov=("coverage80", "mean")).sort_index()
    return {k: g[k].to_numpy(float) for k in g.columns}


def scorecard_a(per_series: pd.DataFrame, seed: int = 0) -> pd.DataFrame:
    models = [*CONTENDERS, REFERENCE_A]
    arrays = {m: _a_arrays(per_series, m) for m in models}
    n_cat = len(arrays[REFERENCE_A]["n"])
    draws = np.random.default_rng(seed).integers(0, n_cat, (N_BOOT, n_cat))
    rows = []
    for m in models:
        point = _a_values(arrays[m])
        boots = [_a_values({k: v[i] for k, v in arrays[m].items()}) for i in draws]
        for key, label, _ in A_METRICS:
            vals = np.array([b[key] for b in boots], float)
            lo, hi = (np.nanquantile(vals, [0.025, 0.975]) if not np.isnan(vals).all() else (np.nan, np.nan))
            rows.append({"metric": key, "label": label, "model": m, "value": point[key], "lo": lo, "hi": hi,
                         "signed": point["bias"] if key == "abs_bias" else np.nan})
    ref_wape = per_series[(per_series["model"] == REFERENCE_A) & per_series["window"].isin(REGULAR)] \
        .groupby("category").apply(lambda x: x["abs_err"].sum() / x["sum_actual"].sum(), include_groups=False)
    for m in models:
        d = per_series[(per_series["model"] == m) & per_series["window"].isin(REGULAR)]
        per_cat = d.groupby("category").apply(lambda x: x["abs_err"].sum() / x["sum_actual"].sum(), include_groups=False)
        per_win = d.groupby("window").apply(lambda x: x["abs_err"].sum() / x["sum_actual"].sum(), include_groups=False)
        rows.append({"metric": "beats_ref", "label": "Categories better than the 28-day mean (of 26)", "model": m,
                     "value": float((per_cat < ref_wape).sum()), "lo": np.nan, "hi": np.nan, "signed": np.nan})
        rows.append({"metric": "window_std", "label": "WAPE spread across the 3 windows (std)", "model": m,
                     "value": float(per_win.std(ddof=0)), "lo": np.nan, "hi": np.nan, "signed": np.nan})
    return pd.DataFrame(rows)


def scorecard_b(seed: int = 0) -> pd.DataFrame:
    _, test = split(read_table("repeat_purchase"))
    y_all = test[["user_id", "label"]].reset_index(drop=True)
    models = [*CONTENDERS, REFERENCE_B]
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(y_all), (N_BOOT, len(y_all)))
    rows = []
    for m in models:
        sc = pd.read_parquet(RESULTS_DIR / "scores" / f"{m}.parquet")
        sc = sc.assign(user_id=pd.to_numeric(sc["user_id"]).astype("int64"))
        merged = y_all.merge(sc, on="user_id", how="left")
        assert not merged["score"].isna().any(), f"{m}: missing scores"
        y, s = merged["label"].to_numpy(), merged["score"].to_numpy(float)
        point = classification_extras(y, s)
        boots = [classification_extras(y[i], s[i]) for i in draws]
        for key, label, _ in B_METRICS:
            vals = np.array([b[key] for b in boots], float)
            lo, hi = np.nanquantile(vals, [0.025, 0.975])
            rows.append({"metric": key, "label": label, "model": m, "value": point[key], "lo": lo, "hi": hi,
                         "signed": np.nan})
        rows.append({"metric": "calibration_gap", "label": "Mean predicted minus actual repeat rate", "model": m,
                     "value": point["calibration_gap"], "lo": np.nan, "hi": np.nan, "signed": np.nan})
    return pd.DataFrame(rows)


# What each product offers, as configured in THIS project (facts, not rankings).
OPS = {
    "vertex_automl": {"runs_on": "Managed Vertex AI (Google Cloud)", "you_engineer_features": "No",
                      "intervals": "Supported, not configured here (point forecasts only)",
                      "explainability": "Feature attributions available, not run here"},
    "bqml": {"runs_on": "Inside BigQuery (SQL)", "you_engineer_features": "No",
             "intervals": "Yes (ARIMA_PLUS), but badly overconfident here",
             "explainability": "Global explain enabled on the boosted tree"},
    "autogluon": {"runs_on": "A Compute Engine VM that I created and deleted", "you_engineer_features": "No",
                  "intervals": "Yes (quantile forecasts), well calibrated here",
                  "explainability": "Permutation feature importance computed"},
    "traditional_ml": {"runs_on": "Local CPU (scikit-learn)", "you_engineer_features": "Yes: lags, rolling means, log transform",
                       "intervals": "No (point forecasts only)", "explainability": "Any model-agnostic method (permutation importance)"},
}


def ops_table() -> pd.DataFrame:
    cost = pd.read_csv(RESULTS_DIR / "cost.csv") if (RESULTS_DIR / "cost.csv").exists() else pd.DataFrame()
    rows = []
    for m in CONTENDERS:
        r = {"model": m, **OPS[m]}
        for task in ("A", "B"):
            c = cost[(cost["contender"] == m) & (cost["task"] == task)]
            r[f"minutes_{task}"] = float(c["wall_seconds"].sum() / 60) if len(c) else np.nan
            r[f"cost_{task}"] = float(c["est_cost_usd"].sum()) if len(c) else np.nan
        rows.append(r)
    return pd.DataFrame(rows)


def main() -> None:
    wide = wide_demand(read_table("daily_category_demand"))
    per_series = collect_task_a(wide)
    a, b, ops = scorecard_a(per_series), scorecard_b(), ops_table()
    a.to_csv(RESULTS_DIR / "scorecard_a.csv", index=False)
    b.to_csv(RESULTS_DIR / "scorecard_b.csv", index=False)
    ops.to_csv(RESULTS_DIR / "scorecard_ops.csv", index=False)
    pd.set_option("display.width", 220)
    for name, df in (("Task A (regular windows pooled)", a), ("Task B (test set)", b)):
        print(f"\n== {name}")
        print(df.pivot(index="label", columns="model", values="value")[[*CONTENDERS, REFERENCE_A if name.startswith("Task A") else REFERENCE_B]].round(3).to_string())


if __name__ == "__main__":
    main()
