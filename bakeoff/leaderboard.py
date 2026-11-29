"""Builds the cross-contender leaderboards from forecast/score files and the cost ledger."""
import numpy as np
import pandas as pd

from .bq import read_table
from .config import RESULTS_DIR
from .evaluate import FORECAST_DIR, load_contender_forecasts, score_forecast_frame
from .task_a import run_baselines, wide_demand
from .task_b import add_log_features, score_task_b, split

REGULAR = ["W1", "W2", "W3"]
REFERENCE = "mean_28"          # strongest baseline on regular windows; contenders are compared to it
BASELINE_NAMES = {"mean_28", "snaive_7", "logreg_raw", "logreg_log"}
DISPLAY = {
    "mean_28": "Baseline: 28-day mean", "snaive_7": "Baseline: seasonal naive",
    "logreg_raw": "Baseline: logreg (raw)", "logreg_log": "Baseline: logreg (log)",
    "bqml": "BigQuery ML", "vertex_automl": "Vertex AI AutoML",
    "autogluon": "AutoGluon", "autogluon_bq": "AutoGluon (best_quality, 15 min/window)", "traditional_ml": "Traditional ML (scikit-learn)",
    "pipeline_champion": "Pipeline champion (HistGB, registered)",
}


def contenders_with_forecasts() -> list[str]:
    return sorted({p.stem.split("__")[0] for p in FORECAST_DIR.glob("*__*.parquet")})


def collect_task_a(wide: pd.DataFrame) -> pd.DataFrame:
    frames = [run_baselines(wide)]
    for c in contenders_with_forecasts():
        frames.append(score_forecast_frame(wide, load_contender_forecasts(c), c))
    return pd.concat(frames, ignore_index=True)


def _pooled_wape(df: pd.DataFrame) -> float:
    return df["abs_err"].sum() / df["sum_actual"].sum()


def headline_a(per_series: pd.DataFrame, n_boot: int = 300, seed: int = 0) -> pd.DataFrame:
    """Per model: mean pooled WAPE over regular windows with a bootstrap CI (resampling categories),
    paired difference vs the reference baseline, STRESS WAPE, coverage and bias."""
    rng = np.random.default_rng(seed)
    cats = np.array(sorted(per_series["category"].unique()))
    draws = rng.integers(0, len(cats), (n_boot, len(cats)))
    models = sorted(per_series["model"].unique())

    def boot(model: str) -> np.ndarray:
        d = per_series[(per_series["model"] == model) & per_series["window"].isin(REGULAR)]
        ae = d.pivot(index="category", columns="window", values="abs_err").loc[cats]
        sa = d.pivot(index="category", columns="window", values="sum_actual").loc[cats]
        return np.array([(ae.to_numpy()[i].sum(0) / sa.to_numpy()[i].sum(0)).mean() for i in draws])

    boots = {m: boot(m) for m in models}
    ref_reg = per_series[(per_series["model"] == REFERENCE) & per_series["window"].isin(REGULAR)]
    ref_point = ref_reg.groupby("window").apply(_pooled_wape, include_groups=False).mean()
    rows = []
    for m in models:
        reg = per_series[(per_series["model"] == m) & per_series["window"].isin(REGULAR)]
        by_w = reg.groupby("window").apply(_pooled_wape, include_groups=False)
        stress = per_series[(per_series["model"] == m) & (per_series["window"] == "STRESS")]
        lo, hi = np.quantile(boots[m], [0.025, 0.975])
        diff = boots[m] - boots[REFERENCE]
        dlo, dhi = np.quantile(diff, [0.025, 0.975])
        dense = reg[~reg["intermittent"]]
        rows.append({
            "model": m, "wape_regular": by_w.mean(), "wape_ci_lo": lo, "wape_ci_hi": hi,
            "wape_window_std": by_w.std(ddof=0),
            "wape_dense": _pooled_wape(dense), "wape_intermittent": _pooled_wape(reg[reg["intermittent"]]),
            "delta_vs_ref": by_w.mean() - ref_point, "delta_ci_lo": dlo, "delta_ci_hi": dhi,
            "wape_stress": _pooled_wape(stress), "mean_mase": reg["mase"].mean(),
            "pooled_bias": ((1 + reg["bias"]) * reg["sum_actual"]).sum() / reg["sum_actual"].sum() - 1,
            "coverage80": reg["coverage80"].mean(),
        })
    return pd.DataFrame(rows).sort_values("wape_regular").reset_index(drop=True)


def collect_task_b() -> pd.DataFrame:
    df = add_log_features(read_table("repeat_purchase"))
    train, test = split(df)
    base = float(train["label"].mean())
    rows = []
    for p in sorted((RESULTS_DIR / "scores").glob("*.parquet")):
        rows.append({"model": p.stem, **score_task_b(pd.read_parquet(p), test, base)})
    return pd.DataFrame(rows).sort_values("pr_auc", ascending=False).reset_index(drop=True)


def cost_table() -> pd.DataFrame:
    path = RESULTS_DIR / "runs.csv"
    if not path.exists():
        return pd.DataFrame(columns=["contender", "task", "wall_seconds", "est_cost_usd"])
    led = pd.read_csv(path)  # every run counts: re-runs are real spend
    return led.groupby(["contender", "task"], as_index=False)[["wall_seconds", "est_cost_usd"]].sum()


def main() -> None:
    wide = wide_demand(read_table("daily_category_demand"))
    per_series = collect_task_a(wide)
    per_series.to_csv(RESULTS_DIR / "all_task_a_per_series.csv", index=False)
    a = headline_a(per_series)
    a.to_csv(RESULTS_DIR / "leaderboard_a.csv", index=False)
    b = collect_task_b()
    b.to_csv(RESULTS_DIR / "leaderboard_b.csv", index=False)
    c = cost_table()
    c.to_csv(RESULTS_DIR / "cost.csv", index=False)
    pd.set_option("display.width", 200)
    print("== Task A (mean pooled WAPE on W1-W3, lower is better)")
    print(a[["model", "wape_regular", "wape_ci_lo", "wape_ci_hi", "delta_vs_ref", "delta_ci_lo",
             "delta_ci_hi", "wape_stress", "pooled_bias", "coverage80"]].round(3).to_string(index=False))
    print("\n== Task B (test set, higher PR-AUC is better)")
    print(b[["model", "pr_auc", "pr_auc_lo", "pr_auc_hi", "roc_auc", "lift_top10", "brier",
             "mean_predicted"]].round(3).to_string(index=False))
    print("\n== Cost / time")
    print(c.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
