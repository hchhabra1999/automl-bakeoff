"""Phase 4: where do models win and lose, and what do they use?

Outputs (results/): explain_task_b.csv, segments_task_b.csv, slices_task_a_category.csv,
stress_daily.csv. Feature importance here is permutation importance (drop in PR-AUC when a feature
is shuffled), a model-agnostic method, plus AutoGluon's own and Vertex's attributions when present.
"""
import pandas as pd
from sklearn.inspection import permutation_importance

from . import mlops
from .baselines import BASELINES
from .bq import read_table
from .config import RESULTS_DIR
from .evaluate import load_contender_forecasts
from .leaderboard import REFERENCE, REGULAR, contenders_with_forecasts
from .task_a import wide_demand
from .task_b import split
from .windows import STRESS_WINDOW


def task_b_importance() -> pd.DataFrame:
    train, test = split(read_table("repeat_purchase"))
    model = mlops.build_model().fit(train[mlops.FEATURES], train["label"])
    r = permutation_importance(model, test[mlops.FEATURES], test["label"], scoring="average_precision",
                               n_repeats=5, random_state=0, n_jobs=1)
    out = pd.DataFrame({"feature": mlops.FEATURES, "hist_gb_perm_pr_auc_drop": r.importances_mean})
    ag = RESULTS_DIR / "autogluon_out" / "importance.csv"
    if ag.exists():
        out = out.merge(pd.read_csv(ag)[["feature", "importance"]].rename(
            columns={"importance": "autogluon_perm_pr_auc_drop"}), on="feature", how="left")
    vx = RESULTS_DIR / "vertex_attributions.csv"
    if vx.exists():
        out = out.merge(pd.read_csv(vx), on="feature", how="left")
    return out.sort_values("hist_gb_perm_pr_auc_drop", ascending=False).reset_index(drop=True)


def task_b_segments(model_scores: str = "logreg_log") -> pd.DataFrame:
    """Calibration by days_since_signup quintile: predicted vs actual repeat rate on the test set."""
    _, test = split(read_table("repeat_purchase"))
    s = pd.read_parquet(RESULTS_DIR / "scores" / f"{model_scores}.parquet")
    m = test[["user_id", "label", "days_since_signup"]].merge(s, on="user_id")
    m["segment"] = pd.qcut(m["days_since_signup"], 5, duplicates="drop")
    g = m.groupby("segment", observed=True).agg(n=("label", "size"), actual=("label", "mean"),
                                                predicted=("score", "mean")).reset_index()
    g["segment"] = g["segment"].astype(str)
    g["model"] = model_scores
    return g


def task_a_category_slices(per_series: pd.DataFrame) -> pd.DataFrame:
    reg = per_series[per_series["window"].isin(REGULAR)]
    agg = reg.groupby(["model", "category"]).apply(
        lambda x: pd.Series({"wape": x["abs_err"].sum() / x["sum_actual"].sum(),
                             "units": x["sum_actual"].sum(), "intermittent": bool(x["intermittent"].any())}),
        include_groups=False).reset_index()
    ref = agg[agg["model"] == REFERENCE].set_index("category")["wape"]
    agg["delta_vs_ref"] = agg["wape"] - agg["category"].map(ref)
    return agg


def stress_daily(wide: pd.DataFrame) -> pd.DataFrame:
    """Daily total actual vs forecast over the Black Friday stress window, per model."""
    w = STRESS_WINDOW
    days = pd.date_range(w.test_start, w.test_end)
    train = wide.loc[: pd.Timestamp(w.origin)]
    rows = [{"model": "actual", "ds": d, "units": wide.loc[d].sum()} for d in days]
    for name, fn in BASELINES.items():
        tot = sum(fn(train[c].to_numpy(), w.horizon) for c in wide.columns)
        rows += [{"model": name, "ds": d, "units": float(v)} for d, v in zip(days, tot, strict=True)]
    for c in contenders_with_forecasts():
        f = load_contender_forecasts(c)
        f = f[f["window"] == w.name]
        if f.empty:
            continue
        f = f.assign(ds=pd.to_datetime(f["ds"]).dt.normalize(), yhat=f["yhat"].clip(lower=0))
        tot = f.groupby("ds")["yhat"].sum().reindex(days)
        rows += [{"model": c, "ds": d, "units": float(v)} for d, v in tot.items()]
    return pd.DataFrame(rows)


def main() -> None:
    RESULTS_DIR.mkdir(exist_ok=True)
    wide = wide_demand(read_table("daily_category_demand"))
    per_series = pd.read_csv(RESULTS_DIR / "all_task_a_per_series.csv")
    task_b_importance().to_csv(RESULTS_DIR / "explain_task_b.csv", index=False)
    task_b_segments().to_csv(RESULTS_DIR / "segments_task_b.csv", index=False)
    task_a_category_slices(per_series).to_csv(RESULTS_DIR / "slices_task_a_category.csv", index=False)
    sd = stress_daily(wide)
    sd.to_csv(RESULTS_DIR / "stress_daily.csv", index=False)
    act = sd[sd["model"] == "actual"].set_index("ds")["units"]
    peak = act.sort_values().index[-3:]
    print("== Task B importance (PR-AUC drop when shuffled)")
    print(pd.read_csv(RESULTS_DIR / "explain_task_b.csv").round(4).head(8).to_string(index=False))
    print("\n== Task B calibration by days_since_signup quintile (logreg_log)")
    print(pd.read_csv(RESULTS_DIR / "segments_task_b.csv").round(3).to_string(index=False))
    print(f"\n== Black Friday stress: forecast / actual on the 3 peak days {[str(d.date()) for d in peak]}")
    for m, g in sd[sd["model"] != "actual"].groupby("model"):
        f = g.set_index("ds")["units"]
        print(f"  {m:14s} {f.loc[peak].sum() / act.loc[peak].sum():.2f}x   whole window {f.sum() / act.sum():.2f}x")
    cat = pd.read_csv(RESULTS_DIR / "slices_task_a_category.csv")
    print("\n== categories where each contender is worse than the 28-day mean (count of 26) and worst category")
    for m, g in cat[~cat["model"].isin([REFERENCE])].groupby("model"):
        worst = g.sort_values("delta_vs_ref").iloc[-1]
        print(f"  {m:14s} worse in {(g['delta_vs_ref'] > 0).sum():2d}/26; worst: {worst['category']} (+{worst['delta_vs_ref']:.2f} WAPE)")


if __name__ == "__main__":
    main()
