"""Task A baselines: 28-day category demand forecasts over the rolling backtest windows."""
import pandas as pd

from .baselines import BASELINES
from .bq import read_table
from .config import HORIZON, RESULTS_DIR
from .evaluate import score_series
from .windows import ALL_WINDOWS


def wide_demand(df: pd.DataFrame) -> pd.DataFrame:
    df = df.assign(ds=pd.to_datetime(df["ds"]))
    return df.pivot(index="ds", columns="category", values="units").sort_index().fillna(0)


def run_baselines(wide: pd.DataFrame, models=BASELINES, windows=ALL_WINDOWS) -> pd.DataFrame:
    rows = []
    for w in windows:
        train = wide.loc[: pd.Timestamp(w.origin)]
        test = wide.loc[pd.Timestamp(w.test_start): pd.Timestamp(w.test_end)]
        assert len(test) == w.horizon, f"{w.name}: expected {w.horizon} test days, got {len(test)}"
        for cat in wide.columns:
            tr, act = train[cat].to_numpy(), test[cat].to_numpy()
            for name, fn in models.items():
                rows.append(score_series(w, cat, name, tr, act, fn(tr, w.horizon)))
    return pd.DataFrame(rows)


def summarise(per_series: pd.DataFrame) -> pd.DataFrame:
    """Pooled WAPE (sum|e| / sum a), mean MASE, pooled bias and interval coverage per window x model x segment."""
    out = []
    for seg, mask in [("all", per_series["intermittent"].notna()),
                      ("dense", ~per_series["intermittent"]),
                      ("intermittent", per_series["intermittent"])]:
        g = per_series[mask].groupby(["window", "model"])
        s = g.apply(lambda x: pd.Series({
            "n_series": x["category"].nunique(),
            "wape": x["abs_err"].sum() / x["sum_actual"].sum(),
            "mean_mase": x["mase"].mean(),
            # bias_i = sum(f_i)/sum(a_i) - 1, so sum(f_i) = (1 + bias_i) * sum(a_i)
            "pooled_bias": ((1 + x["bias"]) * x["sum_actual"]).sum() / x["sum_actual"].sum() - 1,
            "coverage80": x["coverage80"].mean(),
        }), include_groups=False).reset_index()
        s.insert(2, "segment", seg)
        out.append(s)
    return pd.concat(out, ignore_index=True)


def main() -> None:
    wide = wide_demand(read_table("daily_category_demand"))
    per_series = run_baselines(wide)
    summary = summarise(per_series)
    RESULTS_DIR.mkdir(exist_ok=True)
    per_series.to_csv(RESULTS_DIR / "task_a_baselines_per_series.csv", index=False)
    summary.to_csv(RESULTS_DIR / "task_a_baselines_summary.csv", index=False)
    print(f"horizon={HORIZON}d, series={wide.shape[1]}, days={wide.shape[0]}")
    print(summary.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
