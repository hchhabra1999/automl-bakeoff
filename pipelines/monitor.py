"""Feature-drift monitor (PSI) for the repeat-purchase model.

Compares a reference window (last 12 months of the training period) with (a) the most recent real
data and (b) a deliberately perturbed copy of it, so the alert path is demonstrated end to end.
Results go to results/drift_report.csv and the BigQuery table bakeoff_results.drift_report.

    uv run python -m pipelines.monitor
"""
import pandas as pd
from google.cloud import bigquery

from bakeoff.bq import read_table
from bakeoff.config import PROJECT, RESULTS_DIR
from bakeoff.mlops import drift_report

REFERENCE = ("2025-04-01", "2026-03-31")
CURRENT_START = "2026-06-01"
THRESHOLD = 0.25  # PSI above this = major shift


def simulate_drift(df: pd.DataFrame, seed: int = 0) -> pd.DataFrame:
    """Perturb the batch: much newer signups, and a campaign pushing most traffic to Email."""
    out = df.copy()
    out["days_since_signup"] = out["days_since_signup"] * 0.25
    rng = pd.Series(range(len(out))).sample(frac=0.6, random_state=seed).to_numpy()
    out.iloc[rng, out.columns.get_loc("traffic_source")] = "Email"
    return out


def run() -> pd.DataFrame:
    df = read_table("repeat_purchase")
    d = pd.to_datetime(df["first_order_date"])
    ref = df[(d >= REFERENCE[0]) & (d <= REFERENCE[1])]
    cur = df[d >= CURRENT_START]
    reports = []
    for name, batch in [("real_recent", cur), ("simulated_shift", simulate_drift(cur))]:
        rep = drift_report(ref, batch, THRESHOLD)
        rep.insert(0, "scenario", name)
        rep["n_reference"], rep["n_current"] = len(ref), len(batch)
        reports.append(rep)
    out = pd.concat(reports, ignore_index=True)
    out["run_at"] = pd.Timestamp.now(tz="UTC")
    RESULTS_DIR.mkdir(exist_ok=True)
    out.to_csv(RESULTS_DIR / "drift_report.csv", index=False)
    client = bigquery.Client(project=PROJECT)
    client.load_table_from_dataframe(
        out, f"{PROJECT}.bakeoff_results.drift_report",
        job_config=bigquery.LoadJobConfig(write_disposition="WRITE_TRUNCATE")).result()
    return out


def main() -> None:
    out = run()
    for scenario, g in out.groupby("scenario"):
        alerts = g[g["alert"]]
        print(f"\n== {scenario}: {len(alerts)} feature(s) over PSI {THRESHOLD}")
        print(g[["feature", "psi", "alert"]].round(3).to_string(index=False))
    if out["alert"].any():
        print("\nDRIFT ALERT: retrain or investigate (see bakeoff_results.drift_report)")


if __name__ == "__main__":
    main()
