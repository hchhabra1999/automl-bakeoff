"""BigQuery ML contender: ARIMA_PLUS (Task A, refit per window) and boosted trees (Task B).

AUTOML_REGRESSOR/AUTOML_CLASSIFIER are deliberately not used: they run Vertex AutoML under the hood
with a 1 node-hour minimum, which would duplicate the Vertex contender's cost.

    uv run python -m contenders.bqml task-a | task-b
"""
import argparse
import time

import pandas as pd
from google.cloud import bigquery

from bakeoff.config import DATASET, HORIZON, PROJECT, RESULTS_DIR
from bakeoff.evaluate import save_forecasts
from bakeoff.ledger import record
from bakeoff.windows import ALL_WINDOWS

NAME = "bqml"
MODELS = "bakeoff_models"
BQML_USD_PER_TB = 312.5  # on-demand ARIMA_PLUS / boosted tree training price


def _client() -> bigquery.Client:
    return bigquery.Client(project=PROJECT)


def _run(client: bigquery.Client, sql: str):
    job = client.query(sql)
    job.result()
    return job


def task_a() -> None:
    client = _client()
    for w in ALL_WINDOWS:
        t0 = time.time()
        model = f"`{PROJECT}.{MODELS}.arima_{w.name.lower()}`"
        train = _run(client, f"""
            CREATE OR REPLACE MODEL {model}
            OPTIONS(model_type = 'ARIMA_PLUS', time_series_timestamp_col = 'ds',
                    time_series_data_col = 'units', time_series_id_col = 'category',
                    horizon = {HORIZON}, auto_arima = TRUE, data_frequency = 'DAILY')
            AS SELECT TIMESTAMP(ds) AS ds, category, units
               FROM `{PROJECT}.{DATASET}.daily_category_demand`
               WHERE ds <= DATE '{w.origin}'""")
        df = client.query(f"""
            SELECT category, DATE(forecast_timestamp) AS ds, forecast_value AS yhat,
                   prediction_interval_lower_bound AS yhat_lo, prediction_interval_upper_bound AS yhat_hi
            FROM ML.FORECAST(MODEL {model}, STRUCT({HORIZON} AS horizon, 0.8 AS confidence_level))
        """).to_dataframe()
        df["ds"] = pd.to_datetime(df["ds"])
        save_forecasts(NAME, w.name, df)
        cost = (train.total_bytes_billed or 0) / 1e12 * BQML_USD_PER_TB
        record(NAME, "A", w.name, time.time() - t0, cost,
               f"ARIMA_PLUS refit, {df['category'].nunique()} series, billed {train.total_bytes_billed or 0} bytes")
        print(f"{w.name}: {len(df)} forecast rows, {time.time() - t0:.0f}s, ~${cost:.4f}")


def task_b() -> None:
    client = _client()
    t0 = time.time()
    model = f"`{PROJECT}.{MODELS}.repeat_boosted_tree`"
    train = _run(client, f"""
        CREATE OR REPLACE MODEL {model}
        OPTIONS(model_type = 'BOOSTED_TREE_CLASSIFIER', input_label_cols = ['label'],
                data_split_method = 'CUSTOM', data_split_col = 'is_eval',
                max_iterations = 200, early_stop = TRUE, learn_rate = 0.05, subsample = 0.8,
                enable_global_explain = TRUE)
        AS SELECT age, gender, country, traffic_source, days_since_signup, first_order_dow,
                  first_order_month, n_items, order_value, avg_item_price, max_item_price,
                  n_categories, n_brands, women_share, label,
                  first_order_date >= DATE '2026-01-01' AS is_eval
           FROM `{PROJECT}.{DATASET}.repeat_purchase`
           WHERE first_order_date BETWEEN DATE '2022-01-01' AND DATE '2026-03-31'""")
    scores = client.query(f"""
        SELECT user_id, (SELECT p.prob FROM UNNEST(predicted_label_probs) p WHERE p.label = 1) AS score
        FROM ML.PREDICT(MODEL {model},
             (SELECT * FROM `{PROJECT}.{DATASET}.repeat_purchase` WHERE first_order_date > DATE '2026-03-31'))
    """).to_dataframe()
    out = RESULTS_DIR / "scores"
    out.mkdir(parents=True, exist_ok=True)
    scores.to_parquet(out / f"{NAME}.parquet", index=False)
    cost = (train.total_bytes_billed or 0) / 1e12 * BQML_USD_PER_TB
    record(NAME, "B", "-", time.time() - t0, cost, f"boosted tree, billed {train.total_bytes_billed or 0} bytes")
    print(f"Task B: {len(scores)} scores, {time.time() - t0:.0f}s, ~${cost:.4f}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["task-a", "task-b"])
    {"task-a": task_a, "task-b": task_b}[ap.parse_args().cmd]()


if __name__ == "__main__":
    main()
