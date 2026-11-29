"""Create nested train samples and a fixed test set per task in BigQuery, export them to GCS as parquet.

    uv run python -m study.build_samples
Cost: scans of taxi_clean (about 2-3 GB each, free tier). Samples are nested: a bigger sample contains every
smaller one, because rows are chosen by a stable hash bucket below a threshold.
"""
from google.cloud import bigquery

from .config import FEATURES, GCS_PREFIX, PROJECT, SIZES, STUDY_DATASET, TARGET, TEST_ROWS

POOLS = {"reg": "TRUE", "clf": "low_tip IS NOT NULL"}


def main() -> None:
    bq = bigquery.Client(project=PROJECT)
    ds = f"{PROJECT}.{STUDY_DATASET}"
    report = []
    for task, cond in POOLS.items():
        counts = {r.split: r.n for r in bq.query(
            f"SELECT split, COUNT(*) n FROM `{ds}.taxi_clean` WHERE {cond} GROUP BY split").result()}
        cols = ", ".join([*FEATURES[task], TARGET[task]])
        jobs = {f"{task}_test": ("test", TEST_ROWS)} | {f"{task}_train_{k}": ("train", n) for k, n in SIZES.items()}
        for table, (split, n) in jobs.items():
            threshold = max(1, round(n / counts[split] * 1_000_000))
            bq.query(f"""CREATE OR REPLACE TABLE `{ds}.{table}` AS
                         SELECT {cols} FROM `{ds}.taxi_clean`
                         WHERE split = '{split}' AND {cond} AND bucket < {threshold}""").result()
            rows = bq.get_table(f"{ds}.{table}").num_rows
            bq.extract_table(f"{ds}.{table}", f"{GCS_PREFIX}/{table}/part-*.parquet",
                             job_config=bigquery.ExtractJobConfig(destination_format="PARQUET")).result()
            report.append((table, rows))
            print(f"{table:16s} requested {n:>10,}  actual {rows:>10,}", flush=True)


if __name__ == "__main__":
    main()
