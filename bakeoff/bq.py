"""Thin BigQuery reader with a local parquet cache (auth via Application Default Credentials)."""
import db_dtypes  # noqa: F401  registers the 'dbdate' dtype so cached parquet can be read back
import pandas as pd
from google.cloud import bigquery

from .config import CACHE_DIR, DATASET, PROJECT
from .dtypes import normalize_dtypes


def read_table(name: str, refresh: bool = False) -> pd.DataFrame:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    path = CACHE_DIR / f"{name}.parquet"
    if path.exists() and not refresh:
        return normalize_dtypes(pd.read_parquet(path))
    client = bigquery.Client(project=PROJECT)
    df = client.query(f"SELECT * FROM `{PROJECT}.{DATASET}.{name}`").to_dataframe()
    df.to_parquet(path, index=False)
    return normalize_dtypes(df)


def qualify_table(table: str, dataset: str = "", project: str = PROJECT) -> str:
    """Vertex batch jobs report the output table as a bare name ('predictions_2026_...'); BigQuery needs
    project.dataset.table. `dataset` may be 'bq://project.dataset' (output_info.bigquery_output_dataset)."""
    table = table.removeprefix("bq://")
    if table.count(".") >= 2:
        return table
    ds = dataset.removeprefix("bq://")
    if ds.count(".") == 1:
        return f"{ds}.{table}"
    if ds:
        return f"{project}.{ds}.{table}"
    if table.count(".") == 1:
        return f"{project}.{table}"
    raise ValueError(f"cannot qualify table {table!r} without a dataset")
