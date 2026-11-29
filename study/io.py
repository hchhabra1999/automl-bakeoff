"""Load the exported study samples (parquet shards, sorted by name so row order is identical everywhere)."""
from pathlib import Path

import pandas as pd

from .config import DATA_DIR, FEATURES, TARGET


def load(table: str, data_dir: Path = DATA_DIR) -> pd.DataFrame:
    shards = sorted((data_dir / table).glob("*.parquet"))
    if not shards:
        raise FileNotFoundError(f"no parquet shards for {table} in {data_dir}")
    return pd.concat([pd.read_parquet(s) for s in shards], ignore_index=True)


def xy(df: pd.DataFrame, task: str):
    return df[FEATURES[task]], df[TARGET[task]].to_numpy()
