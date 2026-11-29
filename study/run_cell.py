"""Run ONE (contender, task, size) cell in a fresh process so peak memory and time are clean measurements.

    uv run python -m study.run_cell --contender traditional --task reg --size 1m
"""
import argparse
import json
import resource
import time

import pandas as pd

from .config import PRED_DIR
from .io import load, xy
from .models import baseline, linear_baseline, traditional

CONTENDERS = {"baseline": baseline, "linear": linear_baseline, "traditional": traditional}


def run(contender: str, task: str, size: str) -> dict:
    PRED_DIR.mkdir(parents=True, exist_ok=True)
    stem = f"{task}__{contender}__{size}"
    train, test = load(f"{task}_train_{size}"), load(f"{task}_test")
    Xtr, ytr = xy(train, task)
    Xte, _ = xy(test, task)
    t0 = time.time()
    pred, info = CONTENDERS[contender](task, Xtr, ytr, Xte)
    wall = time.time() - t0
    pd.DataFrame({"pred": pred}).to_parquet(PRED_DIR / f"{stem}.parquet", index=False)
    meta = {"contender": contender, "task": task, "size": size, "n_train": len(train), "seconds": wall,
            "peak_rss_gb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9, "info": info, "cost_usd": 0.0}
    (PRED_DIR / f"{stem}.json").write_text(json.dumps(meta, default=str))
    return meta


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--contender", required=True, choices=list(CONTENDERS))
    ap.add_argument("--task", required=True, choices=["reg", "clf"])
    ap.add_argument("--size", required=True)
    a = ap.parse_args()
    m = run(a.contender, a.task, a.size)
    print(f"{a.task} {a.contender} {a.size}: n={m['n_train']:,} {m['seconds']:.0f}s peak {m['peak_rss_gb']:.2f} GB")


if __name__ == "__main__":
    main()
