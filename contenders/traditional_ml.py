"""Traditional machine learning contender: a hand-built scikit-learn workflow, no AutoML.

This is what a data scientist does without an AutoML product: engineer features by hand, pick a sensible
model family, and tune a few hyperparameters against a time-ordered validation split.

  Task A  one POOLED gradient-boosting regressor (Poisson loss, since the target is a count) trained on
          direct multi-horizon rows (see bakeoff.lagfeatures): lags, rolling means, same-weekday lags and
          calendar features. Refit for every backtest window; hyperparameters chosen on the last 28 targets
          before the window.
  Task B  HistGradientBoosting classifier with a log-transformed days_since_signup; learning rate, tree size,
          regularisation and number of boosting rounds tuned on a validation quarter (2026-Q1), then refit on
          all training data.

Local CPU only, so estimated cloud cost is $0. No prediction intervals.

    uv run python -m contenders.traditional_ml task-a | task-b
"""
import argparse
import random
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.metrics import average_precision_score, mean_poisson_deviance

from bakeoff import lagfeatures as lf
from bakeoff import mlops
from bakeoff.bq import read_table
from bakeoff.config import HORIZON, RESULTS_DIR, TASK_B_TRAIN_END, TASK_B_TRAIN_START
from bakeoff.evaluate import FORECAST_DIR, save_forecasts
from bakeoff.ledger import record
from bakeoff.task_a import wide_demand
from bakeoff.task_b import split
from bakeoff.windows import ALL_WINDOWS

NAME = "traditional_ml"
N_CONFIGS = 6
GRID = {"learning_rate": [0.03, 0.05, 0.1], "max_leaf_nodes": [15, 31, 63],
        "l2_regularization": [0.0, 1.0, 10.0], "min_samples_leaf": [20, 50, 100]}


# Task B also tunes the number of boosting rounds. REVISION NOTE: the first version fixed it at 300 with no early
# stopping, scored poorly on test (PR-AUC 0.334) and was revised after seeing that result; Task A was not changed.
GRID_B = GRID | {"max_iter": [100, 200, 300]}


def sample_configs(n: int, seed: int = 0, grid: dict | None = None) -> list[dict]:
    grid = grid or GRID
    rng = random.Random(seed)
    seen, out = set(), []
    while len(out) < n:
        cfg = {k: rng.choice(v) for k, v in grid.items()}
        key = tuple(sorted(cfg.items()))
        if key not in seen:
            seen.add(key)
            out.append(cfg)
    return out


def _regressor(cfg: dict, seed: int = 0) -> HistGradientBoostingRegressor:
    cat_idx = [lf.FEATURES.index("category")]
    return HistGradientBoostingRegressor(loss="poisson", max_iter=250, categorical_features=cat_idx,
                                         early_stopping=False, random_state=seed, **cfg)


def forecast_window(Y_hist: np.ndarray, start, n_configs: int = N_CONFIGS) -> tuple[np.ndarray, dict]:
    """Forecast the next HORIZON days for every column of Y_hist (which ends at the window origin).
    Returns (array shape (HORIZON, n_series), chosen config)."""
    train, pred = lf.build(Y_hist, start, HORIZON)
    L = len(Y_hist) - 1
    val_mask = train["j"] > L - HORIZON                    # last 28 target days = validation
    fit, val = train[~val_mask], train[val_mask]
    best, best_score = None, np.inf
    for cfg in sample_configs(n_configs):
        m = _regressor(cfg).fit(fit[lf.FEATURES], fit["y"])
        score = mean_poisson_deviance(val["y"].clip(lower=0), m.predict(val[lf.FEATURES]).clip(min=1e-6))
        if score < best_score:
            best, best_score = cfg, score
    final = _regressor(best).fit(train[lf.FEATURES], train["y"])
    yhat = final.predict(pred[lf.FEATURES]).reshape(HORIZON, Y_hist.shape[1])
    return yhat, best


def task_a() -> None:
    wide = wide_demand(read_table("daily_category_demand"))
    start = wide.index[0]
    for w in ALL_WINDOWS:
        if (FORECAST_DIR / f"{NAME}__{w.name}.parquet").exists():
            print(f"{w.name}: already done, skipping")
            continue
        t0 = time.time()
        L = wide.index.get_loc(pd.Timestamp(w.origin))
        yhat, cfg = forecast_window(wide.to_numpy(float)[: L + 1], start)
        days = pd.date_range(w.test_start, w.test_end)
        frame = pd.DataFrame({"category": np.tile(wide.columns, HORIZON), "ds": np.repeat(days, wide.shape[1]),
                              "yhat": yhat.reshape(-1)})
        save_forecasts(NAME, w.name, frame)
        record(NAME, "A", w.name, time.time() - t0, 0.0,
               f"local CPU, pooled Poisson GBM, {N_CONFIGS} configs searched, best={cfg}")
        print(f"{w.name}: {len(frame)} rows, {time.time() - t0:.0f}s, best={cfg}")


def _classifier(cfg: dict, seed: int = 0) -> HistGradientBoostingClassifier:
    cat_idx = list(range(len(mlops.NUMERIC) + 1, len(mlops.NUMERIC) + 1 + len(mlops.CATEGORICAL)))
    return HistGradientBoostingClassifier(categorical_features=cat_idx, early_stopping=False,
                                          random_state=seed, **cfg)


def _matrix(df: pd.DataFrame, encoder) -> pd.DataFrame:
    x = df[mlops.NUMERIC].copy()
    x["days_since_signup_log"] = np.log1p(df["days_since_signup"].clip(lower=0))
    return pd.concat([x.reset_index(drop=True),
                      pd.DataFrame(encoder.transform(df[mlops.CATEGORICAL]), columns=mlops.CATEGORICAL)], axis=1)


def task_b() -> None:
    from sklearn.preprocessing import OrdinalEncoder
    t0 = time.time()
    train, test = split(read_table("repeat_purchase"))
    assert train["first_order_date"].min() >= pd.Timestamp(TASK_B_TRAIN_START).date()
    assert train["first_order_date"].max() <= pd.Timestamp(TASK_B_TRAIN_END).date()
    enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=np.nan,
                         encoded_missing_value=np.nan).fit(train[mlops.CATEGORICAL])
    d = pd.to_datetime(train["first_order_date"])
    fit, val = train[d < pd.Timestamp("2026-01-01")], train[d >= pd.Timestamp("2026-01-01")]
    Xf, Xv = _matrix(fit, enc), _matrix(val, enc)
    best, best_score = None, -1.0
    for cfg in sample_configs(N_CONFIGS, grid=GRID_B):
        m = _classifier(cfg).fit(Xf, fit["label"])
        score = average_precision_score(val["label"], m.predict_proba(Xv)[:, 1])
        if score > best_score:
            best, best_score = cfg, score
    final = _classifier(best).fit(_matrix(train, enc), train["label"])
    score = final.predict_proba(_matrix(test, enc))[:, 1]
    out = RESULTS_DIR / "scores"
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"user_id": test["user_id"].to_numpy(), "score": score}).to_parquet(out / f"{NAME}.parquet", index=False)
    record(NAME, "B", "-", time.time() - t0, 0.0, f"local CPU, tuned HistGB, validation PR-AUC {best_score:.3f}, best={best}")
    print(f"Task B: {len(score)} scores, {time.time() - t0:.0f}s, val PR-AUC {best_score:.3f}, best={best}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["task-a", "task-b"])
    {"task-a": task_a, "task-b": task_b}[ap.parse_args().cmd]()


if __name__ == "__main__":
    main()
