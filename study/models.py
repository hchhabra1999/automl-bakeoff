"""Baselines and the hand-built (traditional) model for the tabular scaling study."""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import average_precision_score, mean_absolute_error
from sklearn.preprocessing import StandardScaler

from contenders.traditional_ml import sample_configs

from .config import CATEGORICAL

MAX_LEVELS = 250                     # HistGradientBoosting supports at most 255 levels per categorical feature
SEARCH_ROWS = 500_000                # hyperparameters are tuned on at most this many rows, then refit on all
GRID_TAB = {"learning_rate": [0.05, 0.1, 0.2], "max_leaf_nodes": [31, 63, 127], "l2_regularization": [0.0, 1.0, 10.0],
            "min_samples_leaf": [20, 100, 500], "max_iter": [100, 300, 600]}
NUMERIC_LINEAR = {"reg": ["trip_distance", "hour", "dow", "passenger_count"],
                  "clf": ["trip_distance", "fare_amount", "hour", "dow", "passenger_count"]}


def as_categories(train: pd.DataFrame, test: pd.DataFrame):
    """Cast categoricals to pandas category dtype with the TRAIN levels (rare levels share one bucket)."""
    tr, te = train.copy(), test.copy()
    for c in CATEGORICAL:
        keep = tr[c].astype(str).value_counts().index[:MAX_LEVELS - 1]
        levels = [*sorted(keep), "other"]
        for df in (tr, te):
            s = df[c].astype(str)
            df[c] = pd.Categorical(s.where(s.isin(keep), "other"), categories=levels)
    return tr, te


def baseline(task: str, Xtr, ytr, Xte) -> tuple[np.ndarray, dict]:
    if task == "reg":
        return np.full(len(Xte), float(np.mean(ytr))), {"name": "mean"}
    return np.full(len(Xte), float(np.mean(ytr))), {"name": "base_rate"}


def linear_baseline(task: str, Xtr, ytr, Xte) -> tuple[np.ndarray, dict]:
    cols = NUMERIC_LINEAR[task]
    scaler = StandardScaler().fit(Xtr[cols])
    a, b = scaler.transform(Xtr[cols]), scaler.transform(Xte[cols])
    if task == "reg":
        return LinearRegression().fit(a, ytr).predict(b), {"name": "linear"}
    return LogisticRegression(max_iter=300).fit(a, ytr).predict_proba(b)[:, 1], {"name": "logistic"}


def _make(task: str, cfg: dict, seed: int = 0):
    common = {"categorical_features": "from_dtype", "early_stopping": False, "random_state": seed}
    if task == "reg":
        return HistGradientBoostingRegressor(**common, **cfg)
    return HistGradientBoostingClassifier(**common, **cfg)


def traditional(task: str, Xtr, ytr, Xte, n_configs: int = 6) -> tuple[np.ndarray, dict]:
    """Hand-built workflow: gradient boosting with a small random hyperparameter search on a subsample."""
    Xtr, Xte = as_categories(Xtr, Xte)
    rng = np.random.default_rng(0)
    idx = rng.permutation(len(Xtr))[:SEARCH_ROWS]
    cut = int(len(idx) * 0.85)
    fit_i, val_i = idx[:cut], idx[cut:]
    best, best_score = None, None
    for cfg in sample_configs(n_configs, grid=GRID_TAB):
        c = dict(cfg)
        if task == "reg":
            c["loss"] = "squared_error"
        m = _make(task, c).fit(Xtr.iloc[fit_i], ytr[fit_i])
        if task == "reg":
            s = -mean_absolute_error(ytr[val_i], m.predict(Xtr.iloc[val_i]))
        else:
            s = average_precision_score(ytr[val_i], m.predict_proba(Xtr.iloc[val_i])[:, 1])
        if best_score is None or s > best_score:
            best, best_score = c, s
    final = _make(task, best).fit(Xtr, ytr)
    pred = final.predict(Xte) if task == "reg" else final.predict_proba(Xte)[:, 1]
    return pred, {"name": "traditional", "config": best, "search_rows": len(idx)}
