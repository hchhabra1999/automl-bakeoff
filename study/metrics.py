"""Accuracy metrics with bootstrap intervals for the scaling study (fixed 200k-row test sets)."""
import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score


def regression_values(y, p) -> dict:
    e = np.asarray(p, float) - np.asarray(y, float)
    sse, sst = float((e ** 2).sum()), float(((y - np.mean(y)) ** 2).sum())
    return {"mae": float(np.abs(e).mean()), "rmse": float(np.sqrt((e ** 2).mean())), "r2": 1 - sse / sst}


def classification_values(y, p) -> dict:
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    return {"pr_auc": float(average_precision_score(y, p)), "roc_auc": float(roc_auc_score(y, p)),
            "log_loss": float(log_loss(y, p)), "brier": float(brier_score_loss(y, p))}


def score(task: str, y, p, n_boot: int = 100, seed: int = 0) -> dict:
    """Point values plus 95% bootstrap intervals (resampling test rows). Returns {metric: (value, lo, hi)}."""
    y, p = np.asarray(y), np.asarray(p, float)
    fn = regression_values if task == "reg" else classification_values
    keys = ["mae", "rmse", "r2"] if task == "reg" else ["pr_auc", "roc_auc", "log_loss", "brier"]
    point = fn(y, p)
    draws = np.random.default_rng(seed).integers(0, len(y), (n_boot, len(y)))
    boots = [fn(y[i], p[i]) for i in draws]
    out = {}
    for k in keys:
        lo, hi = np.quantile([b[k] for b in boots], [0.025, 0.975])
        out[k] = (point[k], float(lo), float(hi))
    return out
