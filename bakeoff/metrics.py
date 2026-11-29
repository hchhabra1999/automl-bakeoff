"""Forecast and classification metrics shared by every contender."""
import numpy as np
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    roc_auc_score,
    roc_curve,
)


def wape(actual, forecast) -> float:
    """Weighted absolute percentage error: sum|a-f| / sum a. NaN if there was no demand."""
    a, f = np.asarray(actual, float), np.asarray(forecast, float)
    denom = a.sum()
    return float(np.abs(a - f).sum() / denom) if denom > 0 else float("nan")


def bias(actual, forecast) -> float:
    """sum(f)/sum(a) - 1. Positive means over-forecasting."""
    a, f = np.asarray(actual, float), np.asarray(forecast, float)
    return float(f.sum() / a.sum() - 1) if a.sum() > 0 else float("nan")


def mase(actual, forecast, train, season: int = 7, scale_window: int = 365) -> float:
    """Mean absolute scaled error.

    Scale = in-sample seasonal-naive MAE over the last `scale_window` days of `train`. A recent
    window matters because volume grew ~14x: scaling by the whole history understates today's noise.
    """
    a, f, t = (np.asarray(x, float) for x in (actual, forecast, train))
    t = t[-scale_window:]
    if len(t) <= season:
        return float("nan")
    scale = np.abs(t[season:] - t[:-season]).mean()
    return float(np.abs(a - f).mean() / scale) if scale > 0 else float("nan")


def zero_share(train) -> float:
    return float((np.asarray(train) == 0).mean())


def lift_at_k(y_true, y_score, k: float = 0.10) -> float:
    """Precision in the top k fraction of scores divided by the overall base rate."""
    y, s = np.asarray(y_true), np.asarray(y_score)
    n_top = max(1, round(len(y) * k))
    top = np.argsort(-s, kind="stable")[:n_top]
    base = y.mean()
    return float(y[top].mean() / base) if base > 0 else float("nan")


def bootstrap_ci(y_true, y_score, fn, n: int = 200, seed: int = 0, alpha: float = 0.05):
    """Percentile bootstrap interval for a metric fn(y, score)."""
    rng = np.random.default_rng(seed)
    y, s = np.asarray(y_true), np.asarray(y_score)
    vals = []
    for _ in range(n):
        idx = rng.integers(0, len(y), len(y))
        if y[idx].min() == y[idx].max():
            continue
        vals.append(fn(y[idx], s[idx]))
    lo, hi = np.quantile(vals, [alpha / 2, 1 - alpha / 2])
    return float(lo), float(hi)


def classification_report(y_true, y_score) -> dict:
    return {
        "pr_auc": float(average_precision_score(y_true, y_score)),
        "roc_auc": float(roc_auc_score(y_true, y_score)),
        "lift_top10": lift_at_k(y_true, y_score, 0.10),
        "base_rate": float(np.mean(y_true)),
    }


def ece(y_true, y_score, bins: int = 10) -> float:
    """Expected calibration error: bin-weighted gap between mean predicted probability and observed rate."""
    y, s = np.asarray(y_true, float), np.asarray(y_score, float)
    idx = np.minimum((s * bins).astype(int), bins - 1)
    total = 0.0
    for b in range(bins):
        mask = idx == b
        if mask.any():
            total += mask.mean() * abs(y[mask].mean() - s[mask].mean())
    return float(total)


def ks_statistic(y_true, y_score) -> float:
    """Largest gap between the true-positive and false-positive rate curves (0 = no separation, 1 = perfect)."""
    fpr, tpr, _ = roc_curve(y_true, y_score)
    return float(np.max(tpr - fpr))


def top_k_precision_recall(y_true, y_score, k: float = 0.10) -> tuple[float, float]:
    """Precision and recall when only the top-k fraction of scores is flagged (a capacity-limited campaign)."""
    y, s = np.asarray(y_true), np.asarray(y_score)
    n_top = max(1, round(len(y) * k))
    top = np.argsort(-s, kind="stable")[:n_top]
    hits = y[top].sum()
    return float(hits / n_top), float(hits / y.sum()) if y.sum() > 0 else float("nan")


def classification_extras(y_true, y_score, k: float = 0.10) -> dict:
    """All Task B scorecard metrics for one set of scores."""
    y, s = np.asarray(y_true), np.clip(np.asarray(y_score, float), 1e-6, 1 - 1e-6)
    prec, rec = top_k_precision_recall(y, s, k)
    return {"roc_auc": float(roc_auc_score(y, s)), "pr_auc": float(average_precision_score(y, s)),
            "ks": ks_statistic(y, s), "log_loss": float(log_loss(y, s)), "brier": float(brier_score_loss(y, s)),
            "ece": ece(y, s), "calibration_gap": float(s.mean() - y.mean()),
            "precision_top10": prec, "recall_top10": rec, "lift_top10": prec / y.mean()}
