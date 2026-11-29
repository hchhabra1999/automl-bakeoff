"""Direct multi-horizon feature builder for the traditional-ML forecaster.

One pooled model is trained over many historical forecast origins i and horizons h = 1..H. Features for
(origin i, horizon h, category c) use ONLY values at or before i; the target is the value at j = i + h.
`Y_hist` must end at the window origin, so nothing after it can leak in.
"""
import numpy as np
import pandas as pd

HORIZON = 28
MIN_HISTORY = 56
FEATURES = ["category", "h", "dow", "month", "last", "m7", "m14", "m28", "m56", "ratio_7_28",
            "ratio_28_56", "seasonal_lag", "seasonal_lag2"]


def _rolling_mean(Y: np.ndarray, w: int) -> np.ndarray:
    """out[i] = mean(Y[i-w+1 .. i]); NaN where the window is incomplete."""
    cs = np.vstack([np.zeros((1, Y.shape[1])), np.cumsum(Y, axis=0)])
    out = np.full(Y.shape, np.nan)
    out[w - 1:] = (cs[w:] - cs[:-w]) / w
    return out


def _block(Y, means, i_idx, h, start, n_cat):
    """Feature matrix for origins i_idx at horizon h (one row per origin x category)."""
    j = i_idx + h
    k = -(-h // 7)                              # ceil(h/7): most recent same weekday at or before the origin
    s1, s2 = j - 7 * k, j - 7 * (k + 1)
    n = len(i_idx)
    cats = np.tile(np.arange(n_cat), n)
    rows = np.repeat(i_idx, n_cat)
    tdates = pd.to_datetime(start) + pd.to_timedelta(np.repeat(j, n_cat), unit="D")
    m7, m14, m28, m56 = (means[w][i_idx].reshape(-1) for w in (7, 14, 28, 56))
    s2v = np.where(s2[:, None] >= 0, Y[np.clip(s2, 0, None)], np.nan).reshape(-1)
    return pd.DataFrame({
        "category": cats, "h": h, "dow": tdates.dayofweek.to_numpy(), "month": tdates.month.to_numpy(),
        "last": Y[i_idx].reshape(-1), "m7": m7, "m14": m14, "m28": m28, "m56": m56,
        "ratio_7_28": m7 / (m28 + 0.5), "ratio_28_56": m28 / (m56 + 0.5),
        "seasonal_lag": Y[s1].reshape(-1), "seasonal_lag2": s2v,
        "i": rows, "j": np.repeat(j, n_cat),
    })


def build(Y_hist: np.ndarray, start, horizon: int = HORIZON, min_history: int = MIN_HISTORY):
    """Return (train_rows, predict_rows). train_rows has features + 'y' (target) + 'i','j' indices;
    predict_rows are the origin L = len(Y_hist)-1 for h = 1..horizon (no target)."""
    Y = np.asarray(Y_hist, float)
    L, n_cat = len(Y) - 1, Y.shape[1]
    means = {w: _rolling_mean(Y, w) for w in (7, 14, 28, 56)}
    train = []
    for h in range(1, horizon + 1):
        i_idx = np.arange(min_history - 1, L - h + 1)
        if len(i_idx) == 0:
            continue
        b = _block(Y, means, i_idx, h, start, n_cat)
        b["y"] = Y[i_idx + h].reshape(-1)
        train.append(b)
    pred = [_block(Y, means, np.array([L]), h, start, n_cat) for h in range(1, horizon + 1)]
    return pd.concat(train, ignore_index=True), pd.concat(pred, ignore_index=True)
