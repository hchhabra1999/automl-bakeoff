"""Naive forecasters every AutoML contender must beat."""
import numpy as np


def seasonal_naive(train, horizon: int, season: int = 7) -> np.ndarray:
    """Repeat the last `season` observed values across the horizon."""
    t = np.asarray(train, float)
    if len(t) < season:
        raise ValueError("need at least one full season of history")
    reps = -(-horizon // season)  # ceil
    return np.tile(t[-season:], reps)[:horizon]


def mean_last_n(train, horizon: int, n: int = 28) -> np.ndarray:
    """Flat forecast equal to the mean of the last n observations."""
    t = np.asarray(train, float)
    return np.full(horizon, t[-n:].mean())


BASELINES = {
    "snaive_7": lambda train, h: seasonal_naive(train, h, 7),
    "mean_28": lambda train, h: mean_last_n(train, h, 28),
}
