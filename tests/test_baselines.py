import numpy as np
import pandas as pd

from bakeoff.baselines import mean_last_n, seasonal_naive
from bakeoff.task_a import run_baselines, summarise
from bakeoff.windows import Window


def test_seasonal_naive_repeats_last_week():
    train = list(range(1, 15))           # last 7 = 8..14
    fc = seasonal_naive(train, 10, 7)
    assert fc.tolist() == [8, 9, 10, 11, 12, 13, 14, 8, 9, 10]


def test_mean_last_n():
    assert mean_last_n([0] * 10 + [10] * 28, 3, 28).tolist() == [10, 10, 10]


def test_perfectly_weekly_series_has_zero_error():
    idx = pd.date_range("2026-01-01", periods=200)
    wide = pd.DataFrame({"A": np.tile(np.arange(1, 8), 30)[:200]}, index=idx)
    w = Window("T", idx[150].date())
    res = run_baselines(wide, windows=[w])
    snaive = res[res["model"] == "snaive_7"].iloc[0]
    assert snaive["wape"] == 0
    assert (summarise(res).query("model == 'snaive_7' and segment == 'all'")["wape"] == 0).all()
