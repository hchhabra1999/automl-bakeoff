import math

import numpy as np

from bakeoff.metrics import bias, lift_at_k, mase, wape, zero_share


def test_wape_and_bias():
    a, f = [10, 10], [8, 14]
    assert wape(a, f) == (2 + 4) / 20
    assert math.isclose(bias(a, f), 22 / 20 - 1)


def test_wape_nan_when_no_demand():
    assert math.isnan(wape([0, 0], [1, 1]))


def test_mase_equals_one_when_forecast_matches_naive_scale():
    train = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14]   # lag-7 diff is always 7
    assert math.isclose(mase([0, 0], [7, 7], train, season=7), 1.0)


def test_mase_nan_for_flat_or_short_history():
    assert math.isnan(mase([1], [1], [5] * 20, season=7))
    assert math.isnan(mase([1], [1], [1, 2, 3], season=7))


def test_zero_share():
    assert zero_share([0, 0, 1, 2]) == 0.5


def test_lift_at_k_perfect_ranking():
    y = np.array([1] * 10 + [0] * 90)
    score = y.astype(float)
    assert math.isclose(lift_at_k(y, score, 0.10), 10.0)


def test_mase_scale_uses_recent_window_only():
    old = [0, 100] * 200                      # huge old swings
    recent = list(range(1, 15))               # lag-7 diff is 7
    train = old + recent
    assert math.isclose(mase([0, 0], [7, 7], train, season=7, scale_window=14), 1.0)


def test_ece_zero_for_calibrated_and_large_for_overconfident():
    from bakeoff.metrics import ece
    rng = np.random.default_rng(0)
    s = rng.random(20000)
    y = (rng.random(20000) < s).astype(int)            # outcomes drawn at exactly the predicted probability
    assert ece(y, s) < 0.02
    assert ece(y, np.clip(s * 0 + 0.95, 0, 1)) > 0.3   # always claims 95%


def test_ks_and_top_k_metrics():
    from bakeoff.metrics import ks_statistic, top_k_precision_recall
    y = np.array([1] * 10 + [0] * 90)
    perfect = y.astype(float)
    assert ks_statistic(y, perfect) == 1.0
    assert top_k_precision_recall(y, perfect, 0.10) == (1.0, 1.0)
    assert top_k_precision_recall(y, 1 - perfect, 0.10) == (0.0, 0.0)


def test_classification_extras_keys_and_ranges():
    from bakeoff.metrics import classification_extras
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 1000)
    out = classification_extras(y, np.clip(y * 0.6 + rng.random(1000) * 0.4, 0, 1))
    assert {"roc_auc", "pr_auc", "ks", "log_loss", "brier", "ece", "precision_top10", "recall_top10"} <= set(out)
    assert out["roc_auc"] > 0.9 and 0 <= out["ece"] <= 1
