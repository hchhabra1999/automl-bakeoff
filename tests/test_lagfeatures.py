import numpy as np

from bakeoff import lagfeatures as lf


def _Y(T=140, C=3, seed=0):
    rng = np.random.default_rng(seed)
    return rng.poisson(5, (T, C)).astype(float)


def test_shapes_and_target_alignment():
    Y = _Y()
    train, pred = lf.build(Y, "2026-01-01", horizon=7)
    L = len(Y) - 1
    assert len(pred) == 7 * Y.shape[1] and (pred["i"] == L).all()
    assert (train["j"] == train["i"] + train["h"]).all() and train["j"].max() <= L
    row = train.iloc[100]
    assert row["y"] == Y[int(row["j"]), int(row["category"])]                       # target is Y[i+h]
    assert row["last"] == Y[int(row["i"]), int(row["category"])]


def test_features_never_use_the_future():
    """Perturbing every value after origin i must not change features of rows with origin <= i."""
    Y = _Y()
    cut = 100
    Y2 = Y.copy()
    Y2[cut + 1:] += 1000
    a, _ = lf.build(Y, "2026-01-01", horizon=14)
    b, _ = lf.build(Y2, "2026-01-01", horizon=14)
    feats = [c for c in lf.FEATURES]
    ra, rb = a[a["i"] <= cut].reset_index(drop=True), b[b["i"] <= cut].reset_index(drop=True)
    assert len(ra) == len(rb) and len(ra) > 0
    np.testing.assert_allclose(ra[feats].to_numpy(float), rb[feats].to_numpy(float), equal_nan=True)


def test_seasonal_lag_is_same_weekday_in_the_past():
    Y = _Y()
    _train, pred = lf.build(Y, "2026-01-01", horizon=14)
    r = pred[(pred["h"] == 10) & (pred["category"] == 1)].iloc[0]
    L = len(Y) - 1
    assert r["seasonal_lag"] == Y[L + 10 - 14, 1] and r["seasonal_lag2"] == Y[L + 10 - 21, 1]
    assert (pred["seasonal_lag"].notna()).all()


def test_task_b_grid_tunes_boosting_rounds_but_task_a_grid_does_not():
    from contenders import traditional_ml as tm
    assert "max_iter" in tm.GRID_B and "max_iter" not in tm.GRID
    cfgs = tm.sample_configs(6, grid=tm.GRID_B)
    assert all("max_iter" in c for c in cfgs) and len({tuple(sorted(c.items())) for c in cfgs}) == 6
