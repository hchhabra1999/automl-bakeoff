import numpy as np
import pandas as pd

from study import metrics, models


def _frame(n=600, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({
        "hour": rng.integers(0, 24, n), "dow": rng.integers(1, 8, n), "month": rng.integers(1, 11, n),
        "trip_distance": rng.gamma(2, 1.5, n), "passenger_count": rng.integers(1, 5, n), "fare_amount": rng.gamma(3, 5, n),
        "pickup_location_id": rng.choice([str(i) for i in range(300)], n), "dropoff_location_id": rng.choice([str(i) for i in range(300)], n),
        "rate_code": rng.choice(["1", "2"], n), "vendor_id": rng.choice(["1", "2"], n)})


def test_categories_cap_levels_and_align_test_to_train_levels():
    tr, te = _frame(2000), _frame(300, seed=1)
    a, b = models.as_categories(tr, te)
    assert len(a["pickup_location_id"].cat.categories) <= models.MAX_LEVELS
    assert list(a["pickup_location_id"].cat.categories) == list(b["pickup_location_id"].cat.categories)
    assert b["pickup_location_id"].isna().sum() == 0            # unseen levels fall into 'other', never NaN


def test_regression_metrics_and_bootstrap_cover_the_point_value():
    rng = np.random.default_rng(0)
    y = rng.normal(15, 5, 3000)
    p = y + rng.normal(0, 2, 3000)
    out = metrics.score("reg", y, p, n_boot=100)
    v, lo, hi = out["mae"]
    assert lo <= v <= hi and 1.0 < v < 2.5 and out["r2"][0] > 0.8


def test_classification_metrics_run():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 2000)
    p = np.clip(y * 0.5 + rng.random(2000) * 0.5, 0, 1)
    out = metrics.score("clf", y, p, n_boot=50)
    assert out["roc_auc"][0] > 0.85 and set(out) == {"pr_auc", "roc_auc", "log_loss", "brier"}


def test_traditional_model_beats_mean_baseline_on_learnable_signal():
    tr, te = _frame(4000), _frame(1000, seed=2)
    y_tr = tr["trip_distance"].to_numpy() * 4 + np.random.default_rng(3).normal(0, 1, len(tr))
    y_te = te["trip_distance"].to_numpy() * 4
    pred, info = models.traditional("reg", tr, y_tr, te, n_configs=2)
    base, _ = models.baseline("reg", tr, y_tr, te)
    assert np.abs(pred - y_te).mean() < np.abs(base - y_te).mean() * 0.5 and "config" in info


def test_ag_manifest_covers_every_cell_with_sane_limits(monkeypatch):
    from study import ag_vm
    zones = pd.DataFrame({"category": [str(i) for i in range(95)], "ds": pd.Timestamp("2019-01-01"), "units": 1})
    monkeypatch.setattr(ag_vm, "load_daily", lambda: zones)
    m = ag_vm.build_manifest(include_ts=True)
    tab = [c for c in m["cells"] if c["kind"] == "tab"]
    assert len(tab) == 2 * (4 + 2)                                   # 2 tasks x (4 medium sizes + 2 best_quality sizes)
    assert {(c["task"], c["size"], c["name"]) for c in tab} >= {("reg", "10m", "autogluon"), ("clf", "1m", "autogluon_best")}
    assert [c["size"] for c in m["cells"] if c["kind"] == "ts"] == ["10", "30", "95"]
    assert {len(v) for v in m["zones"].values()} == {10, 30, 95}
    assert set(m["zones"]["10"]) <= set(m["zones"]["30"]) <= set(m["zones"]["95"])   # nested subsets
    assert 3 < ag_vm.planned_seconds(m) / 3600 < 4.5


def test_bqml_cost_estimate_matches_the_phase1_measurement():
    from study import bqml
    # phase 1: 50,801 rows x 200 iterations billed 43.4 GB (about $13.56)
    assert abs(bqml.estimate_usd(50_801, 200) - 13.56) / 13.56 < 0.15
    assert bqml.estimate_usd(1_000, 30) == bqml.FLOOR_USD                           # small cells are floored: they were under-estimated
    # measured later: cost is flat from 10k to 10M rows (3M probe $10.13, 10M run $5.44 at list price), so the estimate must be
    # non-decreasing in size and cover the largest measured cell, not grow linearly
    assert bqml.estimate_usd(10_000_000) >= bqml.estimate_usd(1_000_000) >= bqml.estimate_usd(100_000)
    assert bqml.estimate_usd(10_000_000) >= 10.13


def test_vertex_commit_reserves_cost_in_the_ledger(tmp_path, monkeypatch):
    from bakeoff import budget, ledger
    from study import vertex
    monkeypatch.setattr(ledger, "LEDGER", tmp_path / "runs.csv")
    monkeypatch.setattr(vertex, "record", lambda *a, **k: ledger.record(*a, **k))
    path = tmp_path / "runs.csv"
    real_require = budget.require                                  # pin the cap so the test does not depend on the live CAP_USD
    monkeypatch.setattr(budget, "require", lambda est, what, *a, **k: real_require(est, what, *a, cap=115.0, **k))
    monkeypatch.setattr(budget, "phase_spent_usd",
                        lambda *a, **k: float(pd.read_csv(path)["est_cost_usd"].sum()) if path.exists() else 0.0)
    for cell in ("reg_100k", "reg_1m", "clf_1m", "fc_95"):
        vertex.commit(cell)                                        # four launches fit under the cap...
    spent = float(pd.read_csv(tmp_path / "runs.csv")["est_cost_usd"].sum())
    assert abs(spent - 4 * (vertex.NODE_HOUR_USD + vertex.BATCH_USD)) < 1e-6
    for _ in range(2):
        try:
            vertex.commit("reg_1m")
        except budget.BudgetError:
            return
    raise AssertionError("budget guard never refused, even after committing past the cap")
