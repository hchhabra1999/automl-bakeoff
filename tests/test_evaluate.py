import numpy as np
import pandas as pd
import pytest

from bakeoff.evaluate import score_forecast_frame
from bakeoff.windows import Window


def _wide(n=200):
    idx = pd.date_range("2026-01-01", periods=n)
    return pd.DataFrame({"A": np.tile(np.arange(1, 8), 40)[:n]}, index=idx)


def _frame(wide, w, shift=0.0, interval=None):
    days = pd.date_range(w.test_start, w.test_end)
    fc = pd.DataFrame({"category": "A", "ds": days, "yhat": wide.loc[days, "A"].to_numpy() + shift})
    fc["window"] = w.name
    if interval is not None:
        fc["yhat_lo"], fc["yhat_hi"] = fc["yhat"] - interval, fc["yhat"] + interval
    return fc


def test_perfect_forecast_scores_zero_error(monkeypatch):
    wide = _wide()
    w = Window("T", wide.index[150].date())
    monkeypatch.setattr("bakeoff.evaluate.ALL_WINDOWS", [w])
    res = score_forecast_frame(wide, _frame(wide, w), "perfect")
    assert res.iloc[0]["wape"] == 0
    assert np.isnan(res.iloc[0]["coverage80"])


def test_interval_coverage_and_negative_clipping(monkeypatch):
    wide = _wide()
    w = Window("T", wide.index[150].date())
    monkeypatch.setattr("bakeoff.evaluate.ALL_WINDOWS", [w])
    res = score_forecast_frame(wide, _frame(wide, w, shift=-100, interval=0.5), "clipped")
    # yhat clipped to 0 everywhere, actual >= 1, so error equals actual and nothing is covered
    assert res.iloc[0]["abs_err"] == res.iloc[0]["sum_actual"]
    assert res.iloc[0]["coverage80"] == 0
    full = score_forecast_frame(wide, _frame(wide, w, interval=0.5), "tight")
    assert full.iloc[0]["coverage80"] == 1


def test_missing_forecast_days_raise(monkeypatch):
    wide = _wide()
    w = Window("T", wide.index[150].date())
    monkeypatch.setattr("bakeoff.evaluate.ALL_WINDOWS", [w])
    with pytest.raises(ValueError, match="missing forecast days"):
        score_forecast_frame(wide, _frame(wide, w).iloc[:-3], "short")


def test_task_b_scoring_rejects_missing_scores():
    from bakeoff.task_b import score_task_b
    labels = pd.DataFrame({"user_id": [1, 2, 3, 4], "label": [0, 1, 0, 1]})
    scores = pd.DataFrame({"user_id": [1, 2, 3], "score": [0.1, 0.9, 0.2]})
    with pytest.raises(ValueError, match="no score"):
        score_task_b(scores, labels, 0.5)


def test_task_b_scoring_perfect_ranking():
    from bakeoff.task_b import score_task_b
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 400)
    labels = pd.DataFrame({"user_id": np.arange(400), "label": y})
    res = score_task_b(pd.DataFrame({"user_id": np.arange(400), "score": y.astype(float)}), labels, 0.5)
    assert res["roc_auc"] == 1.0 and res["pr_auc"] == 1.0


def test_normalize_dtypes_replaces_nullable_types():
    from bakeoff.bq import normalize_dtypes
    df = pd.DataFrame({"a": pd.array([1, 2, 3], dtype="Int64"), "b": pd.array([1, None, 3], dtype="Int64"),
                       "c": pd.array([0.5, 1.5, 2.5], dtype="Float64"), "d": ["x", "y", "z"]})
    out = normalize_dtypes(df)
    assert str(out["a"].dtype) == "int64" and str(out["b"].dtype) == "float64"
    assert str(out["c"].dtype) == "float64" and out["d"].tolist() == ["x", "y", "z"]


def test_vertex_output_parsers():
    from contenders.vertex_automl import parse_value, positive_score
    assert parse_value({"value": 3.5, "lower": 1}) == 3.5 and parse_value(2) == 2.0
    assert positive_score({"classes": ["0", "1"], "scores": [0.9, 0.1]}) == 0.1
    assert positive_score({"classes": [0, 1], "scores": np.array([0.7, 0.3])}) == 0.3
    assert positive_score([{"label": "0", "score": 0.8}, {"label": "1", "score": 0.2}]) == 0.2
    assert positive_score(0.42) == 0.42


def test_qualify_table_variants():
    from bakeoff.bq import qualify_table
    assert qualify_table("predictions_1", "bq://p.bakeoff_results") == "p.bakeoff_results.predictions_1"
    assert qualify_table("predictions_1", "bakeoff_results", project="p") == "p.bakeoff_results.predictions_1"
    assert qualify_table("d.t", project="p") == "p.d.t" and qualify_table("bq://p.d.t") == "p.d.t"
    with pytest.raises(ValueError):
        qualify_table("bare_table")


def test_task_b_scoring_accepts_text_user_ids():
    from bakeoff.task_b import score_task_b
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 300)
    labels = pd.DataFrame({"user_id": np.arange(300), "label": y})
    scores = pd.DataFrame({"user_id": [str(i) for i in range(300)], "score": rng.random(300)})   # Vertex returns text ids
    assert 0 <= score_task_b(scores, labels, 0.5)["roc_auc"] <= 1
