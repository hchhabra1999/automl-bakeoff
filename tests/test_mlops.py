import numpy as np
import pandas as pd

from bakeoff import mlops


def _df(n=60_000, seed=0):
    rng = np.random.default_rng(seed)
    days = rng.exponential(400, n)
    p = 1 / (1 + np.exp(0.01 * (days - 150) + 1.5))
    return pd.DataFrame({
        "user_id": np.arange(n), "first_order_date": pd.to_datetime("2023-01-01") + pd.to_timedelta(rng.integers(0, 1300, n), "D"),
        "age": rng.integers(18, 70, n), "days_since_signup": days, "first_order_dow": rng.integers(1, 8, n),
        "first_order_month": rng.integers(1, 13, n), "n_items": rng.integers(1, 5, n),
        "order_value": rng.gamma(2, 30, n), "avg_item_price": rng.gamma(2, 20, n), "max_item_price": rng.gamma(2, 25, n),
        "n_categories": rng.integers(1, 4, n), "n_brands": rng.integers(1, 4, n), "women_share": rng.random(n),
        "gender": rng.choice(["M", "F"], n), "country": rng.choice(["US", "China", "Brasil"], n),
        "traffic_source": rng.choice(["Search", "Organic", "Email"], n), "label": rng.binomial(1, p)})


def test_clean_data_passes_contract():
    assert mlops.check_training_data(_df()) == []


def test_contract_catches_problems():
    df = _df()
    df.loc[:5000, "age"] = np.nan
    df = pd.concat([df, df.iloc[:10]])
    msgs = " | ".join(mlops.check_training_data(df, min_max_date="2030-01-01"))
    assert "duplicate user_id" in msgs and "age" in msgs and "stale data" in msgs
    assert "missing columns" in " ".join(mlops.check_training_data(df.drop(columns=["label"])))
    assert "only" in " ".join(mlops.check_training_data(_df(1000)))


def test_gate_decisions():
    assert mlops.gate_decision(0.3, None)[0] is True
    assert mlops.gate_decision(0.36, 0.35, margin=0.005)[0] is True
    promote, reason = mlops.gate_decision(0.352, 0.35, margin=0.005)
    assert promote is False and "challenger" in reason


def test_psi_detects_shift_and_ignores_noise():
    rng = np.random.default_rng(1)
    base = rng.normal(0, 1, 20_000)
    assert mlops.psi(base, rng.normal(0, 1, 20_000)) < 0.05
    assert mlops.psi(base, rng.normal(1.5, 1, 20_000)) > 0.25


def test_drift_report_flags_shifted_feature_only():
    ref = _df(20_000, 0)
    cur = _df(20_000, 1)
    cur["days_since_signup"] = cur["days_since_signup"] * 0.2
    rep = mlops.drift_report(ref, cur)
    assert rep.iloc[0]["feature"] == "days_since_signup" and rep.iloc[0]["alert"]
    assert rep["alert"].sum() == 1


def test_train_recipe_learns_the_signal():
    _, m = mlops.train_and_evaluate(_df(), train_end="2025-06-30")
    assert m["roc_auc"] > 0.7 and m["n_train"] > 0 and m["n_test"] > 0


def test_drift_report_ignores_calendar_features():
    ref, cur = _df(20_000, 0), _df(20_000, 1)
    cur["first_order_month"] = 12                      # entirely different season
    rep = mlops.drift_report(ref, cur)
    assert "first_order_month" not in rep["feature"].tolist() and not rep["alert"].any()


def test_model_trained_on_nullable_dtypes_serves_plain_numpy_rows():
    """Regression: the pipeline read BigQuery's nullable Int64 columns, and the fitted model then rejected the
    plain int64 columns built from JSON requests (TypeError inside the encoder)."""
    df = _df()
    nullable = df.astype({c: "Int64" for c in ["age", "first_order_dow", "first_order_month", "n_items",
                                                "n_categories", "n_brands"]})
    model, _ = mlops.train_and_evaluate(nullable, train_end="2025-06-30")
    served = df[mlops.FEATURES].head(50).astype({c: "int64" for c in ["age", "first_order_dow"]})
    p = model.predict_proba(served)[:, 1]
    assert len(p) == 50 and ((p >= 0) & (p <= 1)).all()
