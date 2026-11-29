"""Pure MLOps logic shared by the Vertex pipeline components and local runs (so it is unit-testable)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder

from .dtypes import normalize_dtypes

NUMERIC = ["age", "days_since_signup", "first_order_dow", "first_order_month", "n_items",
           "order_value", "avg_item_price", "max_item_price", "n_categories", "n_brands", "women_share"]
CATEGORICAL = ["gender", "country", "traffic_source"]
FEATURES = NUMERIC + CATEGORICAL

# ---------------------------------------------------------------- data validation ("data contract")
MIN_ROWS = 50_000
MAX_NULL_RATE = 0.01
LABEL_RATE_RANGE = (0.01, 0.40)


def check_training_data(df: pd.DataFrame, min_max_date: str | None = None) -> list[str]:
    """Return a list of contract violations (empty list = data is fit for training)."""
    problems: list[str] = []
    missing = [c for c in [*FEATURES, "user_id", "label", "first_order_date"] if c not in df.columns]
    if missing:
        return [f"missing columns: {missing}"]
    if len(df) < MIN_ROWS:
        problems.append(f"only {len(df)} rows (< {MIN_ROWS})")
    if df["user_id"].duplicated().any():
        problems.append("duplicate user_id rows")
    nulls = df[FEATURES].isna().mean()
    for col, rate in nulls[nulls > MAX_NULL_RATE].items():
        problems.append(f"{col}: {rate:.1%} nulls (> {MAX_NULL_RATE:.0%})")
    rate = float(df["label"].mean())
    if not LABEL_RATE_RANGE[0] <= rate <= LABEL_RATE_RANGE[1]:
        problems.append(f"label rate {rate:.2%} outside {LABEL_RATE_RANGE}")
    if not set(df["label"].unique()) <= {0, 1}:
        problems.append("label has values other than 0/1")
    if min_max_date is not None and pd.to_datetime(df["first_order_date"]).max() < pd.Timestamp(min_max_date):
        problems.append(f"stale data: newest first_order_date < {min_max_date}")
    return problems


# ---------------------------------------------------------------- champion / challenger gate
def gate_decision(new_pr_auc: float, champion_pr_auc: float | None, margin: float = 0.005) -> tuple[bool, str]:
    """Promote when there is no champion, or the new model beats it by at least `margin` PR-AUC."""
    if champion_pr_auc is None:
        return True, "no champion yet"
    gain = new_pr_auc - champion_pr_auc
    if gain >= margin:
        return True, f"beats champion by {gain:+.4f} (margin {margin})"
    return False, f"gain {gain:+.4f} below margin {margin}; kept as challenger"


# ---------------------------------------------------------------- drift
def psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    """Population stability index of `actual` vs `expected` using quantile bins of `expected`.
    Rule of thumb: < 0.1 stable, 0.1-0.25 moderate shift, > 0.25 major shift."""
    e = pd.Series(expected).dropna().to_numpy(float)
    a = pd.Series(actual).dropna().to_numpy(float)
    edges = np.unique(np.quantile(e, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    pe = np.histogram(e, edges)[0] / len(e)
    pa = np.histogram(a, edges)[0] / len(a)
    pe, pa = np.clip(pe, 1e-4, None), np.clip(pa, 1e-4, None)
    return float(np.sum((pa - pe) * np.log(pa / pe)))


# Calendar features differ between windows by construction (different months), so comparing them
# measures seasonality, not drift. They are excluded from drift checks.
CALENDAR_FEATURES = ("first_order_month",)


def drift_report(reference: pd.DataFrame, current: pd.DataFrame, threshold: float = 0.25,
                 exclude: tuple[str, ...] = CALENDAR_FEATURES) -> pd.DataFrame:
    """Per-feature drift: PSI for numeric features, PSI on category shares for categoricals."""
    rows = []
    for col in (c for c in NUMERIC if c not in exclude):
        rows.append({"feature": col, "psi": psi(reference[col].to_numpy(), current[col].to_numpy())})
    for col in CATEGORICAL:
        cats = sorted(set(reference[col].dropna()) | set(current[col].dropna()))
        pe = reference[col].value_counts(normalize=True).reindex(cats).fillna(0).clip(lower=1e-4)
        pa = current[col].value_counts(normalize=True).reindex(cats).fillna(0).clip(lower=1e-4)
        rows.append({"feature": col, "psi": float(((pa - pe) * np.log(pa / pe)).sum())})
    out = pd.DataFrame(rows)
    out["alert"] = out["psi"] > threshold
    return out.sort_values("psi", ascending=False).reset_index(drop=True)


# ---------------------------------------------------------------- the trainable recipe
def build_model(seed: int = 0) -> Pipeline:
    cat_idx = list(range(len(NUMERIC), len(FEATURES)))
    pre = ColumnTransformer(
        [("num", "passthrough", NUMERIC),
         ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=np.nan,
                                encoded_missing_value=np.nan), CATEGORICAL)])
    clf = HistGradientBoostingClassifier(
        learning_rate=0.05, max_iter=300, max_leaf_nodes=15, l2_regularization=1.0,
        early_stopping=True, validation_fraction=0.15, categorical_features=cat_idx, random_state=seed)
    return Pipeline([("pre", pre), ("clf", clf)])


def train_and_evaluate(df: pd.DataFrame, train_end: str, seed: int = 0) -> tuple[Pipeline, dict]:
    """Time-based split on first_order_date: train <= train_end, test after. Returns model + test metrics."""
    df = normalize_dtypes(df)   # train on plain numpy dtypes: the serving container builds exactly those
    d = pd.to_datetime(df["first_order_date"])
    train, test = df[d <= pd.Timestamp(train_end)], df[d > pd.Timestamp(train_end)]
    model = build_model(seed).fit(train[FEATURES], train["label"])
    score = model.predict_proba(test[FEATURES])[:, 1]
    return model, {"pr_auc": float(average_precision_score(test["label"], score)),
                   "roc_auc": float(roc_auc_score(test["label"], score)),
                   "n_train": len(train), "n_test": len(test),
                   "test_base_rate": float(test["label"].mean())}
