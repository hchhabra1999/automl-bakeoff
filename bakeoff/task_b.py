"""Task B baselines: logistic regression for 90-day repeat purchase, time-based split."""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .bq import read_table
from .config import RESULTS_DIR, TASK_B_TRAIN_END, TASK_B_TRAIN_START
from .metrics import bootstrap_ci, classification_report

NUMERIC = ["age", "days_since_signup", "first_order_dow", "first_order_month", "n_items",
           "order_value", "avg_item_price", "max_item_price", "n_categories", "n_brands",
           "women_share"]
CATEGORICAL = ["gender", "country", "traffic_source"]


def split(df: pd.DataFrame):
    d = pd.to_datetime(df["first_order_date"])
    train = df[(d >= pd.Timestamp(TASK_B_TRAIN_START)) & (d <= pd.Timestamp(TASK_B_TRAIN_END))]
    test = df[d > pd.Timestamp(TASK_B_TRAIN_END)]
    return train, test


def add_log_features(df: pd.DataFrame) -> pd.DataFrame:
    """Heavy-tailed counts/amounts get a log1p copy (the fair 'one obvious fix' baseline)."""
    out = df.copy()
    out["days_since_signup_log"] = np.log1p(out["days_since_signup"].clip(lower=0))
    return out


def build_model(numeric: list[str]) -> Pipeline:
    pre = ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), numeric),
        ("cat", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=100), CATEGORICAL),
    ])
    return Pipeline([("pre", pre), ("clf", LogisticRegression(max_iter=1000))])


VARIANTS = {
    "logreg_raw": NUMERIC,
    "logreg_log": [c for c in NUMERIC if c != "days_since_signup"] + ["days_since_signup_log"],
}


def fit_scores(train: pd.DataFrame, test: pd.DataFrame, numeric: list[str]) -> pd.DataFrame:
    cols = numeric + CATEGORICAL
    model = build_model(numeric).fit(train[cols], train["label"])
    return pd.DataFrame({"user_id": test["user_id"].to_numpy(),
                         "score": model.predict_proba(test[cols])[:, 1]})


def score_task_b(scores: pd.DataFrame, labels: pd.DataFrame, train_base_rate: float) -> dict:
    """Metrics for one contender's test scores (columns user_id, score); labels has user_id, label."""
    scores = scores.assign(user_id=pd.to_numeric(scores["user_id"]).astype("int64"))  # some outputs carry ids as text
    m = labels[["user_id", "label"]].merge(scores, on="user_id", how="left")
    if m["score"].isna().any():
        raise ValueError(f"{int(m['score'].isna().sum())} test users have no score")
    y, s = m["label"].to_numpy(), m["score"].to_numpy()
    rep = classification_report(y, s)
    pr_lo, pr_hi = bootstrap_ci(y, s, average_precision_score)
    roc_lo, roc_hi = bootstrap_ci(y, s, roc_auc_score)
    return {**rep, "pr_auc_lo": pr_lo, "pr_auc_hi": pr_hi, "roc_auc_lo": roc_lo, "roc_auc_hi": roc_hi,
            "brier": float(brier_score_loss(y, s)),
            "brier_constant_base_rate": float(brier_score_loss(y, np.full(len(y), train_base_rate))),
            "mean_predicted": float(s.mean())}


def main() -> None:
    df = add_log_features(read_table("repeat_purchase"))
    train, test = split(df)
    rows = []
    (RESULTS_DIR / "scores").mkdir(parents=True, exist_ok=True)
    for name, numeric in VARIANTS.items():
        scores = fit_scores(train, test, numeric)
        scores.to_parquet(RESULTS_DIR / "scores" / f"{name}.parquet", index=False)
        rows.append({"model": name, "n_train": len(train), "n_test": len(test),
                     "train_base_rate": float(train["label"].mean()),
                     **score_task_b(scores, test, float(train["label"].mean()))})
    out = pd.DataFrame(rows)
    out.to_csv(RESULTS_DIR / "task_b_baseline.csv", index=False)
    print(f"train={len(train)} (base {train['label'].mean():.4f})  test={len(test)} (base {test['label'].mean():.4f})")
    cols = ["model", "pr_auc", "pr_auc_lo", "pr_auc_hi", "roc_auc", "roc_auc_lo", "roc_auc_hi",
            "lift_top10", "brier", "brier_constant_base_rate", "mean_predicted"]
    print(out[cols].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
