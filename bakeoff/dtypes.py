"""Plain numpy dtypes at every boundary, so training and serving see identical types."""
import pandas as pd


def normalize_dtypes(df: pd.DataFrame) -> pd.DataFrame:
    """BigQuery returns pandas nullable Int64/Float64. Several libraries mishandle them (AutoGluon silently
    degrades) and a model fitted on them rejects the plain int64 columns a JSON request produces
    (training/serving skew). Convert to numpy dtypes: int64 if no NAs, else float64."""
    out = df.copy()
    for col, dtype in out.dtypes.items():
        if str(dtype) in ("Int64", "Int32", "Int16", "Int8"):
            out[col] = out[col].astype("int64") if not out[col].isna().any() else out[col].astype("float64")
        elif str(dtype) in ("Float64", "Float32"):
            out[col] = out[col].astype("float64")
    return out
