import json

import pandas as pd
import pytest

from bakeoff import mlops
from pipelines.serve import extract_user_id
from serving.app import instances_to_frame

F = mlops.FEATURES


def _row(i=0):
    vals = {f: 1.0 for f in mlops.NUMERIC} | {"gender": "F", "country": "US", "traffic_source": "Search"}
    return vals


def test_dict_instances():
    df = instances_to_frame([_row()], F, mlops.NUMERIC)
    assert list(df.columns) == F and len(df) == 1


def test_list_instances_with_and_without_user_id():
    row = _row()
    with_id = [[123, *[row[f] for f in F]]]
    without = [[row[f] for f in F]]
    a = instances_to_frame(with_id, F, mlops.NUMERIC)
    b = instances_to_frame(without, F, mlops.NUMERIC)
    assert a.equals(b) and list(a.columns) == F


def test_bad_shapes_fail_loudly_not_silently():
    with pytest.raises(ValueError, match="unexpected instance length"):
        instances_to_frame([[1, 2, 3]], F)
    with pytest.raises(ValueError, match="missing features"):
        instances_to_frame([{"age": 1}], F)
    with pytest.raises(ValueError):
        instances_to_frame([], F)


def test_numeric_strings_and_nulls_are_coerced():
    row = [None, *["2.5" if f in mlops.NUMERIC else "x" for f in F]]
    df = instances_to_frame([row], F, mlops.NUMERIC)
    assert df["age"].iloc[0] == 2.5 and pd.api.types.is_numeric_dtype(df["order_value"])


def test_extract_user_id_variants():
    assert extract_user_id({"user_id": 7}) == 7
    assert extract_user_id(json.dumps([8, 1, 2])) == 8
    assert extract_user_id([9, 1]) == 9
