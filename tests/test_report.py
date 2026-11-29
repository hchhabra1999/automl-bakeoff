from bakeoff.report import _stack_labels, bar_chart, scatter_cost


def test_stack_labels_separates_close_labels_only():
    items = [{"x0": 10, "x1": 110, "y": 100.0}, {"x0": 10, "x1": 110, "y": 103.0},
             {"x0": 10, "x1": 110, "y": 200.0}, {"x0": 300, "x1": 400, "y": 101.0}]
    _stack_labels(items)
    ys = {(i["x0"], round(i["y"])): i["ly"] for i in items}
    assert abs(ys[(10, 100)] - ys[(10, 103)]) >= 13          # overlapping pair pushed apart
    assert ys[(10, 200)] == 200.0 and ys[(300, 101)] == 101.0  # distant / different-x labels untouched


def test_charts_render_without_nan_and_use_labels():
    svg = bar_chart([{"model": "x", "label": "days_since_signup", "value": 0.18},
                     {"model": "mean_28", "value": 0.26, "lo": 0.24, "hi": 0.29}], "t")
    assert "days_since_signup" in svg and "nan" not in svg.lower()
    pts = [{"model": "bqml", "x": 0.017, "y": 0.299}, {"model": "traditional_ml", "x": 0.0, "y": 0.295},
           {"model": "vertex_automl", "x": 21.0, "y": 0.27}]
    assert "nan" not in scatter_cost(pts).lower()


def test_scorecard_a_math_matches_hand_calculation():
    import numpy as np

    from bakeoff.scorecard import _a_values
    a = {"abs_err": np.array([10.0, 20.0]), "sq_err": np.array([50.0, 150.0]), "n": np.array([28.0, 28.0]),
         "act": np.array([100.0, 200.0]), "fc": np.array([90.0, 230.0]), "mase": np.array([1.0, 2.0]),
         "cov": np.array([0.5, 0.9])}
    v = _a_values(a)
    assert abs(v["wape"] - 30 / 300) < 1e-12 and abs(v["mae"] - 30 / 56) < 1e-12
    assert abs(v["rmse"] - (200 / 56) ** 0.5) < 1e-12
    assert abs(v["bias"] - (320 / 300 - 1)) < 1e-12 and v["mase"] == 1.5 and abs(v["coverage"] - 0.7) < 1e-12
    assert np.isnan(_a_values({**a, "cov": np.array([np.nan, np.nan])})["coverage"])
