import pandas as pd
import pytest

from agent import tools


@pytest.fixture
def results(tmp_path, monkeypatch):
    monkeypatch.setattr(tools, "RESULTS_DIR", tmp_path)
    pd.DataFrame([
        {"model": "autogluon", "wape_regular": 0.263, "wape_ci_lo": 0.24, "wape_ci_hi": 0.29, "wape_stress": 0.52,
         "coverage80": 0.78, "delta_vs_ref": -0.002, "delta_ci_lo": -0.004, "delta_ci_hi": 0.001},
        {"model": "mean_28", "wape_regular": 0.266, "wape_ci_lo": 0.246, "wape_ci_hi": 0.29, "wape_stress": 0.53,
         "coverage80": None, "delta_vs_ref": 0.0, "delta_ci_lo": 0.0, "delta_ci_hi": 0.0}]).to_csv(tmp_path / "leaderboard_a.csv", index=False)
    pd.DataFrame([
        {"model": "a", "pr_auc": 0.37, "pr_auc_lo": 0.35, "pr_auc_hi": 0.39, "roc_auc": 0.75, "lift_top10": 2.4},
        {"model": "b", "pr_auc": 0.36, "pr_auc_lo": 0.34, "pr_auc_hi": 0.38, "roc_auc": 0.75, "lift_top10": 2.3}]).to_csv(tmp_path / "leaderboard_b.csv", index=False)
    return tmp_path


def test_leaderboard_and_explain(results):
    lb = tools.get_leaderboard("a")
    assert lb[0]["model"] == "AutoGluon" and lb[1]["coverage80"] is None
    ex = tools.explain_winner("A")
    assert ex["lead_is_statistically_clear"] is False       # CI of the difference spans zero
    assert tools.explain_winner("B")["intervals_overlap_with_runner_up"] is True


def test_invalid_task_rejected(results):
    with pytest.raises(ValueError):
        tools.get_leaderboard("C")


def test_launch_is_guarded(monkeypatch):
    started = []
    monkeypatch.setattr(tools.subprocess, "Popen", lambda *a, **k: started.append(a) or type("P", (), {"pid": 1})())
    assert tools.launch_contender("vertex_automl", "A", confirm=True)["started"] is False   # too expensive
    assert tools.launch_contender("bqml", "B", confirm=True)["started"] is False             # $13.6 > limit
    assert tools.launch_contender("traditional_ml", "A")["started"] is False                  # dry run by default
    assert not started
    assert tools.launch_contender("traditional_ml", "A", confirm=True)["started"] is True
    assert len(started) == 1
    assert "error" in tools.estimate_cost("nope", "A")


def test_compare_costs_is_sorted_and_includes_measured(tmp_path, monkeypatch):
    monkeypatch.setattr(tools, "RESULTS_DIR", tmp_path)
    pd.DataFrame([{"contender": "bqml", "task": "B", "est_cost_usd": 13.56, "wall_seconds": 900}]).to_csv(tmp_path / "cost.csv", index=False)
    rows = tools.compare_costs()
    assert [r["estimated_usd"] for r in rows] == sorted(r["estimated_usd"] for r in rows)
    bq = next(r for r in rows if r["contender"] == "bqml" and r["task"] == "B")
    assert bq["measured_usd"] == 13.56 and rows[-1]["contender"] == "vertex_automl"
