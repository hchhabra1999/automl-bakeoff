import pandas as pd
import pytest

from bakeoff import budget


def _ledger(tmp_path, rows):
    p = tmp_path / "runs.csv"
    pd.DataFrame(rows).to_csv(p, index=False)
    return p


def test_phase_spend_ignores_earlier_rows(tmp_path):
    p = _ledger(tmp_path, [{"ts": "2026-11-01T00:00:00+00:00", "est_cost_usd": 50.0},
                           {"ts": "2099-01-01T00:00:00+00:00", "est_cost_usd": 7.5}])
    assert budget.phase_spent_usd(p) == 7.5


def test_require_allows_within_cap_and_refuses_beyond(tmp_path):
    p = _ledger(tmp_path, [{"ts": "2099-01-01T00:00:00+00:00", "est_cost_usd": 100.0}])
    # pass the cap explicitly so the test does not depend on the live CAP_USD, which is raised as the project spends
    assert budget.require(5.0, "small run", p, cap=115.0) == pytest.approx(5.0)
    with pytest.raises(budget.BudgetError, match="exceed the phase cap"):
        budget.require(21.0, "vertex", p, cap=115.0)


def test_missing_ledger_means_zero_spend(tmp_path):
    assert budget.phase_spent_usd(tmp_path / "none.csv") == 0.0
