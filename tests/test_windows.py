import itertools
from datetime import date

from bakeoff.config import CUTOFF
from bakeoff.windows import ALL_WINDOWS, BACKTEST_WINDOWS, STRESS_WINDOW, Window


def test_window_dates():
    w = Window("X", date(2026, 8, 23))
    assert w.origin == date(2026, 8, 22)
    assert w.test_end == date(2026, 9, 19)
    assert (w.test_end - w.test_start).days + 1 == 28


def test_regular_windows_end_before_black_friday_ramp():
    assert all(w.test_end <= date(2026, 11, 14) for w in BACKTEST_WINDOWS)


def test_windows_are_contiguous_and_within_cutoff():
    for a, b in itertools.pairwise(BACKTEST_WINDOWS):
        assert (b.test_start - a.test_end).days == 1
    assert all(w.test_end <= CUTOFF for w in ALL_WINDOWS)
    assert STRESS_WINDOW.test_end == CUTOFF
