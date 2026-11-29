"""Rolling-origin backtest windows (see docs/data_profile.md for why these dates)."""
from dataclasses import dataclass
from datetime import date, timedelta

from .config import HORIZON


@dataclass(frozen=True)
class Window:
    name: str
    test_start: date
    horizon: int = HORIZON

    @property
    def origin(self) -> date:
        """Last day of training data."""
        return self.test_start - timedelta(days=1)

    @property
    def test_end(self) -> date:
        return self.test_start + timedelta(days=self.horizon - 1)


# Three regular windows end on or before 2026-11-14 (before the Black Friday ramp-up).
BACKTEST_WINDOWS = [
    Window("W1", date(2026, 8, 23)),
    Window("W2", date(2026, 9, 20)),
    Window("W3", date(2026, 10, 18)),
]
# Stress window covers the Black Friday 2026 surge, which has no precedent in the history.
STRESS_WINDOW = Window("STRESS", date(2026, 10, 31))
ALL_WINDOWS = BACKTEST_WINDOWS + [STRESS_WINDOW]
