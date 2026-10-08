"""Session filtering rules for Phase 1 research data."""

from collections.abc import Iterable
from zoneinfo import ZoneInfo

from trading_engine.data.models import OHLCVBar

_NEW_YORK = ZoneInfo("America/New_York")
_PHASE_ONE_START_HOURS = frozenset(range(10, 16))


def filter_phase_one_session_bars(bars: Iterable[OHLCVBar]) -> list[OHLCVBar]:
    """Keep complete hourly bars starting from 10:00 through 15:00 ET."""

    filtered: list[OHLCVBar] = []
    for bar in bars:
        eastern_timestamp = bar.timestamp.astimezone(_NEW_YORK)
        starts_on_the_hour = (
            eastern_timestamp.minute == 0
            and eastern_timestamp.second == 0
            and eastern_timestamp.microsecond == 0
        )
        if starts_on_the_hour and eastern_timestamp.hour in _PHASE_ONE_START_HOURS:
            filtered.append(bar)

    return filtered
