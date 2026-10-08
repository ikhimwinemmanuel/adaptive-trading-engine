"""NYSE-calendar-aware session filtering for Phase 1 research data."""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from functools import lru_cache
from zoneinfo import ZoneInfo

import pandas_market_calendars as market_calendars

from trading_engine.data.models import OHLCVBar

NYSE_CALENDAR_NAME = "NYSE"
CALENDAR_LIBRARY = "pandas_market_calendars"
CALENDAR_LIBRARY_VERSION = market_calendars.__version__
NEW_YORK_TIMEZONE = "America/New_York"
BAR_DURATION = timedelta(hours=1)

_NEW_YORK = ZoneInfo(NEW_YORK_TIMEZONE)


@dataclass(frozen=True, slots=True)
class RegularSession:
    """Official regular-session bounds for one NYSE trading date."""

    market_open: datetime
    market_close: datetime
    is_early_close: bool


def filter_phase_one_session_bars(bars: Iterable[OHLCVBar]) -> list[OHLCVBar]:
    """Keep clock-aligned hourly bars fully inside official NYSE sessions."""

    rows = list(bars)
    if not rows:
        return []

    market_dates = [
        bar.timestamp.astimezone(_NEW_YORK).date()
        for bar in rows
    ]
    sessions = get_nyse_regular_sessions(min(market_dates), max(market_dates))
    return [
        bar
        for bar in rows
        if is_phase_one_session_start(bar.timestamp, sessions)
    ]


def get_nyse_regular_sessions(
    start_date: date,
    end_date: date,
) -> dict[date, RegularSession]:
    """Return official NYSE regular sessions, including shortened closes."""

    if start_date > end_date:
        raise ValueError("start_date must not be after end_date")

    calendar = _get_nyse_calendar()
    schedule = calendar.schedule(
        start_date=start_date,
        end_date=end_date,
        tz=NEW_YORK_TIMEZONE,
        market_times=["market_open", "market_close"],
    )
    if schedule.empty:
        return {}

    early_close_dates = {
        session_label.date()
        for session_label in calendar.early_closes(schedule).index
    }

    return {
        session_label.date(): RegularSession(
            market_open=row["market_open"].to_pydatetime(),
            market_close=row["market_close"].to_pydatetime(),
            is_early_close=session_label.date() in early_close_dates,
        )
        for session_label, row in schedule.iterrows()
    }


def is_phase_one_session_start(
    timestamp: datetime,
    sessions: Mapping[date, RegularSession],
) -> bool:
    """Return whether a clock-aligned hour fits fully inside its NYSE session."""

    if timestamp.tzinfo is None or timestamp.utcoffset() is None:
        return False

    eastern_start = timestamp.astimezone(_NEW_YORK)
    starts_on_the_hour = (
        eastern_start.minute == 0
        and eastern_start.second == 0
        and eastern_start.microsecond == 0
    )
    if not starts_on_the_hour:
        return False

    session = sessions.get(eastern_start.date())
    if session is None:
        return False

    return (
        session.market_open <= eastern_start
        and eastern_start + BAR_DURATION <= session.market_close
    )


def phase_one_bar_starts(session: RegularSession) -> tuple[datetime, ...]:
    """Return the clock-aligned hourly starts fully contained in a session."""

    candidate = session.market_open.replace(minute=0, second=0, microsecond=0)
    if candidate < session.market_open:
        candidate += BAR_DURATION

    starts: list[datetime] = []
    while candidate + BAR_DURATION <= session.market_close:
        starts.append(candidate)
        candidate += BAR_DURATION
    return tuple(starts)


@lru_cache(maxsize=1)
def _get_nyse_calendar():
    return market_calendars.get_calendar(NYSE_CALENDAR_NAME)
