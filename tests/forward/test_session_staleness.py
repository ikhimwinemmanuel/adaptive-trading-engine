from datetime import date, datetime, timedelta, timezone
import unittest
from zoneinfo import ZoneInfo

from trading_engine.data.alignment import REQUIRED_SYMBOLS
from trading_engine.data.models import OHLCVBar
from trading_engine.data.session_filter import get_nyse_regular_sessions, phase_one_bar_starts
from trading_engine.forward.engine import ForwardEngine, ForwardError

NY = ZoneInfo("America/New_York")


def final_panel(day: date):
    session = get_nyse_regular_sessions(day, day)[day]
    timestamp = phase_one_bar_starts(session)[-1]
    return timestamp, tuple(OHLCVBar(symbol, timestamp, 100, 100, 100, 100, 1)
                            for symbol in REQUIRED_SYMBOLS)


def engine_for(timestamp):
    return ForwardEngine(timestamp.astimezone(timezone.utc) - timedelta(days=1), feed="iex")


class SessionAwareStalenessTests(unittest.TestCase):
    def process_at(self, day, observed):
        timestamp, bars = final_panel(day)
        engine = engine_for(timestamp)
        engine.process(bars, observed_at=observed, max_staleness=timedelta(hours=2))
        return engine

    def test_final_tuesday_bar_accepted_wednesday_premarket(self):
        engine = self.process_at(date(2024, 1, 2), datetime(2024, 1, 3, 9, 45, tzinfo=NY))
        self.assertEqual(len(engine.equity["EXP-001-primary"]), 1)

    def test_final_friday_bar_accepted_during_weekend(self):
        engine = self.process_at(date(2024, 1, 5), datetime(2024, 1, 7, 18, 0, tzinfo=NY))
        self.assertEqual(len(engine.equity["EXP-001-primary"]), 1)

    def test_final_preholiday_bar_accepted_through_nyse_holiday(self):
        # July 4 is absent from the NYSE calendar; July 3 is an early close.
        engine = self.process_at(date(2024, 7, 3), datetime(2024, 7, 4, 18, 0, tzinfo=NY))
        self.assertEqual(len(engine.equity["EXP-001-primary"]), 1)

    def test_next_eligible_bar_not_expected_before_its_hour_completes(self):
        self.process_at(date(2024, 1, 2), datetime(2024, 1, 3, 10, 30, tzinfo=NY))
        with self.assertRaisesRegex(ForwardError, "stale"):
            self.process_at(date(2024, 1, 2), datetime(2024, 1, 3, 11, 1, tzinfo=NY))

    def test_early_close_uses_actual_exchange_schedule(self):
        timestamp, bars = final_panel(date(2024, 7, 3))
        self.assertEqual(timestamp.astimezone(NY).hour, 12)
        engine = engine_for(timestamp)
        engine.process(bars, observed_at=datetime(2024, 7, 3, 18, 0, tzinfo=NY),
                       max_staleness=timedelta(hours=2))
        self.assertEqual(engine.last_processed_timestamp, timestamp.astimezone(timezone.utc))

    def test_timezone_aware_observed_at_is_required(self):
        timestamp, bars = final_panel(date(2024, 1, 2))
        with self.assertRaisesRegex(ForwardError, "timezone-aware"):
            engine_for(timestamp).process(bars, observed_at=datetime(2024, 1, 3, 9, 45),
                                          max_staleness=timedelta(hours=2))

    def test_genuinely_missing_new_session_data_fails_closed_without_mutation(self):
        timestamp, bars = final_panel(date(2024, 1, 2))
        engine = engine_for(timestamp)
        before = engine.to_dict()
        with self.assertRaisesRegex(ForwardError, "stale"):
            engine.process(bars, observed_at=datetime(2024, 1, 4, 11, 1, tzinfo=NY),
                           max_staleness=timedelta(hours=2))
        self.assertEqual(engine.to_dict(), before)
