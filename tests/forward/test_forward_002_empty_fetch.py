from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from zoneinfo import ZoneInfo

from trading_engine.data.alignment import REQUIRED_SYMBOLS
from trading_engine.data.models import OHLCVBar
from trading_engine.data.session_filter import get_nyse_regular_sessions, phase_one_bar_starts
from trading_engine.forward.engine import ForwardEngine
from trading_engine.forward.forward_002_iex import fetch_iex_completed_bars

NY = ZoneInfo("America/New_York")


def final_start(day):
    return phase_one_bar_starts(get_nyse_regular_sessions(day, day)[day])[-1]


class Client:
    def __init__(self, bars=()): self.bars, self.calls = tuple(bars), []
    def fetch_bars(self, symbols, start, end, *, feed):
        self.calls.append((symbols, start, end, feed)); return list(self.bars)


class Forward002EmptyFetchTests(unittest.TestCase):
    def clean_fetch(self, last, observed):
        client = Client()
        with TemporaryDirectory() as directory:
            output = Path(directory) / "batch.csv"
            result = fetch_iex_completed_bars(
                client, last_processed_timestamp=last, observed_at=observed,
                output_path=output)
            self.assertEqual(result, ())
            self.assertFalse(output.exists())
        self.assertEqual(client.calls, [])

    def test_no_new_session_yet_is_clean_no_data(self):
        self.clean_fetch(final_start(date(2024, 1, 2)),
                         datetime(2024, 1, 2, 18, tzinfo=NY))

    def test_overnight_before_next_session_is_clean_no_data(self):
        self.clean_fetch(final_start(date(2024, 1, 2)),
                         datetime(2024, 1, 3, 4, tzinfo=NY))

    def test_weekend_is_clean_no_data(self):
        self.clean_fetch(final_start(date(2024, 1, 5)),
                         datetime(2024, 1, 7, 20, tzinfo=NY))

    def test_empty_provider_fails_once_next_bar_should_exist(self):
        last = final_start(date(2024, 1, 2))
        with TemporaryDirectory() as directory:
            output = Path(directory) / "batch.csv"
            with self.assertRaisesRegex(ValueError, "should exist"):
                fetch_iex_completed_bars(
                    Client(), last_processed_timestamp=last,
                    observed_at=datetime(2024, 1, 3, 11, 1, tzinfo=NY),
                    output_path=output)
            self.assertFalse(output.exists())

    def test_partial_symbol_universe_still_fails_closed(self):
        last = final_start(date(2024, 1, 2))
        next_start = phase_one_bar_starts(
            get_nyse_regular_sessions(date(2024, 1, 3), date(2024, 1, 3))[date(2024, 1, 3)]
        )[0]
        partial = (OHLCVBar("SPY", next_start, 100, 100, 100, 100, 1),)
        with TemporaryDirectory() as directory:
            output = Path(directory) / "batch.csv"
            with self.assertRaisesRegex(ValueError, "symbol universe mismatch"):
                fetch_iex_completed_bars(
                    Client(partial), last_processed_timestamp=last,
                    observed_at=next_start + timedelta(hours=1, minutes=1),
                    output_path=output)
            self.assertFalse(output.exists())

    def test_clean_no_data_does_not_mutate_persisted_state(self):
        last = final_start(date(2024, 1, 2)).astimezone(timezone.utc)
        with TemporaryDirectory() as directory:
            state_path = Path(directory) / "state.json"
            engine = ForwardEngine(last - timedelta(days=1), feed="iex")
            engine.last_processed_timestamp = last
            engine.save(state_path)
            before = state_path.read_bytes()
            output = Path(directory) / "empty.csv"
            result = fetch_iex_completed_bars(
                Client(), last_processed_timestamp=last,
                observed_at=datetime(2024, 1, 3, 9, 45, tzinfo=NY),
                output_path=output)
            self.assertEqual(result, ())
            self.assertEqual(state_path.read_bytes(), before)
            self.assertFalse(output.exists())
