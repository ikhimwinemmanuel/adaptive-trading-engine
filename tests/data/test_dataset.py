import csv
import hashlib
import json
import unittest
from datetime import date, datetime, time, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch
from zoneinfo import ZoneInfo

from alpaca.data.enums import Adjustment, DataFeed

import scripts.build_phase1_dataset as build_script
from trading_engine.data.alpaca_client import AlpacaHistoricalDataClient
from trading_engine.data.dataset import (
    DEVELOPMENT_END,
    DEVELOPMENT_START,
    HOLDOUT_START,
    PHASE_ONE_SYMBOLS,
    DatasetIntegrityError,
    _get_git_worktree_changes,
    build_phase_one_dataset,
)
from trading_engine.data.models import OHLCVBar
from trading_engine.data.session_filter import (
    CALENDAR_LIBRARY,
    CALENDAR_LIBRARY_VERSION,
    NEW_YORK_TIMEZONE,
    NYSE_CALENDAR_NAME,
)

_NEW_YORK = ZoneInfo("America/New_York")
_FIRST_SESSION_DATE = {
    2016: date(2016, 1, 4),
    2017: date(2017, 1, 3),
    2018: date(2018, 1, 2),
    2019: date(2019, 1, 2),
    2020: date(2020, 1, 2),
    2021: date(2021, 1, 4),
    2022: date(2022, 1, 3),
    2023: date(2023, 1, 3),
    2024: date(2024, 1, 2),
}


class PhaseOneDatasetTests(unittest.TestCase):
    def setUp(self) -> None:
        temporary_directory = TemporaryDirectory()
        self.addCleanup(temporary_directory.cleanup)
        self.data_root = Path(temporary_directory.name) / "data"
        self.client = Mock(spec=AlpacaHistoricalDataClient)

        git_commit = patch(
            "trading_engine.data.dataset._get_git_commit",
            return_value="a" * 40,
        )
        current_time = patch(
            "trading_engine.data.dataset._current_utc_time",
            return_value=datetime(2026, 10, 8, 12, 0, tzinfo=timezone.utc),
        )
        worktree_changes = patch(
            "trading_engine.data.dataset._get_git_worktree_changes",
            return_value=[],
        )
        self.mock_git_commit = git_commit.start()
        current_time.start()
        self.mock_worktree_changes = worktree_changes.start()
        self.addCleanup(git_commit.stop)
        self.addCleanup(current_time.stop)
        self.addCleanup(worktree_changes.stop)

    @staticmethod
    def make_bar(symbol: str, timestamp: datetime) -> OHLCVBar:
        return OHLCVBar(
            symbol=symbol,
            timestamp=timestamp,
            open=100.0,
            high=102.0,
            low=99.0,
            close=101.0,
            volume=1_000.0,
        )

    def one_allowed_bar_per_symbol(self, year: int) -> list[OHLCVBar]:
        session_date = _FIRST_SESSION_DATE[year]
        timestamp = datetime.combine(
            session_date,
            time(15, 0),
            tzinfo=timezone.utc,
        )
        return [self.make_bar(symbol, timestamp) for symbol in PHASE_ONE_SYMBOLS]

    def test_uses_locked_universe_sip_and_yearly_chunks(self) -> None:
        self.client.fetch_bars.side_effect = lambda symbols, start, end, feed: (
            self.one_allowed_bar_per_symbol(start.year)
        )

        artifacts = build_phase_one_dataset(self.client, data_root=self.data_root)

        self.assertEqual(self.client.fetch_bars.call_count, 9)
        self.assertEqual(artifacts.row_count, 36)
        for year, call in zip(range(2016, 2025), self.client.fetch_bars.call_args_list):
            symbols, chunk_start, chunk_end = call.args
            self.assertEqual(symbols, list(PHASE_ONE_SYMBOLS))
            self.assertEqual(call.kwargs["feed"], DataFeed.SIP)
            self.assertEqual(
                chunk_start,
                datetime(year, 1, 1, 0, 0, tzinfo=_NEW_YORK).astimezone(
                    timezone.utc
                ),
            )
            self.assertEqual(
                chunk_end,
                datetime.combine(
                    date(year, 12, 31),
                    time(15, 59, 59, 999999),
                    tzinfo=_NEW_YORK,
                ).astimezone(timezone.utc),
            )
            self.assertLess(chunk_end, datetime(2025, 1, 1, tzinfo=timezone.utc))
            self.assertEqual(chunk_start.astimezone(_NEW_YORK).date().year, year)
            self.assertEqual(chunk_end.astimezone(_NEW_YORK).date().year, year)

    def test_holdout_end_date_is_rejected_before_fetch_or_file_creation(self) -> None:
        with self.assertRaisesRegex(ValueError, "holdout start"):
            build_phase_one_dataset(
                self.client,
                end_date=HOLDOUT_START,
                data_root=self.data_root,
            )

        self.client.fetch_bars.assert_not_called()
        self.assertFalse(self.data_root.exists())

    def test_dirty_worktree_is_rejected_before_fetch_or_file_creation(self) -> None:
        self.mock_worktree_changes.return_value = [" M src/trading_engine/data/dataset.py"]

        with self.assertRaisesRegex(RuntimeError, "Commit or discard tracked changes"):
            build_phase_one_dataset(self.client, data_root=self.data_root)

        self.client.fetch_bars.assert_not_called()
        self.assertFalse(self.data_root.exists())

    def test_commit_change_during_build_prevents_metadata_publication(self) -> None:
        self.mock_git_commit.side_effect = ["a" * 40, "b" * 40]
        self.client.fetch_bars.return_value = self.one_allowed_bar_per_symbol(2024)

        with self.assertRaisesRegex(RuntimeError, "Git commit changed"):
            build_phase_one_dataset(
                self.client,
                start_date=date(2024, 1, 1),
                end_date=DEVELOPMENT_END,
                data_root=self.data_root,
            )

        metadata_path = (
            self.data_root
            / "processed"
            / "phase1_development_hourly.metadata.json"
        )
        self.assertFalse(metadata_path.exists())

    def test_duplicate_across_year_chunks_is_rejected_without_deduplication(self) -> None:
        duplicate_timestamp = datetime(2016, 12, 30, 15, 0, tzinfo=timezone.utc)

        def fetch(symbols, start, end, feed):
            if start.year == 2016:
                return [
                    self.make_bar(symbol, duplicate_timestamp)
                    for symbol in PHASE_ONE_SYMBOLS
                ]
            return [self.make_bar("SPY", duplicate_timestamp)] + [
                self.make_bar(
                    symbol,
                    datetime(2017, 1, 3, 15, 0, tzinfo=timezone.utc),
                )
                for symbol in PHASE_ONE_SYMBOLS
            ]

        self.client.fetch_bars.side_effect = fetch

        with self.assertRaisesRegex(DatasetIntegrityError, "duplicate_bars"):
            build_phase_one_dataset(
                self.client,
                start_date=date(2016, 1, 1),
                end_date=date(2017, 12, 31),
                data_root=self.data_root,
            )

        self.assertFalse(self.data_root.exists())

    def test_filters_session_and_writes_deterministic_csv_order(self) -> None:
        bars = [
            self.make_bar(
                symbol,
                datetime(2024, 1, 2, hour, tzinfo=timezone.utc),
            )
            for symbol in PHASE_ONE_SYMBOLS
            for hour in range(14, 22)
        ]
        self.client.fetch_bars.return_value = bars

        artifacts = build_phase_one_dataset(
            self.client,
            start_date=date(2024, 1, 1),
            end_date=date(2024, 12, 31),
            data_root=self.data_root,
        )

        with artifacts.csv_path.open(encoding="utf-8", newline="") as file:
            reader = csv.DictReader(file)
            rows = list(reader)

        self.assertEqual(
            reader.fieldnames,
            ["symbol", "timestamp", "open", "high", "low", "close", "volume"],
        )
        self.assertEqual(len(rows), 24)
        keys = [
            (datetime.fromisoformat(row["timestamp"]), row["symbol"])
            for row in rows
        ]
        self.assertEqual(keys, sorted(keys))
        self.assertTrue(all(timestamp.utcoffset() is not None for timestamp, _ in keys))
        self.assertEqual(
            {timestamp.astimezone(_NEW_YORK).hour for timestamp, _ in keys},
            {10, 11, 12, 13, 14, 15},
        )
        self.assertTrue(
            all(
                timestamp.astimezone(_NEW_YORK).hour not in {9, 16}
                for timestamp, _ in keys
            )
        )

    def test_dataset_excludes_hours_after_an_official_early_close(self) -> None:
        bars = [
            self.make_bar(
                symbol,
                datetime(2024, 7, 3, hour, tzinfo=timezone.utc),
            )
            for symbol in PHASE_ONE_SYMBOLS
            for hour in range(13, 21)
        ]
        self.client.fetch_bars.return_value = bars

        artifacts = build_phase_one_dataset(
            self.client,
            start_date=date(2024, 7, 3),
            end_date=date(2024, 7, 3),
            data_root=self.data_root,
        )

        with artifacts.csv_path.open(encoding="utf-8", newline="") as file:
            rows = list(csv.DictReader(file))

        self.assertEqual(len(rows), 12)
        self.assertEqual(
            {
                datetime.fromisoformat(row["timestamp"])
                .astimezone(_NEW_YORK)
                .hour
                for row in rows
            },
            {10, 11, 12},
        )

    def test_metadata_and_csv_checksum_are_reproducible(self) -> None:
        self.client.fetch_bars.return_value = self.one_allowed_bar_per_symbol(2024)

        artifacts = build_phase_one_dataset(
            self.client,
            start_date=date(2024, 1, 1),
            end_date=DEVELOPMENT_END,
            data_root=self.data_root,
        )

        metadata = json.loads(artifacts.metadata_path.read_text(encoding="utf-8"))
        checksum = hashlib.sha256(artifacts.csv_path.read_bytes()).hexdigest()
        expected_timestamp = "2024-01-02T15:00:00+00:00"

        self.assertEqual(metadata["symbols"], list(PHASE_ONE_SYMBOLS))
        self.assertEqual(metadata["requested_start_date"], "2024-01-01")
        self.assertEqual(metadata["requested_end_date"], "2024-12-31")
        self.assertEqual(metadata["alpaca_feed"], DataFeed.SIP.value)
        self.assertEqual(metadata["adjustment_mode"], Adjustment.ALL.value)
        self.assertEqual(
            metadata["session_filter_rule"],
            {
                "timezone": NEW_YORK_TIMEZONE,
                "exchange_calendar": NYSE_CALENDAR_NAME,
                "calendar_library": CALENDAR_LIBRARY,
                "calendar_library_version": CALENDAR_LIBRARY_VERSION,
                "bar_duration": "1 hour",
                "description": (
                    "retain clock-aligned bars only when the full one-hour "
                    "interval is inside the official regular session"
                ),
                "normal_session_start_times": [
                    "10:00",
                    "11:00",
                    "12:00",
                    "13:00",
                    "14:00",
                    "15:00",
                ],
                "shortened_sessions": (
                    "retain fewer bars according to market_close"
                ),
            },
        )
        self.assertEqual(metadata["number_of_rows"], 4)
        self.assertEqual(
            metadata["rows_per_symbol"],
            {symbol: 1 for symbol in PHASE_ONE_SYMBOLS},
        )
        self.assertEqual(
            metadata["earliest_timestamp_per_symbol"],
            {symbol: expected_timestamp for symbol in PHASE_ONE_SYMBOLS},
        )
        self.assertEqual(
            metadata["latest_timestamp_per_symbol"],
            metadata["earliest_timestamp_per_symbol"],
        )
        self.assertEqual(
            metadata["creation_timestamp"],
            "2026-10-08T12:00:00+00:00",
        )
        self.assertEqual(metadata["git_commit"], "a" * 40)
        self.assertIs(metadata["worktree_clean"], True)
        self.assertEqual(metadata["csv_sha256"], checksum)
        self.assertEqual(artifacts.csv_sha256, checksum)
        self.assertTrue((self.data_root / "raw").is_dir())
        self.assertEqual(
            artifacts.csv_path,
            self.data_root / "processed" / "phase1_development_hourly.csv",
        )

    def test_default_output_is_anchored_to_repository_data_directory(self) -> None:
        repository_root = self.data_root.parent / "repository"
        self.client.fetch_bars.return_value = self.one_allowed_bar_per_symbol(2024)

        with patch("trading_engine.data.dataset._REPOSITORY_ROOT", repository_root):
            artifacts = build_phase_one_dataset(
                self.client,
                start_date=date(2024, 1, 1),
                end_date=DEVELOPMENT_END,
            )

        self.assertEqual(
            artifacts.csv_path,
            repository_root / "data" / "processed" / "phase1_development_hourly.csv",
        )

    def test_holdout_row_from_provider_is_rejected_before_output(self) -> None:
        bars = self.one_allowed_bar_per_symbol(2024)
        bars.append(
            self.make_bar(
                "SPY",
                datetime(2025, 1, 2, 15, 0, tzinfo=timezone.utc),
            )
        )
        self.client.fetch_bars.return_value = bars

        with self.assertRaisesRegex(DatasetIntegrityError, "holdout period"):
            build_phase_one_dataset(
                self.client,
                start_date=date(2024, 1, 1),
                end_date=DEVELOPMENT_END,
                data_root=self.data_root,
            )

        self.assertFalse(self.data_root.exists())

    def test_unexpected_symbol_is_rejected(self) -> None:
        bars = self.one_allowed_bar_per_symbol(2024)
        bars.append(
            self.make_bar(
                "AAPL",
                datetime(2024, 1, 2, 15, 0, tzinfo=timezone.utc),
            )
        )
        self.client.fetch_bars.return_value = bars

        with self.assertRaisesRegex(DatasetIntegrityError, "unexpected symbols"):
            build_phase_one_dataset(
                self.client,
                start_date=date(2024, 1, 1),
                end_date=DEVELOPMENT_END,
                data_root=self.data_root,
            )

        self.assertFalse(self.data_root.exists())


class GitWorktreeTests(unittest.TestCase):
    def test_git_status_reports_tracked_and_nonignored_untracked_changes(self) -> None:
        status = Mock(
            returncode=0,
            stdout=(
                " M src/trading_engine/data/dataset.py\n"
                "?? notes.txt\n"
            ),
        )

        with patch(
            "trading_engine.data.dataset.subprocess.run",
            return_value=status,
        ) as run_git:
            changes = _get_git_worktree_changes()

        self.assertEqual(
            changes,
            [" M src/trading_engine/data/dataset.py", "?? notes.txt"],
        )
        command = run_git.call_args.args[0]
        self.assertEqual(
            command,
            ["git", "status", "--porcelain=v1", "--untracked-files=normal"],
        )
        self.assertNotIn("--ignored", command)

    def test_required_local_paths_are_git_ignored(self) -> None:
        repository_root = Path(__file__).resolve().parents[2]
        patterns = {
            line.strip()
            for line in (repository_root / ".gitignore").read_text(
                encoding="utf-8"
            ).splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        }

        self.assertTrue(
            {".env", "/data/raw/", "/data/processed/"}.issubset(patterns)
        )


class DatasetBuildScriptTests(unittest.TestCase):
    def test_dirty_worktree_stops_before_client_initialization(self) -> None:
        error = RuntimeError(
            "Commit or discard tracked changes before building the dataset"
        )

        with (
            patch.object(build_script, "require_clean_worktree", side_effect=error),
            patch.object(build_script, "AlpacaHistoricalDataClient") as client_class,
        ):
            with self.assertRaisesRegex(RuntimeError, "Commit or discard"):
                build_script.main()

        client_class.assert_not_called()


if __name__ == "__main__":
    unittest.main()
