from __future__ import annotations

import hashlib
import json
import os
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zoneinfo import ZoneInfo

from trading_engine.data.alignment import REQUIRED_SYMBOLS, write_bars
from trading_engine.data.models import OHLCVBar
from trading_engine.data.session_filter import get_nyse_regular_sessions, phase_one_bar_starts
from trading_engine.forward.daily_automation import (
    DailyPaths, RunnerLock, RunnerLockError, run_daily,
)
from trading_engine.forward.engine import ForwardEngine

NY = ZoneInfo("America/New_York")


def _start(day: date, index: int) -> datetime:
    return phase_one_bar_starts(get_nyse_regular_sessions(day, day)[day])[index]


def _bars(timestamp: datetime):
    return tuple(OHLCVBar(symbol, timestamp, 100, 101, 99, 100.5, 1000)
                 for symbol in REQUIRED_SYMBOLS)


class NeverClient:
    def fetch_bars(self, *args, **kwargs):
        raise AssertionError("market-data client must not be invoked")


class DailyAutomationTests(unittest.TestCase):
    def setUp(self):
        self.temporary = TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.paths = DailyPaths.for_repo(self.root)
        self.paths.state.parent.mkdir(parents=True)
        self.previous = _start(date(2024, 1, 2), -1)
        engine = ForwardEngine(datetime(2024, 1, 1, tzinfo=NY), feed="iex")
        engine.warmed_up = True
        engine.last_processed_timestamp = self.previous
        engine.save(self.paths.state)
        self.original = self.paths.state.read_bytes()
        self.next = _start(date(2024, 1, 3), 0)
        self.observed = self.next + timedelta(hours=1, minutes=1)

    def tearDown(self):
        self.temporary.cleanup()

    def fake_fetch(self, client, *, output_path, **kwargs):
        rows = _bars(self.next)
        write_bars(output_path, rows)
        return rows

    def run_automation(self, **kwargs):
        with patch("trading_engine.forward.daily_automation.fetch_iex_completed_bars",
                   side_effect=self.fake_fetch):
            return run_daily(paths=self.paths, client=NeverClient(),
                             observed_at=self.observed, git_commit="abc123", **kwargs)

    def test_no_new_session_is_clean_noop_without_fetch_or_state_change(self):
        result = run_daily(paths=self.paths, client=NeverClient(),
                           observed_at=datetime(2024, 1, 3, 9, 45, tzinfo=NY),
                           git_commit="abc123")
        self.assertEqual(result["processing_status"], "NO_DATA")
        self.assertEqual(self.paths.state.read_bytes(), self.original)
        self.assertFalse(self.paths.bars.exists())

    def test_weekend_is_clean_noop(self):
        engine = ForwardEngine.restore(self.paths.state)
        engine.last_processed_timestamp = _start(date(2024, 1, 5), -1)
        engine.save(self.paths.state)
        before = self.paths.state.read_bytes()
        result = run_daily(paths=self.paths, client=NeverClient(),
                           observed_at=datetime(2024, 1, 7, 18, tzinfo=NY),
                           git_commit="abc123")
        self.assertEqual(result["processing_status"], "NO_DATA")
        self.assertEqual(self.paths.state.read_bytes(), before)

    def test_success_is_once_only_and_records_checksums_backup_and_snapshot(self):
        first = self.run_automation()
        self.assertEqual(first["processing_status"], "SUCCESS")
        self.assertEqual(first["row_count"], 4)
        batch = self.root / first["batch_path"]
        self.assertEqual(first["batch_sha256"], hashlib.sha256(batch.read_bytes()).hexdigest())
        self.assertEqual(first["state_checksum_before"], hashlib.sha256(self.original).hexdigest())
        self.assertNotEqual(first["state_checksum_after"], first["state_checksum_before"])
        self.assertTrue((self.root / first["state_backup_path"]).exists())
        self.assertTrue((self.root / first["report_snapshot"]).exists())
        after = self.paths.state.read_bytes()
        second = run_daily(paths=self.paths, client=NeverClient(), observed_at=self.observed,
                           git_commit="abc123")
        self.assertEqual(second["processing_status"], "NO_DATA")
        self.assertEqual(self.paths.state.read_bytes(), after)
        self.assertEqual(len(list(self.paths.bars.glob("*.csv"))), 1)

    def test_deterministic_batch_name_contains_dates_and_sha(self):
        result = self.run_automation()
        name = Path(result["batch_path"]).name
        self.assertEqual(name, f"batch_2024-01-03_to_2024-01-03_{result['batch_sha256'][:12]}.csv")

    def test_concurrent_lock_fails_before_fetch(self):
        self.paths.lock.parent.mkdir(parents=True, exist_ok=True)
        now = self.observed
        with RunnerLock(self.paths.lock, now=now):
            with self.assertRaisesRegex(RunnerLockError, "owns the lock"):
                run_daily(paths=self.paths, client=NeverClient(), observed_at=now,
                          git_commit="abc123")
        self.assertEqual(self.paths.state.read_bytes(), self.original)

    def test_stale_abandoned_lock_is_recovered_deterministically(self):
        self.paths.lock.parent.mkdir(parents=True, exist_ok=True)
        stale = self.observed.astimezone(timezone.utc) - timedelta(hours=7)
        self.paths.lock.write_text(json.dumps({
            "pid": 2_147_483_647, "created_at": stale.isoformat(), "token": "abandoned",
        }), encoding="utf-8")
        with patch("trading_engine.forward.daily_automation._pid_alive", return_value=False):
            result = run_daily(paths=self.paths, client=None, observed_at=self.observed,
                               dry_run=True, git_commit="abc123")
        self.assertEqual(result["processing_status"], "DRY_RUN")
        self.assertFalse(self.paths.lock.exists())

    def test_fetch_and_validation_failures_preserve_state(self):
        for error in (RuntimeError("fetch failed"), ValueError("validation failed")):
            with self.subTest(error=error):
                with patch("trading_engine.forward.daily_automation.fetch_iex_completed_bars",
                           side_effect=error):
                    with self.assertRaises(type(error)):
                        run_daily(paths=self.paths, client=object(), observed_at=self.observed,
                                  git_commit="abc123")
                self.assertEqual(self.paths.state.read_bytes(), self.original)

    def test_processing_failure_preserves_state(self):
        def invalid_fetch(client, *, output_path, **kwargs):
            rows = (OHLCVBar("SPY", self.next, 100, 101, 99, 100, 1),)
            write_bars(output_path, rows)
            return rows
        with patch("trading_engine.forward.daily_automation.fetch_iex_completed_bars",
                   side_effect=invalid_fetch):
            with self.assertRaisesRegex(ValueError, "aligned"):
                run_daily(paths=self.paths, client=object(), observed_at=self.observed,
                          git_commit="abc123")
        self.assertEqual(self.paths.state.read_bytes(), self.original)

    def test_persistence_failure_restores_old_valid_state(self):
        def fail_save(engine, path):
            path.write_text("partial", encoding="utf-8")
            raise OSError("disk failure")
        with self.assertRaisesRegex(OSError, "disk failure"):
            self.run_automation(save_fn=fail_save)
        self.assertEqual(self.paths.state.read_bytes(), self.original)

    def test_reporting_failure_keeps_committed_state(self):
        def fail_report(engine):
            raise RuntimeError("report failed")
        result = self.run_automation(report_fn=fail_report)
        self.assertEqual(result["processing_status"], "REPORTING_FAILED")
        self.assertNotEqual(self.paths.state.read_bytes(), self.original)

    def test_existing_snapshot_is_not_overwritten(self):
        snapshot = self.paths.snapshots / "2024-01-03.json"
        snapshot.parent.mkdir(parents=True)
        snapshot.write_text("original", encoding="utf-8")
        result = self.run_automation()
        self.assertEqual(result["processing_status"], "REPORTING_FAILED")
        self.assertEqual(snapshot.read_text(encoding="utf-8"), "original")

    def test_secrets_are_redacted_from_logs_and_run_record(self):
        secret = "not-for-logs-123"
        with patch.dict(os.environ, {"ALPACA_SECRET_KEY": secret}):
            with patch("trading_engine.forward.daily_automation.fetch_iex_completed_bars",
                       side_effect=RuntimeError(secret)):
                with self.assertRaises(RuntimeError):
                    run_daily(paths=self.paths, client=object(), observed_at=self.observed,
                              git_commit="abc123")
        contents = "".join(path.read_text(encoding="utf-8")
                           for path in (*self.paths.logs.glob("*"), *self.paths.runs.glob("*")))
        self.assertNotIn(secret, contents)
        self.assertIn("[REDACTED]", contents)

    def test_dry_run_does_not_construct_or_call_data_client_or_mutate_state(self):
        result = run_daily(paths=self.paths, client=None, observed_at=self.observed,
                           dry_run=True, git_commit="abc123")
        self.assertEqual(result["processing_status"], "DRY_RUN")
        self.assertEqual(self.paths.state.read_bytes(), self.original)

    def test_source_has_no_real_order_api_or_forward_001_path(self):
        source = Path("src/trading_engine/forward/daily_automation.py").read_text(encoding="utf-8")
        self.assertNotIn("TradingClient", source)
        self.assertNotIn("submit_order", source)
        self.assertNotIn("FORWARD-001", source)


if __name__ == "__main__":
    unittest.main()
