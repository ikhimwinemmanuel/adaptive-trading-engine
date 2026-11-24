from __future__ import annotations

import json
import os
from datetime import date, datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from urllib.error import HTTPError
from zoneinfo import ZoneInfo
from types import SimpleNamespace

import scripts.run_forward_002_daily as daily_script

from trading_engine.data.alignment import REQUIRED_SYMBOLS, write_bars
from trading_engine.data.models import OHLCVBar
from trading_engine.data.session_filter import get_nyse_regular_sessions, phase_one_bar_starts
from trading_engine.forward.daily_automation import DailyPaths, _notify_result, run_daily
from trading_engine.forward.engine import ForwardEngine
from trading_engine.forward.slack_notifier import (
    SlackNotificationError, SlackNotifier, test_message as slack_test_message,
)

NY = ZoneInfo("America/New_York")


class FakeNotifier:
    def __init__(self, error=None):
        self.messages = []
        self.error = error

    def send(self, message):
        self.messages.append(message)
        if self.error:
            raise self.error


class Response:
    status = 200
    def close(self): pass


def start(day, index):
    return phase_one_bar_starts(get_nyse_regular_sessions(day, day)[day])[index]


class SlackNotifierTests(unittest.TestCase):
    def record(self, fills=()):
        return {
            "experiment_id": "FORWARD-002-IEX", "processing_status": "SUCCESS",
            "processed_session": "2026-11-23", "primary_equity": 10001.0,
            "shadow_equity": 10002.0, "primary_cumulative_return": .0001,
            "shadow_cumulative_return": .0002, "primary_completed_trades": 1,
            "shadow_completed_trades": 2, "new_last_processed_timestamp":
            "2026-11-23T20:00:00+00:00", "new_fills": list(fills),
            "new_fill_count": len(fills),
            "new_completed_trade_count": sum(f["side"] == "SELL" for f in fills),
        }

    @staticmethod
    def fill(side="BUY", strategy="EXP-001-primary", symbol="SPY"):
        return {"side": side, "strategy": strategy, "symbol": symbol,
                "execution_timestamp": "2026-11-23T15:00:00+00:00",
                "quantity": 2.5, "execution_price": 501.2,
                "transaction_cost": .25,
                "realized_pnl": 12.0 if side == "SELL" else None}

    def notify(self, fills=()):
        notifier = FakeNotifier()
        with TemporaryDirectory() as directory:
            _notify_result(notifier, self.record(fills), Path(directory) / "log.jsonl")
        return notifier.messages

    def test_success_sends_summary(self):
        messages = self.notify()
        self.assertEqual(len(messages), 1)
        self.assertIn("Status: SUCCESS", messages[0])
        self.assertIn("Primary cumulative return", messages[0])

    def test_buy_fill_sends_separate_trade_message(self):
        messages = self.notify((self.fill("BUY"),))
        self.assertEqual(len(messages), 2)
        self.assertIn("Side: BUY", messages[1])
        self.assertNotIn("Realized PnL", messages[1])

    def test_sell_fill_includes_realized_pnl(self):
        messages = self.notify((self.fill("SELL", "EXP-008-shadow", "QQQ"),))
        self.assertIn("Side: SELL", messages[1])
        self.assertIn("Realized PnL: 12.0", messages[1])

    def test_multiple_fills_each_get_message(self):
        messages = self.notify((self.fill(), self.fill("SELL", "EXP-008-shadow", "DIA")))
        self.assertEqual(len(messages), 3)

    def test_http_success_uses_short_timeout_without_exposing_url(self):
        calls = []
        def opener(request, **kwargs):
            calls.append((request, kwargs)); return Response()
        with patch.dict(os.environ, {"SLACK_WEBHOOK_URL": "https://hooks.invalid/secret"}):
            SlackNotifier(timeout_seconds=2, opener=opener).send("safe")
        self.assertEqual(calls[0][1]["timeout"], 2)

    def test_missing_webhook_timeout_and_http_error_are_safe_errors(self):
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaisesRegex(SlackNotificationError, "not configured"):
                SlackNotifier().send("test")
        for error in (TimeoutError(), HTTPError("https://hidden", 500, "bad", {}, None)):
            with self.subTest(error=error), patch.dict(
                    os.environ, {"SLACK_WEBHOOK_URL": "https://hooks.invalid/secret"}):
                with self.assertRaises(SlackNotificationError) as caught:
                    SlackNotifier(opener=lambda *a, **k: (_ for _ in ()).throw(error)).send("test")
                self.assertNotIn("hooks.invalid", str(caught.exception))

    def test_test_message_is_clearly_labelled(self):
        self.assertEqual(slack_test_message(),
                         "Adaptive Trading Engine\nSlack notification test\nStatus: OK")

    def test_cli_test_slack_bypasses_client_and_trading_runner(self):
        notifier = FakeNotifier()
        with patch.object(daily_script, "_arguments", return_value=SimpleNamespace(
                test_slack=True, dry_run=False, observed_at=None)), patch.object(
                daily_script, "SlackNotifier", return_value=notifier), patch.object(
                daily_script, "AlpacaHistoricalDataClient",
                side_effect=AssertionError("client must not be created")), patch.object(
                daily_script, "run_daily",
                side_effect=AssertionError("state runner must not be called")):
            self.assertEqual(daily_script.main(), 0)
        self.assertEqual(notifier.messages, [slack_test_message()])


class SlackRunnerIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory(); self.root = Path(self.temp.name)
        self.paths = DailyPaths.for_repo(self.root)
        self.paths.state.parent.mkdir(parents=True)
        self.previous = start(date(2024, 1, 2), -1)
        engine = ForwardEngine(datetime(2024, 1, 1, tzinfo=NY), feed="iex")
        engine.warmed_up = True; engine.last_processed_timestamp = self.previous
        engine.save(self.paths.state)
        self.before = self.paths.state.read_bytes()
        self.next = start(date(2024, 1, 3), 0)
        self.observed = self.next + timedelta(hours=1, minutes=1)

    def tearDown(self): self.temp.cleanup()

    def fake_fetch(self, client, *, output_path, **kwargs):
        rows = tuple(OHLCVBar(s, self.next, 100, 101, 99, 100.5, 1000)
                     for s in REQUIRED_SYMBOLS)
        write_bars(output_path, rows); return rows

    def successful_run(self, notifier):
        with patch("trading_engine.forward.daily_automation.fetch_iex_completed_bars",
                   side_effect=self.fake_fetch):
            return run_daily(paths=self.paths, client=object(), notifier=notifier,
                             observed_at=self.observed, git_commit="abc")

    def test_no_data_sends_nothing(self):
        notifier = FakeNotifier()
        result = run_daily(paths=self.paths, client=object(), notifier=notifier,
                           observed_at=datetime(2024, 1, 3, 9, 45, tzinfo=NY),
                           git_commit="abc")
        self.assertEqual(result["processing_status"], "NO_DATA")
        self.assertEqual(notifier.messages, [])

    def test_failure_sends_safe_failure_and_preserves_state(self):
        notifier = FakeNotifier()
        with patch("trading_engine.forward.daily_automation.fetch_iex_completed_bars",
                   side_effect=RuntimeError("provider failed")):
            with self.assertRaises(RuntimeError):
                run_daily(paths=self.paths, client=object(), notifier=notifier,
                          observed_at=self.observed, git_commit="abc")
        self.assertEqual(self.paths.state.read_bytes(), self.before)
        self.assertIn("Status: FAILURE", notifier.messages[0])
        self.assertIn("not intentionally advanced", notifier.messages[0])

    def test_slack_failure_after_commit_does_not_corrupt_state_or_leak_webhook(self):
        webhook = "https://hooks.invalid/do-not-log-this"
        notifier = FakeNotifier(SlackNotificationError(webhook))
        with patch.dict(os.environ, {"SLACK_WEBHOOK_URL": webhook}), patch(
                "trading_engine.forward.daily_automation.fetch_iex_completed_bars",
                side_effect=self.fake_fetch):
            result = run_daily(paths=self.paths, client=object(), notifier=notifier,
                               observed_at=self.observed, git_commit="abc")
        self.assertEqual(result["processing_status"], "SUCCESS")
        self.assertEqual(result["notification_status"], "FAILED")
        self.assertNotEqual(self.paths.state.read_bytes(), self.before)
        ForwardEngine.restore(self.paths.state)
        evidence = "".join(p.read_text(encoding="utf-8")
                           for p in (*self.paths.logs.glob("*"), *self.paths.runs.glob("*")))
        self.assertNotIn(webhook, evidence)

    def test_missing_webhook_does_not_corrupt_committed_state(self):
        with patch.dict(os.environ, {}, clear=True):
            result = self.successful_run(SlackNotifier())
        self.assertEqual(result["processing_status"], "SUCCESS")
        self.assertEqual(result["notification_status"], "FAILED")
        ForwardEngine.restore(self.paths.state)

    def test_slack_timeout_does_not_corrupt_committed_state(self):
        notifier = SlackNotifier(opener=lambda *a, **k: (_ for _ in ()).throw(TimeoutError()))
        with patch.dict(os.environ, {"SLACK_WEBHOOK_URL": "https://hooks.invalid/secret"}):
            result = self.successful_run(notifier)
        self.assertEqual(result["processing_status"], "SUCCESS")
        self.assertEqual(result["notification_status"], "FAILED")
        ForwardEngine.restore(self.paths.state)

    def test_slack_http_error_does_not_corrupt_committed_state(self):
        error = HTTPError("https://hidden", 500, "bad", {}, None)
        notifier = SlackNotifier(opener=lambda *a, **k: (_ for _ in ()).throw(error))
        with patch.dict(os.environ, {"SLACK_WEBHOOK_URL": "https://hooks.invalid/secret"}):
            result = self.successful_run(notifier)
        self.assertEqual(result["processing_status"], "SUCCESS")
        self.assertEqual(result["notification_status"], "FAILED")
        ForwardEngine.restore(self.paths.state)


if __name__ == "__main__": unittest.main()
