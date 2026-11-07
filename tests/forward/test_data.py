from __future__ import annotations

import csv
import json
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from alpaca.data.enums import DataFeed

from trading_engine.data.alignment import REQUIRED_SYMBOLS, sha256_file, write_bars
from trading_engine.data.models import OHLCVBar
from trading_engine.data.session_filter import get_nyse_regular_sessions, phase_one_bar_starts
from trading_engine.features.ema import calculate_ema_features
from trading_engine.forward.data import (
    ForwardDataAccessError, build_forward_warmup, fetch_completed_forward_bars,
)
from trading_engine.forward.engine import ForwardEngine, STRATEGIES
from trading_engine.forward.io import read_bars_csv


def session_bars(day: date, base: float) -> tuple[OHLCVBar, ...]:
    session = get_nyse_regular_sessions(day, day)[day]
    rows = [OHLCVBar(symbol, timestamp, value, value, value, value, 1000)
            for index, timestamp in enumerate(phase_one_bar_starts(session))
            for symbol in REQUIRED_SYMBOLS
            for value in [base + index + REQUIRED_SYMBOLS.index(symbol) * .1]]
    return tuple(sorted(rows, key=lambda bar: (bar.timestamp, bar.symbol)))


def trading_days(start: date, end: date) -> list[date]:
    return sorted(get_nyse_regular_sessions(start, end))


class FakeClient:
    def __init__(self, bars):
        self.bars = tuple(bars)
        self.calls = []

    def fetch_bars(self, symbols, start, end, *, feed):
        self.calls.append((tuple(symbols), start, end, feed))
        return list(self.bars)


class SubscriptionErrorClient(FakeClient):
    def fetch_bars(self, symbols, start, end, *, feed):
        self.calls.append((tuple(symbols), start, end, feed))
        raise RuntimeError("subscription does not permit querying recent SIP data")


class ForwardDataTests(unittest.TestCase):
    def _sources(self, root: Path):
        dev_days = trading_days(date(2024, 10, 1), date(2024, 12, 31))[-30:]
        development = tuple(bar for i, day in enumerate(dev_days)
                            for bar in session_bars(day, 80 + i))
        hold_days = trading_days(date(2026, 8, 20), date(2026, 9, 30))[-22:]
        holdout = tuple(bar for i, day in enumerate(hold_days)
                        for bar in session_bars(day, 130 + i))
        dev_path = root / "development.csv"
        dev_meta = root / "development.json"
        hold_path = root / "holdout.csv"
        hold_meta = root / "holdout.json"
        write_bars(dev_path, development)
        dev_meta.write_text(json.dumps({"aligned_dataset_sha256": sha256_file(dev_path)}))
        with hold_path.open("w", newline="", encoding="utf-8") as output:
            fields = ["symbol", "timestamp", "open", "high", "low", "close", "volume",
                      "ema_20", "ema_100", "signal"]
            writer = csv.DictWriter(output, fieldnames=fields, lineterminator="\n")
            writer.writeheader()
            for bar in holdout:
                writer.writerow({"symbol": bar.symbol, "timestamp": bar.timestamp.isoformat(),
                                 "open": bar.open, "high": bar.high, "low": bar.low,
                                 "close": bar.close, "volume": bar.volume,
                                 "ema_20": 1, "ema_100": 1, "signal": "CASH"})
        hold_meta.write_text(json.dumps({"holdout_signals_sha256": sha256_file(hold_path)}))
        return development, holdout, dev_path, dev_meta, hold_path, hold_meta

    def test_future_activation_fails_before_client_invocation_in_utc(self):
        client = FakeClient(())
        activation = datetime.fromisoformat("2026-11-09T09:30:00-05:00")
        now = datetime.fromisoformat("2026-11-09T14:29:59+00:00")
        with TemporaryDirectory() as directory:
            root = Path(directory)
            with self.assertRaisesRegex(ValueError, "pre-activation history must actually exist"):
                build_forward_warmup(client, root=Path.cwd(), activation=activation,
                    development_path=root / "missing-development.csv",
                    development_metadata_path=root / "missing-development.json",
                    holdout_path=root / "missing-holdout.csv",
                    holdout_metadata_path=root / "missing-holdout.json",
                    output_path=root / "warmup.csv", metadata_path=root / "warmup.json",
                    now_utc=now)
        self.assertEqual(client.calls, [])

    def test_recent_sip_subscription_error_has_forward_specific_message(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            _, _, dev_path, dev_meta, hold_path, hold_meta = self._sources(root)
            client = SubscriptionErrorClient(())
            activation = datetime(2026, 10, 2, 14, tzinfo=timezone.utc)
            with self.assertRaisesRegex(ForwardDataAccessError, "no IEX fallback was attempted"):
                build_forward_warmup(client, root=Path.cwd(), activation=activation,
                    development_path=dev_path, development_metadata_path=dev_meta,
                    holdout_path=hold_path, holdout_metadata_path=hold_meta,
                    output_path=root / "out.csv", metadata_path=root / "out.json",
                    now_utc=datetime(2026, 10, 3, tzinfo=timezone.utc))
            self.assertEqual(client.calls[0][3], DataFeed.SIP)

    def test_current_time_must_be_timezone_aware_before_any_request(self):
        client = FakeClient(())
        with TemporaryDirectory() as directory:
            root = Path(directory)
            with self.assertRaisesRegex(ValueError, "current UTC time must be timezone-aware"):
                build_forward_warmup(client, root=Path.cwd(),
                    activation=datetime(2026, 10, 2, tzinfo=timezone.utc),
                    development_path=root / "d.csv", development_metadata_path=root / "d.json",
                    holdout_path=root / "h.csv", holdout_metadata_path=root / "h.json",
                    output_path=root / "o.csv", metadata_path=root / "o.json",
                    now_utc=datetime(2026, 10, 3))
        self.assertEqual(client.calls, [])

    def test_canonical_builder_preserves_continuous_ema_and_volatility_context(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            development, holdout, dev_path, dev_meta, hold_path, hold_meta = self._sources(root)
            post = session_bars(date(2026, 10, 1), 160)
            activation = datetime(2026, 10, 2, 14, tzinfo=timezone.utc)
            output, metadata_path = root / "warmup.csv", root / "warmup.json"
            build_forward_warmup(FakeClient(post), root=Path.cwd(), activation=activation,
                development_path=dev_path, development_metadata_path=dev_meta,
                holdout_path=hold_path, holdout_metadata_path=hold_meta,
                output_path=output, metadata_path=metadata_path)
            combined = tuple((*development, *holdout, *post))
            expected = calculate_ema_features(combined)
            actual = calculate_ema_features(read_bars_csv(output))
            self.assertEqual([(r.ema_20, r.ema_100) for r in actual],
                             [(r.ema_20, r.ema_100) for r in expected])
            metadata = json.loads(metadata_path.read_text())
            self.assertEqual(metadata["activation_timestamp"], activation.isoformat())
            self.assertEqual(metadata["warmup_sha256"], sha256_file(output))
            self.assertGreaterEqual(metadata["completed_session_count"], 21)
            # A restarted, short calculation demonstrably has a different state.
            restarted = calculate_ema_features(combined[-120:])
            self.assertNotEqual(restarted[-1].ema_100, expected[-1].ema_100)
            engine = ForwardEngine(activation)
            engine.warm_up(read_bars_csv(output))
            self.assertTrue(all(len(engine.daily_returns[s]) >= 20 for s in REQUIRED_SYMBOLS))
            self.assertTrue(all(not engine.brokers[n].fills for n in STRATEGIES))
            self.assertTrue(all(not engine.equity[n] for n in STRATEGIES))

    def test_builder_rejects_download_at_or_after_activation(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            _, _, dev_path, dev_meta, hold_path, hold_meta = self._sources(root)
            activation = datetime(2026, 10, 2, 14, tzinfo=timezone.utc)
            bad = session_bars(date(2026, 10, 2), 170)
            with self.assertRaisesRegex(ValueError, "outside"):
                build_forward_warmup(FakeClient(bad), root=Path.cwd(), activation=activation,
                    development_path=dev_path, development_metadata_path=dev_meta,
                    holdout_path=hold_path, holdout_metadata_path=hold_meta,
                    output_path=root / "out.csv", metadata_path=root / "out.json")

    def test_forward_fetch_starts_after_last_and_excludes_incomplete_tail(self):
        day = date(2026, 10, 1)
        starts = phase_one_bar_starts(get_nyse_regular_sessions(day, day)[day])
        last = starts[1].astimezone(timezone.utc)
        observed = starts[4].astimezone(timezone.utc) + timedelta(minutes=30)
        raw = tuple(OHLCVBar(s, timestamp, 100, 100, 100, 100, 1)
                    for timestamp in starts[2:5] for s in REQUIRED_SYMBOLS)
        client = FakeClient(raw)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "batch.csv"
            rows = fetch_completed_forward_bars(client, last_processed_timestamp=last,
                                                 observed_at=observed, output_path=path)
            self.assertEqual(client.calls[0][1], last + timedelta(hours=1))
            self.assertTrue(all(row.timestamp + timedelta(hours=1) <= observed for row in rows))
            self.assertNotIn(starts[4], {row.timestamp for row in rows})

    def test_fetch_alignment_removes_incomplete_timestamp_without_imputation(self):
        day = date(2026, 10, 1)
        starts = phase_one_bar_starts(get_nyse_regular_sessions(day, day)[day])
        last = starts[0].astimezone(timezone.utc)
        complete_group = [OHLCVBar(s, starts[1], 100, 100, 100, 100, 1) for s in REQUIRED_SYMBOLS]
        incomplete_group = [OHLCVBar(s, starts[2], 100, 100, 100, 100, 1) for s in REQUIRED_SYMBOLS[:-1]]
        with TemporaryDirectory() as directory:
            rows = fetch_completed_forward_bars(
                FakeClient(complete_group + incomplete_group), last_processed_timestamp=last,
                observed_at=starts[3], output_path=Path(directory) / "batch.csv")
            self.assertEqual({r.timestamp for r in rows}, {starts[1]})
            self.assertEqual(len(rows), 4)

    def test_sip_cannot_silently_become_iex(self):
        with TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "SIP-versioned"):
                fetch_completed_forward_bars(FakeClient(()),
                    last_processed_timestamp=datetime(2026, 10, 1, tzinfo=timezone.utc),
                    observed_at=datetime(2026, 10, 2, tzinfo=timezone.utc),
                    output_path=Path(directory) / "x.csv", feed=DataFeed.IEX)

    def test_duplicate_out_of_order_and_malformed_downloads_fail(self):
        day = date(2026, 10, 1)
        starts = phase_one_bar_starts(get_nyse_regular_sessions(day, day)[day])
        last = starts[0].astimezone(timezone.utc)
        valid = [OHLCVBar(s, starts[1], 100, 100, 100, 100, 1) for s in REQUIRED_SYMBOLS]
        cases = [valid + [valid[0]], list(reversed(valid + [
            OHLCVBar(s, starts[2], 100, 100, 100, 100, 1) for s in REQUIRED_SYMBOLS]))]
        for rows in cases:
            with self.subTest(size=len(rows)), TemporaryDirectory() as directory:
                with self.assertRaisesRegex(ValueError, "validation"):
                    fetch_completed_forward_bars(FakeClient(rows),
                        last_processed_timestamp=last, observed_at=starts[3],
                        output_path=Path(directory) / "x.csv")
        with self.assertRaises(ValueError):
            OHLCVBar("SPY", starts[1], -1, 1, -1, 1, 1)
