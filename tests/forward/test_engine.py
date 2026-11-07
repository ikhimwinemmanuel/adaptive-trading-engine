from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import unittest
from unittest.mock import patch

from trading_engine.data.models import OHLCVBar
from trading_engine.features.ema import calculate_ema_features
from trading_engine.forward.engine import ForwardEngine, ForwardError, STRATEGIES
from trading_engine.forward.reporting import current_report
from trading_engine.forward.state import StateIntegrityError

SYMBOLS = ("SPY", "QQQ", "IWM", "DIA")


def panel(timestamp, price=100, *, close=None):
    close = price if close is None else close
    high, low = max(price, close), min(price, close)
    return tuple(OHLCVBar(s, timestamp, price, high, low, close, 1000) for s in SYMBOLS)


class ForwardEngineTests(unittest.TestCase):
    def setUp(self):
        self.t0 = datetime(2024, 1, 2, 15, tzinfo=timezone.utc)  # 10:00 NY
        self.engine = ForwardEngine(self.t0, feed="sip")

    def _cash_ready(self):
        for symbol in SYMBOLS:
            self.engine.regime[symbol] = "CASH"
            self.engine.ema[symbol]["fast"].value = 90
            self.engine.ema[symbol]["slow"].value = 100

    def _queue_long(self, timestamp=None):
        self._cash_ready()
        for symbol in SYMBOLS:
            self.engine.ema[symbol]["fast"].value = 110
        at = self.t0 if timestamp is None else timestamp
        self.engine.process(panel(at), observed_at=at + timedelta(hours=1))

    def test_warmup_cannot_generate_pnl_equity_or_trades(self):
        warm = self.t0 - timedelta(days=4)  # 2023-12-29, an NYSE session
        self.engine.warm_up(panel(warm))
        for name in STRATEGIES:
            self.assertEqual(self.engine.brokers[name].fills, [])
            self.assertEqual(self.engine.equity[name], [])
            self.assertEqual(sum(s.cash for s in self.engine.brokers[name].sleeves.values()), 10_000)

    def test_inherited_long_is_suppressed_until_fresh_transition(self):
        for symbol in SYMBOLS:
            self.engine.regime[symbol] = "LONG"
            self.engine.suppress_inherited[symbol] = True
            self.engine.ema[symbol]["fast"].value = 110
            self.engine.ema[symbol]["slow"].value = 100
        self.engine.process(panel(self.t0), observed_at=self.t0 + timedelta(hours=1))
        self.assertTrue(all(not b.fills for b in self.engine.brokers.values()))
        # Force CASH, then force a genuinely new LONG transition.
        for symbol in SYMBOLS: self.engine.ema[symbol]["fast"].value = 0
        t1 = self.t0 + timedelta(hours=1)
        self.engine.process(panel(t1, 50), observed_at=t1 + timedelta(hours=1))
        for symbol in SYMBOLS: self.engine.ema[symbol]["fast"].value = 200
        t2 = t1 + timedelta(hours=1)
        self.engine.process(panel(t2), observed_at=t2 + timedelta(hours=1))
        t3 = t2 + timedelta(hours=1)
        self.engine.process(panel(t3), observed_at=t3 + timedelta(hours=1))
        self.assertEqual(len(self.engine.brokers[STRATEGIES[0]].fills), 4)

    def test_same_bar_cannot_be_processed_twice(self):
        self.engine.process(panel(self.t0), observed_at=self.t0 + timedelta(hours=1))
        with self.assertRaisesRegex(ForwardError, "duplicate"):
            self.engine.process(panel(self.t0), observed_at=self.t0 + timedelta(hours=1))

    def test_incomplete_hourly_bar_rejected(self):
        with self.assertRaisesRegex(ForwardError, "incomplete"):
            self.engine.process(panel(self.t0), observed_at=self.t0 + timedelta(minutes=59))

    def test_session_rule_reused(self):
        midnight = datetime(2024, 1, 2, tzinfo=timezone.utc)
        with self.assertRaisesRegex(ForwardError, "NYSE"):
            self.engine.process(panel(midnight), observed_at=midnight + timedelta(hours=1))

    def test_malformed_duplicate_and_incomplete_panel_rejected(self):
        with self.assertRaisesRegex(ForwardError, "duplicate"):
            self.engine.process(panel(self.t0) + (panel(self.t0)[0],),
                                observed_at=self.t0 + timedelta(hours=1))
        with self.assertRaisesRegex(ForwardError, "aligned"):
            self.engine.process(panel(self.t0)[:-1], observed_at=self.t0 + timedelta(hours=1))

    def test_restart_restores_identical_state(self):
        self.engine.process(panel(self.t0), observed_at=self.t0 + timedelta(hours=1))
        with TemporaryDirectory() as directory:
            path = Path(directory) / "state.json"
            self.engine.save(path)
            restored = ForwardEngine.restore(path)
            self.assertEqual(restored.to_dict(), self.engine.to_dict())

    def test_corrupted_state_fails_closed(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "state.json"
            self.engine.save(path)
            envelope = json.loads(path.read_text())
            envelope["state"]["feed"] = "iex"
            path.write_text(json.dumps(envelope))
            with self.assertRaisesRegex(StateIntegrityError, "checksum"):
                ForwardEngine.restore(path)

    def test_atomic_state_does_not_replace_on_failed_write(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "state.json"
            self.engine.save(path)
            original = path.read_bytes()
            with patch("trading_engine.forward.state.os.replace", side_effect=OSError("stop")):
                with self.assertRaises(OSError): self.engine.save(path)
            self.assertEqual(path.read_bytes(), original)

    def test_primary_full_sleeve_and_shadow_frozen_fraction(self):
        self.engine.daily_returns = {s: [(-1) ** i * .02 for i in range(20)] for s in SYMBOLS}
        self._queue_long()
        fractions = {s: self.engine.queued["EXP-008-shadow"][s].fraction for s in SYMBOLS}
        self.assertTrue(all(0 < f < 1 for f in fractions.values()))
        t1 = self.t0 + timedelta(hours=1)
        self.engine.process(panel(t1), observed_at=t1 + timedelta(hours=1))
        for symbol in SYMBOLS:
            self.assertEqual(self.engine.brokers["EXP-001-primary"].sleeves[symbol].cash, 0)
            self.assertGreater(self.engine.brokers["EXP-008-shadow"].sleeves[symbol].cash, 0)

    def test_future_bar_does_not_change_prior_fill(self):
        self._queue_long()
        with TemporaryDirectory() as directory:
            path = Path(directory) / "s.json"; self.engine.save(path)
            first = ForwardEngine.restore(path); second = ForwardEngine.restore(path)
            t1 = self.t0 + timedelta(hours=1); t2 = t1 + timedelta(hours=1)
            first.process(panel(t1, 100), observed_at=t1 + timedelta(hours=1))
            second.process(panel(t1, 100) + panel(t2, 1000), observed_at=t2 + timedelta(hours=1))
            self.assertEqual(first.brokers[STRATEGIES[0]].fills[0], second.brokers[STRATEGIES[0]].fills[0])

    def test_ledgers_are_independent(self):
        self.assertIsNot(self.engine.brokers[STRATEGIES[0]], self.engine.brokers[STRATEGIES[1]])
        self.engine.brokers[STRATEGIES[0]].sleeves["SPY"].cash -= 1
        self.assertEqual(self.engine.brokers[STRATEGIES[1]].sleeves["SPY"].cash, 2500)

    def test_explicit_feed_persists_and_never_falls_back(self):
        self.assertEqual(self.engine.feed, "sip")
        with self.assertRaisesRegex(ForwardError, "explicitly"):
            ForwardEngine(self.t0, feed="auto")

    def test_reporting_is_read_only_and_does_not_select_winner(self):
        before = self.engine.to_dict()
        report = current_report(self.engine)
        self.assertFalse(report["winner_selected"])
        self.assertEqual(before, self.engine.to_dict())

    def test_stale_data_rejected(self):
        with self.assertRaisesRegex(ForwardError, "stale"):
            self.engine.process(panel(self.t0), observed_at=self.t0 + timedelta(hours=5),
                                max_staleness=timedelta(hours=2))

    def test_incremental_ema_matches_frozen_batch_feature_logic(self):
        # Directly compare the forward accumulator with the research implementation.
        bars = tuple(OHLCVBar("SPY", self.t0 + timedelta(hours=i), value, value,
                              value, value, 1) for i, value in enumerate(range(1, 121)))
        expected = calculate_ema_features(bars)
        fast = self.engine.ema["SPY"]["fast"]
        slow = self.engine.ema["SPY"]["slow"]
        actual = [(fast.update(bar.close), slow.update(bar.close)) for bar in bars]
        self.assertEqual(actual, [(row.ema_20, row.ema_100) for row in expected])

    def test_configuration_is_frozen_and_does_not_consume_results(self):
        self.assertEqual(self.engine.ema["SPY"]["fast"].period, 20)
        self.assertEqual(self.engine.ema["SPY"]["slow"].period, 100)
        self.assertEqual(self.engine.brokers[STRATEGIES[0]].friction_bps_per_side, 2)
        source = Path("src/trading_engine/forward/engine.py").read_text(encoding="utf-8")
        self.assertNotIn("results/HOLDOUT", source)
        self.assertNotIn("submit_order", source)
