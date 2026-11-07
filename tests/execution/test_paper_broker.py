from datetime import datetime, timezone
import unittest

from trading_engine.execution.paper_broker import PaperBroker


class PaperBrokerTests(unittest.TestCase):
    def setUp(self):
        self.time = datetime(2024, 1, 2, 15, tzinfo=timezone.utc)
        self.broker = PaperBroker(("SPY", "QQQ", "IWM", "DIA"))

    def test_fractional_deterministic_costs_and_round_trip(self):
        buy = self.broker.buy("SPY", 100, 1, self.time, self.time)
        self.assertAlmostEqual(buy.shares, 2500 / 100.02)
        self.assertAlmostEqual(buy.transaction_cost, buy.shares * .02)
        sell = self.broker.sell("SPY", 110, self.time, self.time)
        self.assertAlmostEqual(sell.execution_price, 109.978)
        self.assertGreater(sell.realized_pnl, 0)

    def test_rejects_leverage_fraction(self):
        with self.assertRaisesRegex(ValueError, "fraction"):
            self.broker.buy("SPY", 100, 1.01, self.time, self.time)

    def test_never_creates_negative_cash_or_short_position(self):
        self.broker.buy("SPY", 100, .4, self.time, self.time)
        self.assertGreaterEqual(self.broker.sleeves["SPY"].cash, 0)
        self.broker.sell("SPY", 100, self.time, self.time)
        self.assertEqual(self.broker.sleeves["SPY"].shares, 0)
        with self.assertRaisesRegex(ValueError, "empty"):
            self.broker.sell("SPY", 100, self.time, self.time)

    def test_exact_universe_required_for_marking(self):
        with self.assertRaisesRegex(ValueError, "exact"):
            self.broker.mark({"SPY": 100})

    def test_broker_has_no_order_submission_api(self):
        forbidden = ("submit_order", "place_order", "live_order", "alpaca")
        self.assertTrue(all(not hasattr(self.broker, name) for name in forbidden))
