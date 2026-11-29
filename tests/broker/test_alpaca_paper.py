from __future__ import annotations

from datetime import datetime, timezone
from decimal import Decimal
from io import StringIO
import os
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from contextlib import redirect_stdout
from requests.exceptions import Timeout as RequestsTimeout

from alpaca.trading.enums import OrderSide, QueryOrderStatus, TimeInForce

from trading_engine.broker.alpaca_paper import (
    CLIENT_ORDER_ID_LIMIT, AlpacaPaperBroker, PaperBrokerError,
    deterministic_client_order_id,
)
import scripts.verify_alpaca_paper as verify_script

CREDS = {"ALPACA_API_KEY": "unit-key", "ALPACA_SECRET_KEY": "unit-secret"}


def account(status="ACTIVE"):
    return SimpleNamespace(status=status, equity="100000.25", buying_power="200000.50",
                           cash="100000.25", currency="USD", trading_blocked=False,
                           account_blocked=False)


def position(symbol="QQQ"):
    return SimpleNamespace(symbol=symbol, side="long", qty="1.25", qty_available="1.0",
                           avg_entry_price="400.10", market_value="510.20",
                           current_price="408.16", unrealized_pl="10.075")


def order(symbol="SPY", side="buy"):
    return SimpleNamespace(id="order-1", client_order_id="client-1", symbol=symbol,
                           side=side, status="new", qty="2.5", filled_qty="0",
                           filled_avg_price=None,
                           submitted_at=datetime(2026, 11, 24, 15, tzinfo=timezone.utc),
                           filled_at=None)


class FakeClient:
    def __init__(self):
        self.account = account(); self.positions = [position()]; self.orders = [order()]
        self.filters = []; self.submissions = []
        self.clock = SimpleNamespace(
            timestamp=datetime(2026, 11, 24, 15, tzinfo=timezone.utc),
            is_open=True,
            next_open=datetime(2026, 11, 25, 14, 30, tzinfo=timezone.utc),
            next_close=datetime(2026, 11, 24, 21, tzinfo=timezone.utc),
        )

    def get_account(self): return self.account
    def get_all_positions(self): return self.positions
    def get_orders(self, filter=None): self.filters.append(filter); return self.orders
    def get_order_by_id(self, value): return self.orders[0]
    def get_order_by_client_id(self, value): return self.orders[0]
    def get_clock(self): return self.clock

    def submit_order(self, *args, **kwargs):
        self.submissions.append(kwargs["order_data"]); return self.orders[0]
    def cancel_orders(self, *args, **kwargs): raise AssertionError("forbidden mutation")
    def close_all_positions(self, *args, **kwargs): raise AssertionError("forbidden mutation")


class AlpacaPaperAdapterTests(unittest.TestCase):
    def make(self, fake=None):
        fake = fake or FakeClient(); calls = []
        def factory(**kwargs): calls.append(kwargs); return fake
        with patch.dict(os.environ, CREDS, clear=True):
            broker = AlpacaPaperBroker(client_factory=factory)
        return broker, fake, calls

    def test_client_is_always_created_with_paper_true(self):
        _, _, calls = self.make()
        self.assertIs(calls[0]["paper"], True)
        self.assertNotIn("url_override", calls[0])

    def test_missing_credentials_fails_safely_before_client_creation(self):
        called = False
        def factory(**kwargs):
            nonlocal called; called = True
        with patch.dict(os.environ, {}, clear=True), patch(
                "trading_engine.broker.alpaca_paper.load_dotenv"), self.assertRaisesRegex(
                PaperBrokerError, "Missing required") as caught:
            AlpacaPaperBroker(client_factory=factory)
        self.assertFalse(called)
        self.assertNotIn("unit-secret", str(caught.exception))

    def test_account_read_and_active_verification_succeed(self):
        broker, _, _ = self.make()
        snapshot = broker.verify_paper_environment()
        self.assertEqual(snapshot.status, "ACTIVE")
        self.assertEqual(snapshot.equity, Decimal("100000.25"))
        self.assertEqual(snapshot.buying_power, Decimal("200000.50"))

    def test_inactive_account_fails_closed(self):
        fake = FakeClient(); fake.account = account("INACTIVE")
        broker, _, _ = self.make(fake)
        with self.assertRaisesRegex(PaperBrokerError, "not active"):
            broker.verify_paper_environment()

    def test_account_failure_is_safe_and_does_not_echo_credentials(self):
        class Broken(FakeClient):
            def get_account(self): raise RuntimeError("unit-key unit-secret")
        broker, _, _ = self.make(Broken())
        with self.assertRaises(PaperBrokerError) as caught:
            broker.get_account()
        self.assertEqual(str(caught.exception), "Alpaca paper account request failed")

    def test_positions_are_provider_neutral_and_sorted(self):
        fake = FakeClient(); fake.positions = [position("SPY"), position("DIA")]
        broker, _, _ = self.make(fake)
        positions = broker.get_positions()
        self.assertEqual([item.symbol for item in positions], ["DIA", "SPY"])
        self.assertEqual(positions[0].quantity, Decimal("1.25"))
        self.assertEqual(positions[0].side, "LONG")

    def test_open_orders_are_normalized_and_request_only_open(self):
        broker, fake, _ = self.make()
        orders = broker.get_open_orders()
        self.assertEqual(orders[0].symbol, "SPY")
        self.assertEqual(orders[0].quantity, Decimal("2.5"))
        self.assertEqual(fake.filters[0].status, QueryOrderStatus.OPEN)

    def test_individual_order_lookups_are_read_only(self):
        broker, _, _ = self.make()
        self.assertEqual(broker.get_order("order-1").order_id, "order-1")
        self.assertEqual(broker.get_order_by_client_order_id("client-1").client_order_id,
                         "client-1")

    def test_market_clock_is_normalized_without_mutation(self):
        broker, fake, _ = self.make()
        clock = broker.get_market_clock()
        self.assertTrue(clock.is_open)
        self.assertEqual(clock.timestamp, fake.clock.timestamp)
        self.assertEqual(clock.next_close, fake.clock.next_close)

    def test_read_operations_never_invoke_mutation_methods(self):
        broker, _, _ = self.make()
        broker.verify_paper_environment(); broker.get_positions(); broker.get_open_orders()

    def test_adapter_order_submission_is_disabled_by_default(self):
        broker, _, _ = self.make()
        with self.assertRaisesRegex(PaperBrokerError, "not explicitly authorized"):
            broker.submit_market_order(symbol="SPY", notional=Decimal("100"), side="BUY",
                                       client_order_id="test")
        for name in ("cancel_orders", "replace_order", "close_position",
                     "close_all_positions"):
            self.assertFalse(hasattr(broker, name))

    def test_authorized_request_is_fractional_day_market_without_extended_hours(self):
        broker, fake, _ = self.make()
        broker.submit_market_order(symbol="spy", notional=Decimal("100.129"), side="BUY",
                                   client_order_id="forward-003-test",
                                   execution_authorized=True)
        request = fake.submissions[0]
        self.assertEqual(request.symbol, "SPY")
        self.assertIsNone(request.qty)
        self.assertEqual(request.notional, 100.12)
        self.assertEqual(request.side, OrderSide.BUY)
        self.assertEqual(request.time_in_force, TimeInForce.DAY)
        self.assertFalse(request.extended_hours)

    def test_authorized_sell_is_quantity_based_and_conservatively_rounded(self):
        broker, fake, _ = self.make()
        broker.submit_market_order(symbol="SPY", quantity=Decimal("1.1234567899"),
                                   side="SELL", client_order_id="forward-003-sell",
                                   execution_authorized=True)
        request = fake.submissions[0]
        self.assertEqual(request.qty, 1.123456789)
        self.assertIsNone(request.notional)

    def test_sdk_transport_timeout_is_exposed_for_client_id_reconciliation(self):
        fake = FakeClient()
        fake.submit_order = lambda **kwargs: (_ for _ in ()).throw(RequestsTimeout())
        broker, _, _ = self.make(fake)
        with self.assertRaises(TimeoutError):
            broker.submit_market_order(symbol="SPY", notional=Decimal("100"), side="BUY",
                                       client_order_id="forward-003-timeout",
                                       execution_authorized=True)

    def test_broker_package_does_not_reference_forward_002(self):
        sources = "".join(path.read_text(encoding="utf-8")
                          for path in Path("src/trading_engine/broker").glob("*.py"))
        self.assertNotIn("FORWARD-002", sources)
        self.assertNotIn("forward_002", sources)


class ClientOrderIdTests(unittest.TestCase):
    timestamp = datetime(2026, 11, 24, 15, tzinfo=timezone.utc)

    def identifier(self, **changes):
        values = {"experiment": "FORWARD-003", "strategy": "EXP-001-primary",
                  "symbol": "QQQ", "side": "BUY", "signal_timestamp": self.timestamp}
        values.update(changes)
        return deterministic_client_order_id(**values)

    def test_is_deterministic_safe_and_bounded(self):
        first = self.identifier(); second = self.identifier()
        self.assertEqual(first, second)
        self.assertLessEqual(len(first), CLIENT_ORDER_ID_LIMIT)
        self.assertRegex(first, r"^[a-z0-9-]+$")

    def test_logical_changes_produce_different_ids(self):
        baseline = self.identifier()
        variants = (
            self.identifier(symbol="SPY"), self.identifier(side="SELL"),
            self.identifier(signal_timestamp=self.timestamp.replace(hour=16)),
        )
        self.assertEqual(len(set((baseline, *variants))), 4)

    def test_long_components_never_exceed_alpaca_limit(self):
        value = self.identifier(experiment="X" * 300, strategy="Y" * 300,
                                symbol="Z" * 300)
        self.assertEqual(len(value), CLIENT_ORDER_ID_LIMIT)

    def test_execution_timestamp_participates_when_available(self):
        first = self.identifier(execution_timestamp=self.timestamp)
        second = self.identifier(execution_timestamp=self.timestamp.replace(minute=1))
        self.assertNotEqual(first, second)

    def test_naive_timestamp_and_invalid_side_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "timezone-aware"):
            self.identifier(signal_timestamp=datetime(2026, 1, 1))
        with self.assertRaisesRegex(ValueError, "BUY or SELL"):
            self.identifier(side="SHORT")


class VerificationCliTests(unittest.TestCase):
    def test_cli_performs_only_read_only_summary_calls(self):
        class Broker:
            def verify_paper_environment(self):
                return SimpleNamespace(status="ACTIVE", equity=Decimal("100000"),
                                       buying_power=Decimal("200000"))
            def get_positions(self): return ()
            def get_open_orders(self): return ()
        output = StringIO()
        with patch.object(verify_script, "AlpacaPaperBroker", return_value=Broker()), \
                redirect_stdout(output):
            verify_script.main()
        text = output.getvalue()
        self.assertIn("Environment: PAPER", text)
        self.assertIn("Open positions: 0", text)
        self.assertIn("No orders submitted.", text)
        self.assertNotIn("account_id", text.lower())


if __name__ == "__main__": unittest.main()
