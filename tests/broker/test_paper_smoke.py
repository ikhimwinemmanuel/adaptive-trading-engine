from __future__ import annotations

from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from trading_engine.broker.models import (
    AccountSnapshot,
    MarketClockSnapshot,
    OrderSnapshot,
    PositionSnapshot,
)
from trading_engine.broker.paper_execution import (
    ExecutionError,
    ExecutionPaths,
    UncertainSubmissionError,
)
from trading_engine.broker.paper_smoke import PaperSmokeController, SmokeTestError

NOW = datetime(2026, 11, 27, 15, tzinfo=timezone.utc)


def order(
    status="ACCEPTED",
    *,
    client_id="pending",
    side="BUY",
    filled="0",
    price=None,
):
    return OrderSnapshot(
        "broker-order",
        client_id,
        "SPY",
        side,
        status,
        Decimal(filled) if filled != "0" else None,
        Decimal(filled),
        None if price is None else Decimal(price),
        NOW,
        NOW if status == "FILLED" else None,
    )


def position(quantity="0.25", price="100"):
    quantity_value = Decimal(quantity)
    price_value = Decimal(price)
    return PositionSnapshot(
        "SPY",
        "LONG",
        quantity_value,
        quantity_value,
        price_value,
        quantity_value * price_value,
        price_value,
        Decimal("0"),
    )


class SmokeBroker:
    def __init__(self):
        self.account = AccountSnapshot(
            "ACTIVE",
            Decimal("100000"),
            Decimal("200000"),
            Decimal("100000"),
            "USD",
            False,
            False,
        )
        self.clock = MarketClockSnapshot(
            NOW, True, NOW + timedelta(days=1), NOW + timedelta(hours=6)
        )
        self.positions = ()
        self.open_orders = ()
        self.submission = order()
        self.lookup = self.submission
        self.submit_error = None
        self.lookup_error = None
        self.submit_count = 0
        self.last_submission = None

    def verify_paper_environment(self):
        return self.account

    def get_market_clock(self):
        return self.clock

    def get_positions(self):
        return self.positions

    def get_open_orders(self):
        return self.open_orders

    def find_order_by_client_order_id(self, _client_id):
        return None

    def get_order_by_client_order_id(self, client_id):
        if self.lookup_error:
            raise self.lookup_error
        value = self.lookup
        return OrderSnapshot(
            value.order_id,
            client_id,
            value.symbol,
            value.side,
            value.status,
            value.quantity,
            value.filled_quantity,
            value.filled_average_price,
            value.submitted_at,
            value.filled_at,
        )

    def submit_market_order(self, **values):
        self.submit_count += 1
        self.last_submission = values
        if self.submit_error:
            raise self.submit_error
        template = self.submission
        result = OrderSnapshot(
            template.order_id,
            values["client_order_id"],
            values["symbol"],
            values["side"],
            template.status,
            template.quantity,
            template.filled_quantity,
            template.filled_average_price,
            template.submitted_at,
            template.filled_at,
        )
        self.lookup = result
        return result


class PaperSmokeTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.paths = ExecutionPaths.for_smoke_test(self.root)
        self.broker = SmokeBroker()
        self.controller = PaperSmokeController(
            self.broker, self.paths, execution_authorized=True
        )

    def tearDown(self):
        self.temp.cleanup()

    def test_preflight_is_read_only_and_requires_clean_paper_account(self):
        report = self.controller.preflight()
        self.assertEqual(report["environment"], "PAPER")
        self.assertFalse(self.paths.state.exists())
        self.broker.positions = (position(),)
        with self.assertRaisesRegex(SmokeTestError, "not clean"):
            self.controller.preflight()

    def test_buy_requires_open_market_and_explicit_authorization(self):
        self.broker.clock = MarketClockSnapshot(
            NOW, False, NOW + timedelta(days=1), NOW + timedelta(days=1, hours=6)
        )
        with self.assertRaisesRegex(SmokeTestError, "market is closed"):
            self.controller.buy(now=NOW, authorize_execution=True)
        self.assertEqual(self.broker.submit_count, 0)

        self.broker.clock = MarketClockSnapshot(
            NOW, True, NOW + timedelta(days=1), NOW + timedelta(hours=6)
        )
        with self.assertRaisesRegex(ExecutionError, "authorization"):
            self.controller.buy(now=NOW, authorize_execution=False)
        self.assertEqual(self.broker.submit_count, 0)

    def test_buy_submits_exactly_25_dollar_notional_and_no_quantity(self):
        record = self.controller.buy(now=NOW, authorize_execution=True)
        self.assertEqual(record["requested_notional"], "25.00")
        self.assertIsNone(record["requested_quantity"])
        self.assertEqual(self.broker.last_submission["notional"], Decimal("25.00"))
        self.assertIsNone(self.broker.last_submission["quantity"])
        self.assertEqual(self.broker.submit_count, 1)

    def test_duplicate_buy_is_prevented_by_isolated_durable_state(self):
        self.controller.buy(now=NOW, authorize_execution=True)
        with self.assertRaisesRegex(SmokeTestError, "not clean"):
            self.controller.buy(now=NOW, authorize_execution=True)
        self.assertEqual(self.broker.submit_count, 1)

    def test_uncertain_buy_is_never_retried(self):
        self.broker.submit_error = TimeoutError()
        self.broker.lookup_error = RuntimeError("still unavailable")
        with self.assertRaises(UncertainSubmissionError):
            self.controller.buy(now=NOW, authorize_execution=True)
        self.broker.submit_error = None
        self.broker.lookup_error = None
        with self.assertRaisesRegex(SmokeTestError, "not clean"):
            self.controller.buy(now=NOW + timedelta(minutes=1), authorize_execution=True)
        self.assertEqual(self.broker.submit_count, 1)

    def test_partial_buy_fill_cannot_be_sold(self):
        self.broker.submission = order("PARTIALLY_FILLED", filled="0.1", price="100")
        buy = self.controller.buy(now=NOW, authorize_execution=True)
        partial = order(
            "PARTIALLY_FILLED",
            client_id=buy["client_order_id"],
            filled="0.1",
            price="100",
        )
        self.broker.open_orders = (partial,)
        self.broker.lookup = partial
        self.broker.positions = (position("0.1"),)
        with self.assertRaisesRegex(SmokeTestError, "fully filled"):
            self.controller.sell(
                now=NOW + timedelta(minutes=1), authorize_execution=True
            )
        self.assertEqual(self.broker.submit_count, 1)

    def test_sell_uses_only_confirmed_available_long_quantity(self):
        self.broker.submission = order("FILLED", filled="0.25", price="100")
        self.controller.buy(now=NOW, authorize_execution=True)
        self.broker.positions = (position("0.25"),)
        self.broker.submission = order("ACCEPTED", side="SELL")
        record = self.controller.sell(
            now=NOW + timedelta(minutes=1), authorize_execution=True
        )
        self.assertEqual(record["requested_quantity"], "0.250000000")
        self.assertIsNone(record["requested_notional"])
        self.assertEqual(self.broker.last_submission["quantity"], Decimal("0.250000000"))
        self.assertEqual(self.broker.submit_count, 2)

    def test_final_reconciliation_reports_positions_orders_and_realized_pnl(self):
        self.broker.submission = order("FILLED", filled="0.25", price="100")
        self.controller.buy(now=NOW, authorize_execution=True)
        self.broker.positions = (position("0.25"),)
        self.broker.submission = order("FILLED", side="SELL", filled="0.25", price="110")
        self.controller.sell(
            now=NOW + timedelta(minutes=1), authorize_execution=True
        )
        self.broker.positions = ()
        self.broker.open_orders = ()
        report = self.controller.reconcile(now=NOW + timedelta(minutes=2))
        self.assertEqual(report["positions"], ())
        self.assertEqual(report["open_orders"], ())
        self.assertEqual(report["realized_pnl"], Decimal("2.50"))
        self.assertTrue(self.paths.audit.exists())
        self.assertTrue(self.paths.result.exists())

    def test_terminal_sell_is_not_resubmitted(self):
        self.broker.submission = order("FILLED", filled="0.25", price="100")
        self.controller.buy(now=NOW, authorize_execution=True)
        self.broker.positions = (position("0.25"),)
        self.broker.submission = order("REJECTED", side="SELL")
        self.controller.sell(
            now=NOW + timedelta(minutes=1), authorize_execution=True
        )
        with self.assertRaisesRegex(SmokeTestError, "already exists"):
            self.controller.sell(
                now=NOW + timedelta(minutes=2), authorize_execution=True
            )
        self.assertEqual(self.broker.submit_count, 2)

    def test_smoke_artifacts_are_isolated_from_strategy_and_forward_002(self):
        values = " ".join(
            str(getattr(self.paths, name))
            for name in ("root", "state", "audit", "lock", "kill_switch", "result")
        )
        self.assertIn("FORWARD-003-PAPER-SMOKE", values)
        self.assertNotIn("FORWARD-002", values)
        self.assertNotEqual(
            self.paths.state, ExecutionPaths.for_repo(self.root).state
        )

    def test_naive_time_is_rejected_without_submission(self):
        with self.assertRaisesRegex(SmokeTestError, "timezone-aware"):
            self.controller.buy(now=NOW.replace(tzinfo=None), authorize_execution=True)
        self.assertEqual(self.broker.submit_count, 0)


if __name__ == "__main__":
    unittest.main()
