from __future__ import annotations

from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import json

from trading_engine.broker.models import AccountSnapshot, OrderSnapshot, PositionSnapshot
from trading_engine.broker.paper_execution import (
    ConcurrentExecutionError, ExecutionError, ExecutionPaths, OrderIntent,
    PaperExecutionService, ReconciliationError, RiskCheckError,
    UncertainSubmissionError, _ExecutionLock,
)

NOW = datetime(2026, 11, 25, 15, tzinfo=timezone.utc)


def snapshot(status="ACCEPTED", filled="0", client_id="pending", symbol="SPY",
             side="BUY", price=None):
    return OrderSnapshot("broker-1", client_id, symbol, side, status, Decimal("1"),
                         Decimal(filled), None if price is None else Decimal(price), NOW, None)


def position(symbol="SPY", quantity="1", price="100"):
    quantity, price = Decimal(quantity), Decimal(price)
    return PositionSnapshot(symbol, "LONG", quantity, quantity, price,
                            quantity * price, price, Decimal("0"))


class Broker:
    def __init__(self):
        self.account = AccountSnapshot("ACTIVE", Decimal("10000"), Decimal("20000"),
                                       Decimal("10000"), "USD", False, False)
        self.positions = (); self.open_orders = (); self.submit_count = 0
        self.submission = snapshot(); self.lookup = self.submission
        self.submit_error = None; self.lookup_error = None
        self.existing = None; self.find_error = None
    def verify_paper_environment(self): return self.account
    def get_positions(self): return self.positions
    def get_open_orders(self): return self.open_orders
    def submit_market_order(self, **kwargs):
        self.submit_count += 1
        if self.submit_error: raise self.submit_error
        self.submission = snapshot(self.submission.status, str(self.submission.filled_quantity),
                                   kwargs["client_order_id"], kwargs["symbol"], kwargs["side"],
                                   None if self.submission.filled_average_price is None else
                                   str(self.submission.filled_average_price))
        self.lookup = self.submission
        return self.submission
    def get_order_by_client_order_id(self, value):
        if self.lookup_error: raise self.lookup_error
        result = self.lookup
        return OrderSnapshot(result.order_id, value, result.symbol, result.side, result.status,
                             result.quantity, result.filled_quantity,
                             result.filled_average_price, result.submitted_at, result.filled_at)
    def find_order_by_client_order_id(self, value):
        if self.find_error: raise self.find_error
        return self.existing


class PaperExecutionTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory(); self.root = Path(self.temp.name)
        self.paths = ExecutionPaths.for_repo(self.root); self.broker = Broker()
        self.service = PaperExecutionService(self.broker, self.paths,
                                             execution_authorized=True)
    def tearDown(self): self.temp.cleanup()
    def intent(self, **changes):
        values = dict(strategy="EXP-001-primary", symbol="SPY", side="BUY",
                      signal_timestamp=NOW - timedelta(hours=1),
                      execution_timestamp=NOW - timedelta(minutes=1),
                      quantity=None, notional=Decimal("100"))
        values.update(changes)
        if values["side"].upper() == "SELL" and "quantity" not in changes:
            values["quantity"], values["notional"] = Decimal("1"), None
        return OrderIntent(**values)
    def submit(self, intent=None):
        return self.service.submit(intent or self.intent(), now=NOW,
                                   authorize_execution=True)

    def test_successful_submission_persists_intent_first(self):
        record = self.submit()
        self.assertEqual(record["status"], "ACCEPTED")
        self.assertEqual(self.broker.submit_count, 1)
        self.assertTrue(self.paths.state.exists()); self.assertTrue(self.paths.audit.exists())
        self.assertIn("intent_persisted", self.paths.audit.read_text(encoding="utf-8"))

    def test_execution_is_disabled_by_default_and_requires_per_call_authorization(self):
        disabled = PaperExecutionService(self.broker, self.paths)
        with self.assertRaisesRegex(ExecutionError, "disabled"):
            disabled.submit(self.intent(), now=NOW, authorize_execution=True)
        with self.assertRaisesRegex(ExecutionError, "disabled"):
            self.service.submit(self.intent(), now=NOW)
        self.assertEqual(self.broker.submit_count, 0)

    def test_duplicate_is_returned_without_resubmission(self):
        first = self.submit(); second = self.submit()
        self.assertEqual(first["client_order_id"], second["client_order_id"])
        self.assertEqual(self.broker.submit_count, 1)

    def test_duplicate_id_with_changed_amount_is_rejected(self):
        self.submit()
        with self.assertRaisesRegex(RiskCheckError, "conflicting intent"):
            self.submit(self.intent(notional=Decimal("101")))
        self.assertEqual(self.broker.submit_count, 1)

    def test_timeout_reconciles_by_client_id_without_retry(self):
        self.broker.submit_error = TimeoutError()
        record = self.submit()
        self.assertEqual(record["status"], "ACCEPTED")
        self.assertEqual(self.broker.submit_count, 1)

    def test_unresolved_timeout_blocks_future_execution(self):
        self.broker.submit_error = TimeoutError(); self.broker.lookup_error = RuntimeError()
        with self.assertRaises(UncertainSubmissionError): self.submit()
        with self.assertRaisesRegex(ExecutionError, "blocked"): self.submit(self.intent(symbol="QQQ"))

    def test_partial_fill_is_reconciled_idempotently(self):
        record = self.submit(); client_id = record["client_order_id"]
        partial = snapshot("PARTIALLY_FILLED", ".4", client_id, price="100.5")
        self.broker.open_orders = (partial,); self.broker.lookup = partial
        self.broker.positions = (position(quantity=".4", price="100.5"),)
        state = self.service.reconcile(now=NOW + timedelta(minutes=1))
        self.assertEqual(state["orders"][client_id]["filled_quantity"], "0.4")
        self.assertTrue(self.paths.result.exists())
        again = self.service.reconcile(now=NOW + timedelta(minutes=2))
        self.assertEqual(again["orders"][client_id]["filled_quantity"], "0.4")

    def test_rejected_and_cancelled_lifecycle_states(self):
        for status, expected in (("REJECTED", "REJECTED"), ("CANCELED", "CANCELLED")):
            with self.subTest(status=status):
                self.broker.submission = snapshot(status)
                record = self.submit(self.intent(symbol="SPY" if status == "REJECTED" else "QQQ"))
                self.assertEqual(record["status"], expected)

    def test_restart_recovery_loads_durable_state(self):
        record = self.submit(); client_id = record["client_order_id"]
        self.broker.open_orders = (self.broker.lookup,)
        restarted = PaperExecutionService(self.broker, self.paths, execution_authorized=True)
        state = restarted.recover(now=NOW + timedelta(minutes=1))
        self.assertIn(client_id, state["orders"])

    def test_reconciliation_mismatch_blocks_execution(self):
        self.submit(); self.broker.positions = (position(quantity="1"),)
        with self.assertRaises(ReconciliationError):
            self.service.reconcile(now=NOW + timedelta(minutes=1))
        with self.assertRaisesRegex(ExecutionError, "blocked"):
            self.submit(self.intent(symbol="QQQ"))

    def test_capital_and_symbol_limits(self):
        with self.assertRaisesRegex(RiskCheckError, "allocation"):
            self.submit(self.intent(notional=Decimal("2500.01")))
        self.assertEqual(self.broker.submit_count, 0)

    def test_leveraged_buying_power_is_never_used(self):
        self.broker.account = AccountSnapshot("ACTIVE", Decimal("10000"), Decimal("50000"),
                                              Decimal("50"), "USD", False, False)
        with self.assertRaisesRegex(RiskCheckError, "leveraged"):
            self.submit()

    def test_short_selling_is_rejected(self):
        with self.assertRaisesRegex(RiskCheckError, "available long holdings"):
            self.submit(self.intent(side="SELL"))

    def test_invalid_stale_and_disallowed_intents_fail_closed(self):
        for intent in (self.intent(notional=Decimal("0")), self.intent(symbol="AAPL"),
                       self.intent(execution_timestamp=NOW - timedelta(minutes=6))):
            with self.subTest(intent=intent), self.assertRaises(RiskCheckError): self.submit(intent)

    def test_kill_switch_prevents_submission(self):
        self.paths.kill_switch.parent.mkdir(parents=True); self.paths.kill_switch.touch()
        with self.assertRaisesRegex(ExecutionError, "kill switch"): self.submit()

    def test_concurrent_execution_fails_closed(self):
        with _ExecutionLock(self.paths.lock):
                with self.assertRaises(ConcurrentExecutionError): self.submit()

    def test_stale_abandoned_lock_can_be_recovered_without_weakening_live_lock(self):
        self.paths.lock.parent.mkdir(parents=True)
        self.paths.lock.write_text(json.dumps({
            "token": "abandoned", "pid": 2_147_483_647,
            "created_at": (NOW - timedelta(hours=7)).isoformat(),
        }), encoding="utf-8")
        with patch("trading_engine.broker.paper_execution._pid_alive", return_value=False):
            with _ExecutionLock(self.paths.lock, now=NOW):
                self.assertTrue(self.paths.lock.exists())
        self.assertFalse(self.paths.lock.exists())

    def test_unexpected_external_order_fails_risk_checks(self):
        self.broker.open_orders = (snapshot(client_id="external"),)
        with self.assertRaisesRegex(RiskCheckError, "external"):
            self.submit()

    def test_existing_closed_broker_order_with_same_client_id_blocks(self):
        self.broker.existing = snapshot("REJECTED", client_id="existing")
        with self.assertRaisesRegex(RiskCheckError, "existing broker order"):
            self.submit()
        self.assertIn("unexpected_existing_client_order",
                      self.paths.audit.read_text(encoding="utf-8"))

    def test_submission_error_and_audit_never_echo_secrets(self):
        self.broker.submit_error = RuntimeError("api-key-value secret-key-value")
        with self.assertRaises(ExecutionError) as caught: self.submit()
        evidence = str(caught.exception) + self.paths.audit.read_text(encoding="utf-8")
        self.assertNotIn("api-key-value", evidence)
        self.assertNotIn("secret-key-value", evidence)

    def test_transaction_cost_allowance_is_reserved_and_rounded_up(self):
        self.broker.account = AccountSnapshot("ACTIVE", Decimal("10000"), Decimal("50000"),
                                              Decimal("100.01"), "USD", False, False)
        with self.assertRaisesRegex(RiskCheckError, "leveraged"):
            self.submit(self.intent(notional=Decimal("100")))

    def test_unknown_broker_lifecycle_blocks_execution(self):
        self.broker.submission = snapshot("SUSPENDED")
        with self.assertRaises(UncertainSubmissionError): self.submit()
        self.assertIn("submission_status_unknown",
                      self.paths.audit.read_text(encoding="utf-8"))
        with self.assertRaisesRegex(ExecutionError, "blocked"):
            self.submit(self.intent(symbol="QQQ"))

    def test_duplicate_sell_reservation_prevents_second_sell(self):
        self.broker.submission = snapshot("FILLED", "1", price="100")
        self.submit()
        self.broker.positions = (position(quantity="1", price="100"),)
        self.broker.submission = snapshot("ACCEPTED", "0", side="SELL")
        self.submit(self.intent(side="SELL"))
        later = self.intent(side="SELL",
                            signal_timestamp=NOW - timedelta(minutes=30),
                            execution_timestamp=NOW - timedelta(seconds=30))
        with self.assertRaisesRegex(RiskCheckError, "short"):
            self.submit(later)

    def test_post_fill_capital_breach_blocks_and_audits(self):
        self.broker.submission = snapshot("FILLED", "26", price="100")
        with self.assertRaisesRegex(ReconciliationError, "capital limit"):
            self.submit()
        audit = self.paths.audit.read_text(encoding="utf-8")
        self.assertIn("capital_limit_breach_after_fill", audit)
        with self.assertRaisesRegex(ExecutionError, "blocked"):
            self.submit(self.intent(symbol="QQQ"))

    def test_market_appreciation_does_not_count_as_new_entry_allocation(self):
        self.broker.submission = snapshot("FILLED", "1", price="100")
        record = self.submit(); client_id = record["client_order_id"]
        filled = snapshot("FILLED", "1", client_id, price="100")
        self.broker.lookup = filled; self.broker.open_orders = ()
        self.broker.positions = (position(quantity="1", price="1000"),)
        state = self.service.reconcile(now=NOW + timedelta(minutes=1))
        self.assertFalse(state["blocked"])


if __name__ == "__main__": unittest.main()
