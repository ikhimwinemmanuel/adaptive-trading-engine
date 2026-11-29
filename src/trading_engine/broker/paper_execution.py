"""Durable, risk-limited order execution and reconciliation for FORWARD-003."""

from __future__ import annotations

import json
import os
import tempfile
import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from decimal import Decimal, InvalidOperation, ROUND_DOWN, ROUND_UP
from pathlib import Path

from trading_engine.broker.alpaca_paper import (
    AlpacaPaperBroker, PaperBrokerError, deterministic_client_order_id,
)
from trading_engine.broker.models import OrderSnapshot
from trading_engine.forward.state import load_state, save_state_atomic

EXPERIMENT_ID = "FORWARD-003-PAPER"
ALLOWED_SYMBOLS = frozenset(("SPY", "QQQ", "IWM", "DIA"))
MAX_EXPERIMENT_CAPITAL = Decimal("10000")
MAX_SYMBOL_ALLOCATION = Decimal("2500")
TRANSACTION_COST_ALLOWANCE_RATE = Decimal("0.0002")
MONEY_QUANTUM = Decimal("0.01")
QUANTITY_QUANTUM = Decimal("0.000000001")
ACTIVE_STATUSES = frozenset(("PENDING_SUBMISSION", "ACCEPTED", "PARTIALLY_FILLED"))
TERMINAL_STATUSES = frozenset(("FILLED", "REJECTED", "CANCELLED", "EXPIRED"))


class ExecutionError(RuntimeError): pass
class RiskCheckError(ExecutionError): pass
class ReconciliationError(ExecutionError): pass
class ConcurrentExecutionError(ExecutionError): pass
class UncertainSubmissionError(ExecutionError): pass


@dataclass(frozen=True, slots=True)
class OrderIntent:
    strategy: str
    symbol: str
    side: str
    signal_timestamp: datetime
    execution_timestamp: datetime
    quantity: Decimal | None = None
    notional: Decimal | None = None


@dataclass(frozen=True, slots=True)
class ExecutionPaths:
    root: Path
    state: Path
    audit: Path
    lock: Path
    kill_switch: Path
    result: Path

    @classmethod
    def for_repo(cls, root: Path) -> "ExecutionPaths":
        base = root / "data/forward/FORWARD-003-PAPER"
        return cls(base, base / "state/orders.json", base / "audit/orders.jsonl",
                   base / "execution.lock", base / "KILL_SWITCH",
                   root / "results/FORWARD-003-PAPER/reconciliation/latest.json")

    @classmethod
    def for_smoke_test(cls, root: Path) -> "ExecutionPaths":
        base = root / "data/forward/FORWARD-003-PAPER-SMOKE"
        return cls(base, base / "state/orders.json", base / "audit/orders.jsonl",
                   base / "execution.lock", base / "KILL_SWITCH",
                   root / "results/FORWARD-003-PAPER-SMOKE/reconciliation/latest.json")


class PaperExecutionService:
    def __init__(self, broker: AlpacaPaperBroker, paths: ExecutionPaths, *,
                 execution_authorized: bool = False,
                 max_intent_age: timedelta = timedelta(minutes=5)) -> None:
        self.broker = broker
        self.paths = paths
        self.execution_authorized = execution_authorized
        self.max_intent_age = max_intent_age

    def submit(self, intent: OrderIntent, *, now: datetime,
               authorize_execution: bool = False) -> dict[str, object]:
        now = _utc(now, "now")
        if not self.execution_authorized or authorize_execution is not True:
            raise ExecutionError("paper execution is disabled without explicit authorization")
        with _ExecutionLock(self.paths.lock):
            state = self._load()
            self._require_operational(state)
            normalized = self._validate_intent(intent, now)
            client_id = deterministic_client_order_id(
                EXPERIMENT_ID, normalized.strategy, normalized.symbol, normalized.side,
                normalized.signal_timestamp, normalized.execution_timestamp)
            if client_id in state["orders"]:
                existing_record = state["orders"][client_id]
                expected_amount = (str(normalized.notional) if normalized.side == "BUY"
                                   else str(normalized.quantity))
                recorded_amount = (existing_record["requested_notional"]
                                   if normalized.side == "BUY"
                                   else existing_record["requested_quantity"])
                if (existing_record["strategy"] != normalized.strategy or
                        existing_record["symbol"] != normalized.symbol or
                        existing_record["side"] != normalized.side or
                        recorded_amount != expected_amount):
                    raise RiskCheckError(
                        "duplicate client order ID has conflicting intent details")
                return dict(existing_record)
            try:
                existing = self.broker.find_order_by_client_order_id(client_id)
            except Exception:
                raise RiskCheckError("broker duplicate-order check could not be completed") from None
            if existing is not None:
                state["blocked"] = True; self._save(state)
                self._audit("unexpected_existing_client_order", {
                    "client_order_id": client_id, "broker_order_id": existing.order_id,
                    "status": existing.status, "updated_at": now.isoformat()})
                raise RiskCheckError("unexpected existing broker order; execution blocked")
            self._risk_checks(state, normalized)
            record = {
                "client_order_id": client_id, "broker_order_id": None,
                "strategy": normalized.strategy, "symbol": normalized.symbol,
                "side": normalized.side,
                "requested_quantity": (None if normalized.quantity is None
                                       else str(normalized.quantity)),
                "requested_notional": (None if normalized.notional is None
                                       else str(normalized.notional)),
                "signal_timestamp": normalized.signal_timestamp.isoformat(),
                "execution_timestamp": normalized.execution_timestamp.isoformat(),
                "status": "PENDING_SUBMISSION", "filled_quantity": "0",
                "filled_average_price": None, "updated_at": now.isoformat(),
            }
            state["orders"][client_id] = record
            self._save(state); self._audit("intent_persisted", record)
            try:
                broker_order = self.broker.submit_market_order(
                    symbol=normalized.symbol, quantity=normalized.quantity,
                    notional=normalized.notional,
                    side=normalized.side, client_order_id=client_id,
                    execution_authorized=True)
            except TimeoutError:
                try:
                    broker_order = self.broker.get_order_by_client_order_id(client_id)
                except Exception:
                    record["status"] = "UNKNOWN"; state["blocked"] = True
                    record["updated_at"] = now.isoformat(); self._save(state)
                    self._audit("submission_uncertain", record)
                    raise UncertainSubmissionError(
                        "paper submission timed out and could not be reconciled") from None
            except Exception:
                record["status"] = "UNKNOWN"; state["blocked"] = True
                record["updated_at"] = now.isoformat(); self._save(state)
                self._audit("submission_failed_unknown", record)
                raise ExecutionError("paper order submission failed; execution blocked") from None
            try:
                self._apply_snapshot(record, broker_order, now)
            except ReconciliationError:
                record["status"] = "UNKNOWN"; record["updated_at"] = now.isoformat()
                state["blocked"] = True; self._save(state)
                self._audit("submission_status_unknown", record)
                raise UncertainSubmissionError(
                    "paper submission returned an unknown lifecycle; execution blocked") from None
            try:
                self._block_on_capital_breach(state, now)
            except ReconciliationError:
                state["blocked"] = True; self._save(state)
                raise
            self._save(state); self._audit("submission_reconciled", record)
            return dict(record)

    def reconcile(self, *, now: datetime) -> dict[str, object]:
        now = _utc(now, "now")
        with _ExecutionLock(self.paths.lock):
            state = self._load()
            try:
                broker_orders = {order.client_order_id: order
                                 for order in self.broker.get_open_orders()}
                for client_id, record in state["orders"].items():
                    if record["status"] in TERMINAL_STATUSES:
                        continue
                    snapshot = broker_orders.get(client_id)
                    if snapshot is None:
                        snapshot = self.broker.get_order_by_client_order_id(client_id)
                    self._apply_snapshot(record, snapshot, now)
                self._verify_positions(state)
                self._block_on_capital_breach(state, now)
                state["blocked"] = False
                self._save(state)
                summary = {"experiment_id": EXPERIMENT_ID, "status": "RECONCILED",
                           "updated_at": now.isoformat(),
                           "order_count": len(state["orders"]), "blocked": False}
                self._write_result(summary); self._audit("reconciliation_complete", summary)
                return state
            except Exception as error:
                state["blocked"] = True; self._save(state)
                self._audit("reconciliation_failed", {"updated_at": now.isoformat(),
                                                       "error": type(error).__name__})
                raise ReconciliationError("paper reconciliation failed; execution blocked") from None

    def recover(self, *, now: datetime) -> dict[str, object]:
        """Restart recovery is the same fail-closed broker reconciliation."""
        return self.reconcile(now=now)

    def read_local_state(self) -> dict[str, object]:
        """Read durable local state without contacting Alpaca or mutating it."""
        return self._load()

    def _risk_checks(self, state, intent):
        try:
            account = self.broker.verify_paper_environment()
            positions = self.broker.get_positions()
            open_orders = self.broker.get_open_orders()
            known = set(state["orders"])
            if any(order.client_order_id not in known for order in open_orders):
                raise RiskCheckError("unexpected external open order")
            self._verify_positions(state, positions=positions)
            bases = _local_capital_bases(state)
            reserved = _buy_reservations(state)
            reserved_allowance = _buy_reservation_allowances(state)
            if intent.side == "BUY":
                value = intent.notional
                allowance = _cost_allowance(value)
                symbol_total = bases[intent.symbol]["cost"] + reserved[intent.symbol] + value
                total = (sum(values["cost"] + values["allowance"]
                             for values in bases.values()) + sum(reserved.values()) +
                         sum(reserved_allowance.values()) + value + allowance)
                if symbol_total > MAX_SYMBOL_ALLOCATION or total > MAX_EXPERIMENT_CAPITAL:
                    raise RiskCheckError("paper order exceeds experiment allocation limits")
                cash_required = (sum(reserved.values()) + sum(reserved_allowance.values()) +
                                 value + allowance)
                if cash_required > account.cash:
                    raise RiskCheckError("paper order would rely on leveraged buying power")
            else:
                held = next((p.available_quantity for p in positions
                             if p.symbol == intent.symbol), None)
                if held is None:
                    raise RiskCheckError("confirmed available long holdings are unavailable")
                outstanding_sells = sum(
                    Decimal(r["requested_quantity"]) - Decimal(r["filled_quantity"])
                    for r in state["orders"].values()
                    if r["symbol"] == intent.symbol and r["side"] == "SELL"
                    and r["status"] in ACTIVE_STATUSES)
                if intent.quantity + outstanding_sells > held:
                    raise RiskCheckError("paper sell would create a short position")
        except RiskCheckError:
            raise
        except Exception:
            raise RiskCheckError("paper risk checks could not be completed") from None

    def _verify_positions(self, state, *, positions=None):
        positions = self.broker.get_positions() if positions is None else positions
        actual = {p.symbol: p.quantity for p in positions}
        if any(p.symbol not in ALLOWED_SYMBOLS or p.side != "LONG" for p in positions):
            raise ReconciliationError("unexpected external position")
        expected = {symbol: Decimal("0") for symbol in ALLOWED_SYMBOLS}
        for record in state["orders"].values():
            quantity = Decimal(record["filled_quantity"])
            expected[record["symbol"]] += quantity if record["side"] == "BUY" else -quantity
        if any(expected[symbol] != actual.get(symbol, Decimal("0"))
               for symbol in ALLOWED_SYMBOLS):
            raise ReconciliationError("local and broker positions disagree")

    def _validate_intent(self, intent, now):
        symbol, side = intent.symbol.upper(), intent.side.upper()
        if symbol not in ALLOWED_SYMBOLS: raise RiskCheckError("symbol is not allowed")
        if side not in {"BUY", "SELL"}: raise RiskCheckError("side must be BUY or SELL")
        if side == "BUY":
            if intent.quantity is not None or intent.notional is None:
                raise RiskCheckError("BUY intent requires notional and forbids quantity")
            quantity = None
            notional = _money_down(_positive_decimal(intent.notional, "notional"))
            if notional <= 0: raise RiskCheckError("notional is below the minimum cent")
        else:
            if intent.notional is not None or intent.quantity is None:
                raise RiskCheckError("SELL intent requires quantity and forbids notional")
            quantity = _quantity_down(_positive_decimal(intent.quantity, "quantity"))
            if quantity <= 0: raise RiskCheckError("quantity is below minimum precision")
            notional = None
        signal = _utc(intent.signal_timestamp, "signal_timestamp")
        execution = _utc(intent.execution_timestamp, "execution_timestamp")
        if execution > now or now - execution > self.max_intent_age:
            raise RiskCheckError("order intent is stale or future-dated")
        return OrderIntent(intent.strategy, symbol, side, signal, execution,
                           quantity=quantity, notional=notional)

    def _block_on_capital_breach(self, state, now):
        bases = _local_capital_bases(state)
        reserved = _buy_reservations(state)
        reserved_allowance = _buy_reservation_allowances(state)
        symbol_breaches = [symbol for symbol in ALLOWED_SYMBOLS
                           if bases[symbol]["cost"] + reserved[symbol] >
                           MAX_SYMBOL_ALLOCATION]
        total = (sum(value["cost"] + value["allowance"] for value in bases.values()) +
                 sum(reserved.values()) + sum(reserved_allowance.values()))
        if symbol_breaches or total > MAX_EXPERIMENT_CAPITAL:
            state["blocked"] = True
            details = {"updated_at": now.isoformat(), "total_entry_capital": str(total),
                       "symbol_breaches": sorted(symbol_breaches)}
            self._save(state); self._audit("capital_limit_breach_after_fill", details)
            raise ReconciliationError("post-fill capital limit breach; execution blocked")

    def _require_operational(self, state):
        if self.paths.kill_switch.exists(): raise ExecutionError("kill switch is active")
        if state["blocked"]: raise ExecutionError("execution is blocked pending reconciliation")

    def _load(self):
        if not self.paths.state.exists():
            return {"version": "FORWARD-003-orders-v2", "blocked": False, "orders": {}}
        state = load_state(self.paths.state)
        if state.get("version") != "FORWARD-003-orders-v2":
            raise ExecutionError("unsupported FORWARD-003 order state")
        return state

    def _save(self, state): save_state_atomic(self.paths.state, state)

    def _audit(self, event, details):
        self.paths.audit.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps({"event": event, "details": details}, sort_keys=True,
                          separators=(",", ":"), default=str) + "\n"
        with self.paths.audit.open("a", encoding="utf-8", newline="\n") as handle:
            handle.write(line); handle.flush(); os.fsync(handle.fileno())

    def _write_result(self, value):
        content = json.dumps(value, sort_keys=True, separators=(",", ":")) + "\n"
        self.paths.result.parent.mkdir(parents=True, exist_ok=True)
        descriptor, temporary_name = tempfile.mkstemp(
            prefix=f".{self.paths.result.name}.", dir=self.paths.result.parent)
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as handle:
                handle.write(content); handle.flush(); os.fsync(handle.fileno())
            os.replace(temporary_name, self.paths.result)
        finally:
            try: os.unlink(temporary_name)
            except FileNotFoundError: pass

    @staticmethod
    def _apply_snapshot(record, snapshot: OrderSnapshot, now):
        status = _lifecycle(snapshot.status)
        if status == "UNKNOWN":
            raise ReconciliationError("broker returned an unknown order lifecycle")
        filled = snapshot.filled_quantity
        if filled < Decimal(record["filled_quantity"]):
            raise ReconciliationError("broker filled quantity moved backwards")
        if (record["side"] == "SELL" and
                filled > Decimal(record["requested_quantity"])):
            raise ReconciliationError("broker overfilled order")
        record.update({"broker_order_id": snapshot.order_id, "status": status,
                       "filled_quantity": str(filled),
                       "filled_average_price": (None if snapshot.filled_average_price is None
                                                else str(snapshot.filled_average_price)),
                       "updated_at": now.isoformat()})


class _ExecutionLock:
    def __init__(self, path, *, now=None, stale_after=timedelta(hours=6)):
        self.path, self.token = path, uuid.uuid4().hex
        self.now = (datetime.now(timezone.utc) if now is None else _utc(now, "lock time"))
        self.stale_after = stale_after
    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"token": self.token, "pid": os.getpid(),
                   "created_at": self.now.isoformat()}
        for attempt in range(2):
            try:
                fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                with os.fdopen(fd, "w", encoding="utf-8") as handle:
                    json.dump(payload, handle, sort_keys=True)
                    handle.flush(); os.fsync(handle.fileno())
                return self
            except FileExistsError:
                if attempt or not self._stale_abandoned():
                    raise ConcurrentExecutionError(
                        "another FORWARD-003 execution owns the lock") from None
                self.path.unlink()
        raise ConcurrentExecutionError("FORWARD-003 execution lock could not be acquired")
    def _stale_abandoned(self):
        try:
            value = json.loads(self.path.read_text(encoding="utf-8"))
            created = datetime.fromisoformat(value["created_at"]).astimezone(timezone.utc)
            pid = int(value["pid"])
            return self.now - created > self.stale_after and not _pid_alive(pid)
        except Exception:
            return False
    def __exit__(self, *_):
        try:
            value = json.loads(self.path.read_text(encoding="utf-8"))
            if value.get("token") == self.token: self.path.unlink()
        except FileNotFoundError: pass


def _utc(value, name):
    if value.tzinfo is None or value.utcoffset() is None:
        raise RiskCheckError(f"{name} must be timezone-aware")
    return value.astimezone(timezone.utc)


def _positive_decimal(value, name):
    try: result = Decimal(str(value))
    except (InvalidOperation, ValueError, TypeError):
        raise RiskCheckError(f"{name} must be finite and positive") from None
    if not result.is_finite() or result <= 0:
        raise RiskCheckError(f"{name} must be finite and positive")
    return result


def _money_down(value):
    return value.quantize(MONEY_QUANTUM, rounding=ROUND_DOWN)


def _quantity_down(value):
    return value.quantize(QUANTITY_QUANTUM, rounding=ROUND_DOWN)


def _cost_allowance(value):
    if value <= 0: return Decimal("0")
    return (value * TRANSACTION_COST_ALLOWANCE_RATE).quantize(
        MONEY_QUANTUM, rounding=ROUND_UP)


def _buy_reservations(state):
    reserved = {symbol: Decimal("0") for symbol in ALLOWED_SYMBOLS}
    for record in state["orders"].values():
        if record["status"] in ACTIVE_STATUSES and record["side"] == "BUY":
            requested = Decimal(record["requested_notional"])
            filled_cost = _filled_cost(record)
            reserved[record["symbol"]] += max(Decimal("0"), requested - filled_cost)
    return reserved


def _buy_reservation_allowances(state):
    return {symbol: _cost_allowance(value)
            for symbol, value in _buy_reservations(state).items()}


def _filled_cost(record):
    quantity = Decimal(record["filled_quantity"])
    if quantity == 0: return Decimal("0")
    average = record.get("filled_average_price")
    if average is None:
        raise ReconciliationError("filled order lacks average execution price")
    return quantity * Decimal(average)


def _local_capital_bases(state):
    values = {symbol: {"quantity": Decimal("0"), "cost": Decimal("0"),
                       "allowance": Decimal("0")} for symbol in ALLOWED_SYMBOLS}
    for record in state["orders"].values():
        quantity = Decimal(record["filled_quantity"])
        if quantity == 0: continue
        current = values[record["symbol"]]
        if record["side"] == "BUY":
            cost = _filled_cost(record)
            current["quantity"] += quantity
            current["cost"] += cost
            current["allowance"] += _cost_allowance(cost)
        else:
            if quantity > current["quantity"] or current["quantity"] <= 0:
                raise ReconciliationError("local fills imply a short position")
            fraction = quantity / current["quantity"]
            current["cost"] -= current["cost"] * fraction
            current["allowance"] -= current["allowance"] * fraction
            current["quantity"] -= quantity
            if current["quantity"] == 0:
                current["cost"] = Decimal("0")
                current["allowance"] = Decimal("0")
    return values


def _lifecycle(status):
    value = str(status).upper()
    mapping = {"NEW": "ACCEPTED", "PENDING_NEW": "ACCEPTED", "ACCEPTED": "ACCEPTED",
               "PARTIALLY_FILLED": "PARTIALLY_FILLED", "FILLED": "FILLED",
               "REJECTED": "REJECTED", "CANCELED": "CANCELLED",
               "CANCELLED": "CANCELLED", "EXPIRED": "EXPIRED"}
    return mapping.get(value, "UNKNOWN")


def _pid_alive(pid):
    if pid <= 0: return False
    try: os.kill(pid, 0); return True
    except (OSError, ProcessLookupError): return False
