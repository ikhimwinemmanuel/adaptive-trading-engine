"""Controlled, manually sequenced FORWARD-003 paper-broker smoke test."""

from __future__ import annotations

from datetime import datetime, timezone
from decimal import Decimal

from trading_engine.broker.paper_execution import (
    ACTIVE_STATUSES,
    ExecutionPaths,
    OrderIntent,
    PaperExecutionService,
)

SMOKE_STRATEGY = "broker-smoke"
SMOKE_SYMBOL = "SPY"
SMOKE_BUY_NOTIONAL = Decimal("25.00")


class SmokeTestError(RuntimeError):
    pass


class PaperSmokeController:
    def __init__(self, broker, paths: ExecutionPaths, *, execution_authorized=False):
        self.broker = broker
        self.paths = paths
        self.service = PaperExecutionService(
            broker, paths, execution_authorized=execution_authorized)

    def preflight(self) -> dict[str, object]:
        account = self.broker.verify_paper_environment()
        positions = self.broker.get_positions()
        orders = self.broker.get_open_orders()
        state = self.service.read_local_state()
        clean = not positions and not orders and not state["orders"] and not state["blocked"]
        if not clean:
            raise SmokeTestError("paper account or isolated smoke state is not clean")
        return {
            "status": "OK",
            "environment": "PAPER",
            "account_status": account.status,
            "positions": 0,
            "open_orders": 0,
            "smoke_state_clean": True,
        }

    def buy(self, *, now: datetime, authorize_execution=False):
        self.preflight()
        instant = _utc(now)
        self._require_open_market()
        intent = OrderIntent(
            SMOKE_STRATEGY,
            SMOKE_SYMBOL,
            "BUY",
            instant,
            instant,
            notional=SMOKE_BUY_NOTIONAL,
        )
        return self.service.submit(
            intent, now=instant, authorize_execution=authorize_execution
        )

    def reconcile(self, *, now: datetime) -> dict[str, object]:
        state = self.service.reconcile(now=_utc(now))
        positions = self.broker.get_positions()
        open_orders = self.broker.get_open_orders()
        return {
            "state": state,
            "positions": positions,
            "open_orders": open_orders,
            "realized_pnl": _realized_pnl(state),
        }

    def sell(self, *, now: datetime, authorize_execution=False):
        instant = _utc(now)
        report = self.reconcile(now=instant)
        state = report["state"]
        buys = [record for record in state["orders"].values()
                if record["symbol"] == SMOKE_SYMBOL and record["side"] == "BUY"]
        if len(buys) != 1 or buys[0]["status"] != "FILLED":
            raise SmokeTestError("confirmed fully filled smoke BUY is required before SELL")
        if any(record["status"] in ACTIVE_STATUSES for record in state["orders"].values()):
            raise SmokeTestError("an unresolved smoke order prevents SELL")
        if any(record["side"] == "SELL" for record in state["orders"].values()):
            raise SmokeTestError(
                "a smoke SELL intent already exists; it will not be resubmitted"
            )
        positions = report["positions"]
        if len(positions) != 1 or positions[0].symbol != SMOKE_SYMBOL:
            raise SmokeTestError("expected exactly one confirmed SPY smoke position")
        available = positions[0].available_quantity
        if available is None or available <= 0:
            raise SmokeTestError("confirmed available SPY quantity is required before SELL")
        self._require_open_market()
        intent = OrderIntent(
            SMOKE_STRATEGY,
            SMOKE_SYMBOL,
            "SELL",
            instant,
            instant,
            quantity=available,
        )
        return self.service.submit(
            intent, now=instant, authorize_execution=authorize_execution
        )

    def _require_open_market(self):
        clock = self.broker.get_market_clock()
        if not clock.is_open:
            raise SmokeTestError(
                f"regular market is closed; next open is {clock.next_open.isoformat()}")


def _realized_pnl(state) -> Decimal | None:
    quantity = Decimal("0")
    cost = Decimal("0")
    realized = Decimal("0")
    completed_sell = False
    for record in state["orders"].values():
        filled = Decimal(record["filled_quantity"])
        if filled == 0:
            continue
        average = record.get("filled_average_price")
        if average is None:
            raise SmokeTestError("filled smoke order lacks average price")
        value = filled * Decimal(average)
        if record["side"] == "BUY":
            quantity += filled
            cost += value
        else:
            if filled > quantity:
                raise SmokeTestError("smoke fills imply a short position")
            allocated_cost = cost * filled / quantity
            realized += value - allocated_cost
            cost -= allocated_cost
            quantity -= filled
            completed_sell = True
    return realized if completed_sell else None


def _utc(value: datetime) -> datetime:
    if value.tzinfo is None or value.utcoffset() is None:
        raise SmokeTestError("timestamp must be timezone-aware")
    return value.astimezone(timezone.utc)
