"""Read-only, fail-closed Alpaca paper-broker adapter for FORWARD-003."""

from __future__ import annotations

import hashlib
import os
import re
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation, ROUND_DOWN
from typing import Callable

from alpaca.trading.client import TradingClient
from alpaca.common.exceptions import APIError
from alpaca.trading.enums import OrderSide, QueryOrderStatus, TimeInForce
from alpaca.trading.requests import GetOrdersRequest, MarketOrderRequest
from dotenv import load_dotenv
from requests.exceptions import Timeout as RequestsTimeout

from trading_engine.broker.models import (
    AccountSnapshot, MarketClockSnapshot, OrderSnapshot, PositionSnapshot,
)

CLIENT_ORDER_ID_LIMIT = 128
_SAFE = re.compile(r"[^a-z0-9-]+")


class PaperBrokerError(RuntimeError):
    """A safe operational failure in the paper-broker adapter."""


class AlpacaPaperBroker:
    """Read-only Alpaca paper access; no order mutation API is exposed."""

    def __init__(self, *, client_factory: Callable[..., object] = TradingClient) -> None:
        load_dotenv()
        api_key = os.getenv("ALPACA_API_KEY")
        secret_key = os.getenv("ALPACA_SECRET_KEY")
        missing = [name for name, value in (
            ("ALPACA_API_KEY", api_key), ("ALPACA_SECRET_KEY", secret_key)
        ) if not value or not value.strip()]
        if missing:
            raise PaperBrokerError(
                "Missing required Alpaca environment variable(s): " + ", ".join(missing)
            )
        try:
            self.__client = client_factory(
                api_key=api_key.strip(), secret_key=secret_key.strip(), paper=True
            )
        except Exception:
            raise PaperBrokerError("Could not initialize Alpaca paper client") from None
        self.__paper = True

    def verify_paper_environment(self) -> AccountSnapshot:
        if self.__paper is not True:
            raise PaperBrokerError("Alpaca paper environment verification failed closed")
        account = self.get_account()
        if account.status.upper() != "ACTIVE":
            raise PaperBrokerError("Alpaca paper account is not active")
        return account

    def get_account(self) -> AccountSnapshot:
        try:
            value = self.__client.get_account()
            return AccountSnapshot(
                status=_enum(value.status), equity=_decimal(value.equity, "equity"),
                buying_power=_decimal(value.buying_power, "buying power"),
                cash=_decimal(value.cash, "cash"),
                currency=str(value.currency), trading_blocked=bool(value.trading_blocked),
                account_blocked=bool(value.account_blocked),
            )
        except PaperBrokerError:
            raise
        except Exception:
            raise PaperBrokerError("Alpaca paper account request failed") from None

    def get_positions(self) -> tuple[PositionSnapshot, ...]:
        try:
            values = self.__client.get_all_positions()
            return tuple(sorted((_position(value) for value in values), key=lambda p: p.symbol))
        except PaperBrokerError:
            raise
        except Exception:
            raise PaperBrokerError("Alpaca paper positions request failed") from None

    def get_open_orders(self) -> tuple[OrderSnapshot, ...]:
        try:
            request = GetOrdersRequest(status=QueryOrderStatus.OPEN)
            return tuple(sorted((_order(value) for value in self.__client.get_orders(filter=request)),
                                key=lambda order: (order.submitted_at or datetime.min.replace(
                                    tzinfo=timezone.utc), order.order_id)))
        except PaperBrokerError:
            raise
        except Exception:
            raise PaperBrokerError("Alpaca paper open-orders request failed") from None

    def get_market_clock(self) -> MarketClockSnapshot:
        try:
            value = self.__client.get_clock()
            return MarketClockSnapshot(value.timestamp, bool(value.is_open),
                                       value.next_open, value.next_close)
        except Exception:
            raise PaperBrokerError("Alpaca paper market-clock request failed") from None

    def get_order(self, order_id: str) -> OrderSnapshot:
        if not order_id or not order_id.strip():
            raise ValueError("order_id is required")
        try:
            return _order(self.__client.get_order_by_id(order_id.strip()))
        except Exception:
            raise PaperBrokerError("Alpaca paper order request failed") from None

    def get_order_by_client_order_id(self, client_order_id: str) -> OrderSnapshot:
        if not client_order_id or not client_order_id.strip():
            raise ValueError("client_order_id is required")
        try:
            return _order(self.__client.get_order_by_client_id(client_order_id.strip()))
        except Exception:
            raise PaperBrokerError("Alpaca paper client-order request failed") from None

    def find_order_by_client_order_id(self, client_order_id: str) -> OrderSnapshot | None:
        """Return an existing order, distinguishing a true 404 from read failure."""
        if not client_order_id or not client_order_id.strip():
            raise ValueError("client_order_id is required")
        try:
            return _order(self.__client.get_order_by_client_id(client_order_id.strip()))
        except APIError as error:
            if error.status_code == 404:
                return None
            raise PaperBrokerError("Alpaca paper duplicate-order check failed") from None
        except Exception:
            raise PaperBrokerError("Alpaca paper duplicate-order check failed") from None

    def submit_market_order(self, *, symbol: str, side: str,
                            client_order_id: str,
                            quantity: Decimal | None = None,
                            notional: Decimal | None = None,
                            execution_authorized: bool = False) -> OrderSnapshot:
        """Submit only an explicitly authorized DAY paper market order."""
        if execution_authorized is not True:
            raise PaperBrokerError("paper order execution is not explicitly authorized")
        normalized_side = str(side).upper()
        if normalized_side not in {"BUY", "SELL"}:
            raise ValueError("side must be BUY or SELL")
        if normalized_side == "BUY" and (notional is None or quantity is not None):
            raise ValueError("BUY market orders require notional and forbid quantity")
        if normalized_side == "SELL" and (quantity is None or notional is not None):
            raise ValueError("SELL market orders require quantity and forbid notional")
        try:
            request_notional = (None if notional is None else
                                float(notional.quantize(Decimal("0.01"), rounding=ROUND_DOWN)))
            request_quantity = (None if quantity is None else
                                 float(quantity.quantize(Decimal("0.000000001"),
                                                         rounding=ROUND_DOWN)))
            request = MarketOrderRequest(
                symbol=str(symbol).upper(), qty=request_quantity, notional=request_notional,
                side=OrderSide.BUY if normalized_side == "BUY" else OrderSide.SELL,
                time_in_force=TimeInForce.DAY, extended_hours=False,
                client_order_id=client_order_id,
            )
            return _order(self.__client.submit_order(order_data=request))
        except (PaperBrokerError, ValueError):
            raise
        except (TimeoutError, RequestsTimeout):
            raise TimeoutError("Alpaca paper submission timed out") from None
        except Exception:
            raise PaperBrokerError("Alpaca paper order submission failed") from None


def deterministic_client_order_id(
    experiment: str, strategy: str, symbol: str, side: str,
    signal_timestamp: datetime, execution_timestamp: datetime | None = None,
) -> str:
    """Create a stable Alpaca-safe ID without submitting an order."""
    if signal_timestamp.tzinfo is None or signal_timestamp.utcoffset() is None:
        raise ValueError("signal_timestamp must be timezone-aware")
    if execution_timestamp is not None and (
            execution_timestamp.tzinfo is None or execution_timestamp.utcoffset() is None):
        raise ValueError("execution_timestamp must be timezone-aware")
    normalized_side = _component(side)
    if normalized_side not in {"buy", "sell"}:
        raise ValueError("side must be BUY or SELL")
    signal = signal_timestamp.astimezone(timezone.utc).strftime("%Y%m%dT%H%M%SZ").lower()
    execution = (None if execution_timestamp is None else
                 execution_timestamp.astimezone(timezone.utc).strftime(
                     "%Y%m%dT%H%M%SZ").lower())
    components = [_component(experiment), _component(strategy), _component(symbol),
                  normalized_side, signal]
    if execution is not None:
        components.append(execution)
    logical = "-".join(components)
    digest = hashlib.sha256(logical.encode("ascii")).hexdigest()[:12]
    maximum_prefix = CLIENT_ORDER_ID_LIMIT - len(digest) - 1
    prefix = logical[:maximum_prefix].rstrip("-")
    return f"{prefix}-{digest}"


def _component(value: str) -> str:
    normalized = _SAFE.sub("-", str(value).strip().lower()).strip("-")
    if not normalized:
        raise ValueError("client order ID components cannot be empty")
    return normalized


def _enum(value) -> str:
    return str(getattr(value, "value", value)).upper()


def _decimal(value, name: str, *, optional: bool = False) -> Decimal | None:
    if value is None and optional:
        return None
    try:
        return Decimal(str(value))
    except (InvalidOperation, TypeError, ValueError):
        raise PaperBrokerError(f"Alpaca returned invalid {name}") from None


def _position(value) -> PositionSnapshot:
    return PositionSnapshot(
        symbol=str(value.symbol).upper(), side=_enum(value.side),
        quantity=_decimal(value.qty, "position quantity"),
        available_quantity=_decimal(getattr(value, "qty_available", None),
                                    "available position quantity", optional=True),
        average_entry_price=_decimal(value.avg_entry_price, "average entry price"),
        market_value=_decimal(value.market_value, "market value"),
        current_price=_decimal(value.current_price, "current price"),
        unrealized_pnl=_decimal(value.unrealized_pl, "unrealized PnL"),
    )


def _order(value) -> OrderSnapshot:
    return OrderSnapshot(
        order_id=str(value.id), client_order_id=str(value.client_order_id),
        symbol=str(value.symbol).upper(), side=_enum(value.side), status=_enum(value.status),
        quantity=_decimal(value.qty, "order quantity", optional=True),
        filled_quantity=_decimal(value.filled_qty, "filled quantity"),
        filled_average_price=_decimal(value.filled_avg_price, "filled average price",
                                      optional=True),
        submitted_at=value.submitted_at, filled_at=value.filled_at,
    )
