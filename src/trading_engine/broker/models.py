"""Provider-neutral read-only broker models."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal


@dataclass(frozen=True, slots=True)
class AccountSnapshot:
    status: str
    equity: Decimal
    buying_power: Decimal
    cash: Decimal
    currency: str
    trading_blocked: bool
    account_blocked: bool


@dataclass(frozen=True, slots=True)
class PositionSnapshot:
    symbol: str
    side: str
    quantity: Decimal
    available_quantity: Decimal | None
    average_entry_price: Decimal
    market_value: Decimal
    current_price: Decimal
    unrealized_pnl: Decimal


@dataclass(frozen=True, slots=True)
class OrderSnapshot:
    order_id: str
    client_order_id: str
    symbol: str
    side: str
    status: str
    quantity: Decimal | None
    filled_quantity: Decimal
    filled_average_price: Decimal | None
    submitted_at: datetime | None
    filled_at: datetime | None


@dataclass(frozen=True, slots=True)
class MarketClockSnapshot:
    timestamp: datetime
    is_open: bool
    next_open: datetime
    next_close: datetime
