"""Deterministic, long-only fractional-share paper execution."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from math import isfinite


@dataclass(frozen=True, slots=True)
class PaperFill:
    symbol: str
    side: str
    signal_timestamp: datetime
    execution_timestamp: datetime
    open_price: float
    execution_price: float
    shares: float
    transaction_cost: float
    realized_pnl: float | None


@dataclass(slots=True)
class Sleeve:
    cash: float
    shares: float = 0.0
    entry_cash: float | None = None
    entry_price: float | None = None


@dataclass(slots=True)
class PaperBroker:
    """Four independent cash sleeves with no order-submission capability."""

    symbols: tuple[str, ...]
    initial_capital: float = 10_000.0
    friction_bps_per_side: float = 2.0
    sleeves: dict[str, Sleeve] = field(init=False)
    fills: list[PaperFill] = field(default_factory=list)
    cumulative_transaction_costs: float = 0.0

    def __post_init__(self) -> None:
        if (not self.symbols or self.initial_capital <= 0
                or self.friction_bps_per_side < 0):
            raise ValueError("invalid paper broker configuration")
        capital = self.initial_capital / len(self.symbols)
        self.sleeves = {symbol: Sleeve(capital) for symbol in self.symbols}

    @property
    def friction_rate(self) -> float:
        return self.friction_bps_per_side / 10_000.0

    def buy(self, symbol: str, open_price: float, fraction: float,
            signal_timestamp: datetime, execution_timestamp: datetime) -> PaperFill:
        sleeve = self._sleeve(symbol)
        if sleeve.shares != 0:
            raise ValueError("cannot buy an occupied sleeve")
        if not 0 < fraction <= 1:
            raise ValueError("position fraction must satisfy 0 < fraction <= 1")
        self._price(open_price)
        execution = open_price * (1.0 + self.friction_rate)
        allocation = sleeve.cash * fraction
        shares = allocation / execution
        debit = shares * execution
        sleeve.cash = 0.0 if fraction == 1.0 else sleeve.cash - debit
        if sleeve.cash < -1e-12:
            raise ValueError("paper purchase would create negative cash")
        sleeve.cash = max(0.0, sleeve.cash)
        sleeve.shares = shares
        sleeve.entry_cash = allocation
        sleeve.entry_price = execution
        cost = shares * (execution - open_price)
        fill = PaperFill(symbol, "BUY", signal_timestamp, execution_timestamp,
                         open_price, execution, shares, cost, None)
        self.fills.append(fill)
        self.cumulative_transaction_costs += cost
        self._assert_safe()
        return fill

    def sell(self, symbol: str, open_price: float, signal_timestamp: datetime,
             execution_timestamp: datetime) -> PaperFill:
        sleeve = self._sleeve(symbol)
        if sleeve.shares <= 0:
            raise ValueError("cannot sell an empty sleeve")
        self._price(open_price)
        execution = open_price * (1.0 - self.friction_rate)
        shares = sleeve.shares
        proceeds = shares * execution
        cost = shares * (open_price - execution)
        realized = proceeds - float(sleeve.entry_cash)
        sleeve.cash += proceeds
        sleeve.shares = 0.0
        sleeve.entry_cash = None
        sleeve.entry_price = None
        fill = PaperFill(symbol, "SELL", signal_timestamp, execution_timestamp,
                         open_price, execution, shares, cost, realized)
        self.fills.append(fill)
        self.cumulative_transaction_costs += cost
        self._assert_safe()
        return fill

    def mark(self, closes: dict[str, float]) -> tuple[float, float, float]:
        if set(closes) != set(self.symbols):
            raise ValueError("marks must contain the exact configured universe")
        for value in closes.values():
            self._price(value)
        cash = sum(s.cash for s in self.sleeves.values())
        market_value = sum(self.sleeves[s].shares * closes[s] for s in self.symbols)
        equity = cash + market_value
        if equity > 0 and market_value / equity > 1.0 + 1e-12:
            raise ValueError("portfolio exposure exceeds 100%")
        return equity, cash, market_value

    def _sleeve(self, symbol: str) -> Sleeve:
        if symbol not in self.sleeves:
            raise ValueError(f"unknown symbol: {symbol}")
        return self.sleeves[symbol]

    @staticmethod
    def _price(value: float) -> None:
        if not isfinite(value) or value <= 0:
            raise ValueError("price must be positive and finite")

    def _assert_safe(self) -> None:
        if any(s.cash < 0 or s.shares < 0 for s in self.sleeves.values()):
            raise ValueError("paper broker safety invariant failed")
