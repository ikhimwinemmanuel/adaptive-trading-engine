"""Event-driven long-or-cash backtester for aligned target-state rows."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum
from math import isfinite

from trading_engine.backtest.metrics import (
    cagr,
    daily_returns,
    maximum_drawdown,
    sharpe_ratio,
    sortino_ratio,
)
from trading_engine.data.alignment import REQUIRED_SYMBOLS, validate_aligned_bars
from trading_engine.strategies.ema_baseline import EMABaselineSignalRow, SignalState


class TradeSide(str, Enum):
    BUY = "BUY"
    SELL = "SELL"


@dataclass(frozen=True, slots=True)
class BacktestConfig:
    initial_capital: float = 10_000.0
    spread_bps_per_side: float = 1.0
    slippage_bps_per_side: float = 1.0
    commission_per_order: float = 0.0

    def __post_init__(self) -> None:
        values = (
            self.initial_capital,
            self.spread_bps_per_side,
            self.slippage_bps_per_side,
            self.commission_per_order,
        )
        if any(not isfinite(value) or value < 0 for value in values):
            raise ValueError("backtest configuration values must be finite and non-negative")
        if self.initial_capital <= 0:
            raise ValueError("initial_capital must be positive")

    @property
    def friction_rate(self) -> float:
        return (self.spread_bps_per_side + self.slippage_bps_per_side) / 10_000.0


@dataclass(frozen=True, slots=True)
class Trade:
    symbol: str
    side: TradeSide
    signal_timestamp: datetime
    execution_timestamp: datetime
    open_price: float
    execution_price: float
    shares: float
    gross_notional: float
    transaction_cost: float
    realized_pnl: float | None


@dataclass(frozen=True, slots=True)
class EquityPoint:
    timestamp: datetime
    equity: float
    cash: float
    market_value: float
    aggregate_exposure: float
    sleeve_equity: dict[str, float]


@dataclass(frozen=True, slots=True)
class BacktestResult:
    config: BacktestConfig
    equity_curve: tuple[EquityPoint, ...]
    trades: tuple[Trade, ...]
    per_symbol_statistics: dict[str, dict[str, float | int | None]]
    portfolio_statistics: dict[str, float | int | None]
    buy_and_hold_spy: tuple[tuple[datetime, float], ...]
    exposure_matched_spy: tuple[tuple[datetime, float], ...]


@dataclass(frozen=True, slots=True)
class PreparedBacktest:
    """Validated, grouped immutable market data reusable across simulations."""

    grouped: tuple[tuple[datetime, dict[str, EMABaselineSignalRow]], ...]


@dataclass(slots=True)
class _Sleeve:
    cash: float
    shares: float = 0.0
    entry_cash: float | None = None


def _group_rows(
    rows: tuple[EMABaselineSignalRow, ...],
) -> list[tuple[datetime, dict[str, EMABaselineSignalRow]]]:
    validate_aligned_bars(row.feature.bar for row in rows)
    grouped: dict[datetime, dict[str, EMABaselineSignalRow]] = defaultdict(dict)
    for row in rows:
        timestamp = row.feature.bar.timestamp.astimezone(timezone.utc)
        grouped[timestamp][row.feature.bar.symbol] = row
    return [(timestamp, grouped[timestamp]) for timestamp in sorted(grouped)]


def prepare_backtest(
    rows: list[EMABaselineSignalRow] | tuple[EMABaselineSignalRow, ...],
) -> PreparedBacktest:
    """Validate and group a market panel once for repeated backtests."""

    return PreparedBacktest(tuple(_group_rows(tuple(rows))))


def run_backtest(
    rows: list[EMABaselineSignalRow] | tuple[EMABaselineSignalRow, ...],
    config: BacktestConfig = BacktestConfig(),
) -> BacktestResult:
    """Run the four-sleeve baseline without reading files or executing orders."""

    return run_prepared_backtest(prepare_backtest(rows), config)


def run_prepared_backtest(
    prepared: PreparedBacktest,
    config: BacktestConfig = BacktestConfig(),
    *,
    signal_overrides: dict[tuple[str, int], SignalState] | None = None,
    entry_fractions: dict[tuple[str, int], float] | None = None,
) -> BacktestResult:
    """Run a prepared panel, optionally replacing all signals by sparse controls."""

    grouped = prepared.grouped
    sleeve_capital = config.initial_capital / len(REQUIRED_SYMBOLS)
    sleeves = {symbol: _Sleeve(sleeve_capital) for symbol in REQUIRED_SYMBOLS}
    pending: dict[str, tuple[SignalState, datetime, float]] = {}
    observed_state = {symbol: SignalState.CASH for symbol in REQUIRED_SYMBOLS}
    trades: list[Trade] = []
    points: list[EquityPoint] = []
    invested_observations = CounterLike(REQUIRED_SYMBOLS)

    for bar_index, (timestamp, current) in enumerate(grouped):
        for symbol in REQUIRED_SYMBOLS:
            if symbol not in pending:
                continue
            target, signal_timestamp, entry_fraction = pending.pop(symbol)
            sleeve = sleeves[symbol]
            open_price = float(current[symbol].feature.bar.open)
            if target is SignalState.LONG and sleeve.shares == 0:
                execution_price = open_price * (1.0 + config.friction_rate)
                allocation = sleeve.cash * entry_fraction
                available = allocation - config.commission_per_order
                if available <= 0:
                    raise ValueError("commission leaves no cash available for a purchase")
                shares = available / execution_price
                cost = shares * (execution_price - open_price) + config.commission_per_order
                entry_cash = allocation
                if entry_fraction == 1.0:
                    # Preserve the original engine's exact full-sleeve arithmetic.
                    sleeve.cash = 0.0
                else:
                    sleeve.cash -= shares * execution_price + config.commission_per_order
                sleeve.shares = shares
                sleeve.entry_cash = entry_cash
                trades.append(Trade(symbol, TradeSide.BUY, signal_timestamp, timestamp,
                                    open_price, execution_price, shares,
                                    shares * open_price, cost, None))
            elif target is SignalState.CASH and sleeve.shares > 0:
                execution_price = open_price * (1.0 - config.friction_rate)
                shares = sleeve.shares
                proceeds = shares * execution_price - config.commission_per_order
                if proceeds < 0:
                    raise ValueError("commission would create negative sleeve cash")
                cost = shares * (open_price - execution_price) + config.commission_per_order
                realized = proceeds - float(sleeve.entry_cash)
                sleeve.cash += proceeds
                sleeve.shares = 0.0
                sleeve.entry_cash = None
                trades.append(Trade(symbol, TradeSide.SELL, signal_timestamp, timestamp,
                                    open_price, execution_price, shares,
                                    shares * open_price, cost, realized))

        sleeve_equity = {}
        total_cash = 0.0
        total_market_value = 0.0
        for symbol in REQUIRED_SYMBOLS:
            sleeve = sleeves[symbol]
            market_value = sleeve.shares * float(current[symbol].feature.bar.close)
            sleeve_equity[symbol] = sleeve.cash + market_value
            total_cash += sleeve.cash
            total_market_value += market_value
            if sleeve.shares > 0:
                invested_observations[symbol] += 1
        equity = total_cash + total_market_value
        points.append(EquityPoint(
            timestamp, equity, total_cash, total_market_value,
            0.0 if equity == 0 else total_market_value / equity,
            sleeve_equity,
        ))

        for symbol in REQUIRED_SYMBOLS:
            signal = (current[symbol].signal if signal_overrides is None
                      else signal_overrides.get((symbol, bar_index)))
            if signal is not None and signal is not observed_state[symbol]:
                observed_state[symbol] = signal
                fraction = (1.0 if signal is SignalState.CASH or entry_fractions is None
                            else float(entry_fractions.get((symbol, bar_index), 1.0)))
                if not 0.0 < fraction <= 1.0:
                    raise ValueError("entry fraction must be greater than zero and no more than one")
                pending[symbol] = (signal, timestamp, fraction)

    buy_hold, exposure_matched = _benchmarks(grouped, points, config.initial_capital)
    per_symbol = _per_symbol_statistics(
        points, trades, invested_observations, sleeve_capital
    )
    portfolio = _portfolio_statistics(points, trades, config.initial_capital)
    return BacktestResult(
        config, tuple(points), tuple(trades), per_symbol, portfolio,
        buy_hold, exposure_matched,
    )


class CounterLike(dict[str, int]):
    def __init__(self, symbols: tuple[str, ...]) -> None:
        super().__init__((symbol, 0) for symbol in symbols)

    def __missing__(self, key: str) -> int:
        return 0


def _benchmarks(grouped, points, initial_capital):
    if not grouped:
        return (), ()
    spy = [(timestamp, float(rows["SPY"].feature.bar.close)) for timestamp, rows in grouped]
    first_open = float(grouped[0][1]["SPY"].feature.bar.open)
    shares = initial_capital / first_open
    buy_hold = tuple((timestamp, shares * close) for timestamp, close in spy)
    matched = [(spy[0][0], initial_capital)]
    value = initial_capital
    for index in range(1, len(spy)):
        previous_close = spy[index - 1][1]
        current_close = spy[index][1]
        exposure = points[index - 1].aggregate_exposure
        value *= 1.0 + exposure * (current_close / previous_close - 1.0)
        matched.append((spy[index][0], value))
    return buy_hold, tuple(matched)


def _per_symbol_statistics(points, trades, invested, initial):
    output = {}
    for symbol in REQUIRED_SYMBOLS:
        symbol_trades = [trade for trade in trades if trade.symbol == symbol]
        completed = [trade for trade in symbol_trades if trade.side is TradeSide.SELL]
        final = points[-1].sleeve_equity[symbol] if points else initial
        output[symbol] = {
            "total_after_cost_return": final / initial - 1.0,
            "completed_trades": len(completed),
            "win_rate": (
                None if not completed
                else sum(float(trade.realized_pnl) > 0 for trade in completed) / len(completed)
            ),
            "turnover": sum(trade.gross_notional for trade in symbol_trades) / initial,
            "time_in_market": 0.0 if not points else invested[symbol] / len(points),
            "total_transaction_costs": sum(trade.transaction_cost for trade in symbol_trades),
        }
    return output


def _portfolio_statistics(points, trades, initial):
    if not points:
        return {
            "total_after_cost_return": 0.0, "cagr": None,
            "maximum_drawdown": 0.0, "sharpe_ratio": None,
            "sortino_ratio": None, "completed_trades": 0, "win_rate": None,
            "turnover": 0.0, "time_in_market": 0.0,
            "total_transaction_costs": 0.0,
        }
    returns = daily_returns((point.timestamp, point.equity) for point in points)
    completed = [trade for trade in trades if trade.side is TradeSide.SELL]
    return {
        "total_after_cost_return": points[-1].equity / initial - 1.0,
        "cagr": cagr(initial, points[-1].equity, points[0].timestamp, points[-1].timestamp),
        "maximum_drawdown": maximum_drawdown(point.equity for point in points),
        "sharpe_ratio": sharpe_ratio(returns),
        "sortino_ratio": sortino_ratio(returns),
        "completed_trades": len(completed),
        "win_rate": (
            None if not completed
            else sum(float(trade.realized_pnl) > 0 for trade in completed) / len(completed)
        ),
        "turnover": sum(trade.gross_notional for trade in trades) / initial,
        "time_in_market": sum(point.aggregate_exposure for point in points) / len(points),
        "total_transaction_costs": sum(trade.transaction_cost for trade in trades),
    }
