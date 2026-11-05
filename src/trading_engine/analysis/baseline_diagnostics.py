"""Diagnostics derived exclusively from published EXP-001 artifacts."""

from __future__ import annotations

import csv
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from statistics import mean, median

from trading_engine.backtest.engine import BacktestConfig, prepare_backtest, run_prepared_backtest
from trading_engine.backtest.metrics import daily_returns, maximum_drawdown, sharpe_ratio
from trading_engine.data.alignment import REQUIRED_SYMBOLS
from trading_engine.strategies.ema_baseline import EMABaselineSignalRow

HOLDOUT_START = datetime(2025, 1, 1, tzinfo=timezone.utc)
MIN_SHARPE_DAILY_RETURNS = 20
DURATION_BUCKETS = (
    ("under_1_day", timedelta(0), timedelta(days=1)),
    ("1_to_5_days", timedelta(days=1), timedelta(days=5)),
    ("5_to_20_days", timedelta(days=5), timedelta(days=20)),
    ("20_to_60_days", timedelta(days=20), timedelta(days=60)),
    ("60_days_or_more", timedelta(days=60), None),
)


@dataclass(frozen=True, slots=True)
class Order:
    symbol: str
    side: str
    execution_timestamp: datetime
    open_price: float
    execution_price: float
    shares: float
    transaction_cost: float
    realized_pnl: float | None


@dataclass(frozen=True, slots=True)
class RoundTrip:
    symbol: str
    entry_timestamp: datetime
    exit_timestamp: datetime
    entry_open: float
    exit_open: float
    entry_capital: float
    net_pnl: float
    transaction_costs: float

    @property
    def duration(self) -> timedelta:
        return self.exit_timestamp - self.entry_timestamp

    @property
    def net_return(self) -> float:
        return self.net_pnl / self.entry_capital


@dataclass(frozen=True, slots=True)
class EquityObservation:
    timestamp: datetime
    equity: float
    exposure: float


def _timestamp(value: str) -> datetime:
    result = datetime.fromisoformat(value)
    if result.tzinfo is None:
        raise ValueError("EXP-001 timestamps must be timezone-aware")
    result = result.astimezone(timezone.utc)
    if result >= HOLDOUT_START:
        raise ValueError("EXP-003 refuses to access observations from 2025 or later")
    return result


def read_orders(path: Path) -> list[Order]:
    with path.open("r", encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source)
        expected = {"symbol", "side", "execution_timestamp", "open_price",
                    "execution_price", "shares", "transaction_cost", "realized_pnl"}
        if reader.fieldnames is None or not expected.issubset(reader.fieldnames):
            raise ValueError("EXP-001 trades.csv has an incompatible schema")
        orders = []
        for row in reader:
            if row["symbol"] not in REQUIRED_SYMBOLS or row["side"] not in {"BUY", "SELL"}:
                raise ValueError("EXP-001 trade contains an unsupported symbol or side")
            orders.append(Order(
                row["symbol"], row["side"], _timestamp(row["execution_timestamp"]),
                float(row["open_price"]), float(row["execution_price"]),
                float(row["shares"]), float(row["transaction_cost"]),
                None if not row["realized_pnl"].strip() else float(row["realized_pnl"]),
            ))
    return orders


def read_equity(path: Path) -> list[EquityObservation]:
    with path.open("r", encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source)
        if reader.fieldnames is None or not {"timestamp", "equity", "exposure"}.issubset(reader.fieldnames):
            raise ValueError("EXP-001 equity_curve.csv has an incompatible schema")
        return [EquityObservation(_timestamp(row["timestamp"]), float(row["equity"]),
                                  float(row["exposure"])) for row in reader]


def pair_round_trips(orders: list[Order]) -> list[RoundTrip]:
    entries: dict[str, Order] = {}
    completed = []
    for order in orders:
        if order.side == "BUY":
            if order.symbol in entries:
                raise ValueError(f"overlapping BUY orders for {order.symbol}")
            entries[order.symbol] = order
            continue
        entry = entries.pop(order.symbol, None)
        if entry is None or order.realized_pnl is None:
            raise ValueError(f"SELL without a matched BUY for {order.symbol}")
        if order.execution_timestamp <= entry.execution_timestamp:
            raise ValueError("completed trade has non-positive holding duration")
        entry_capital = entry.shares * entry.execution_price
        completed.append(RoundTrip(
            order.symbol, entry.execution_timestamp, order.execution_timestamp,
            entry.open_price, order.open_price, entry_capital, order.realized_pnl,
            entry.transaction_cost + order.transaction_cost,
        ))
    return completed


def _trade_metrics(trades: list[RoundTrip]) -> dict[str, float | int | None]:
    pnls = [trade.net_pnl for trade in trades]
    winners = [pnl for pnl in pnls if pnl > 0]
    losers = [pnl for pnl in pnls if pnl < 0]
    gross_profit = sum(winners)
    gross_loss = -sum(losers)
    return {
        "completed_trades": len(trades),
        "win_rate": None if not trades else len(winners) / len(trades),
        "average_winner": None if not winners else mean(winners),
        "average_loser": None if not losers else mean(losers),
        "expectancy_per_trade": None if not trades else mean(pnls),
        "profit_factor": None if gross_loss == 0 else gross_profit / gross_loss,
    }


def per_symbol_diagnostics(trades: list[RoundTrip]) -> list[dict[str, object]]:
    output = []
    for symbol in REQUIRED_SYMBOLS:
        selected = [trade for trade in trades if trade.symbol == symbol]
        row: dict[str, object] = {"symbol": symbol, **_trade_metrics(selected)}
        durations = [trade.duration.total_seconds() / 3600.0 for trade in selected]
        row.update({
            "total_transaction_costs": sum(trade.transaction_costs for trade in selected),
            "average_holding_hours": None if not durations else mean(durations),
            "median_holding_hours": None if not durations else median(durations),
            "cumulative_net_pnl": sum(trade.net_pnl for trade in selected),
        })
        output.append(row)
    return output


def _longest_streak(pnls: list[float], predicate) -> int:
    longest = current = 0
    for pnl in pnls:
        current = current + 1 if predicate(pnl) else 0
        longest = max(longest, current)
    return longest


def portfolio_trade_diagnostics(trades: list[RoundTrip]) -> dict[str, object]:
    metrics = _trade_metrics(trades)
    pnls = [trade.net_pnl for trade in sorted(trades, key=lambda item: item.exit_timestamp)]
    winner = metrics["average_winner"]
    loser = metrics["average_loser"]
    return {
        "average_winner": winner,
        "average_loser": loser,
        "win_loss_ratio": None if winner is None or loser in (None, 0) else float(winner) / -float(loser),
        "expectancy": metrics["expectancy_per_trade"],
        "profit_factor": metrics["profit_factor"],
        "longest_winning_streak": _longest_streak(pnls, lambda value: value > 0),
        "longest_losing_streak": _longest_streak(pnls, lambda value: value < 0),
    }


def yearly_diagnostics(equity: list[EquityObservation], orders: list[Order],
                       trades: list[RoundTrip], initial_capital: float) -> list[dict[str, object]]:
    grouped: dict[int, list[EquityObservation]] = defaultdict(list)
    for point in equity:
        grouped[point.timestamp.year].append(point)
    output = []
    previous_close = initial_capital
    for year in sorted(grouped):
        points = grouped[year]
        values = [previous_close] + [point.equity for point in points]
        returns = daily_returns([(points[0].timestamp - timedelta(days=1), previous_close)] +
                                [(point.timestamp, point.equity) for point in points])
        output.append({
            "year": year,
            "return": points[-1].equity / previous_close - 1.0,
            "max_drawdown": maximum_drawdown(values),
            "sharpe": (sharpe_ratio(returns)
                       if len(returns) >= MIN_SHARPE_DAILY_RETURNS else None),
            "sharpe_daily_observations": len(returns),
            "trades": sum(trade.exit_timestamp.year == year for trade in trades),
            "exposure": mean(point.exposure for point in points),
            "transaction_costs": sum(order.transaction_cost for order in orders
                                     if order.execution_timestamp.year == year),
        })
        previous_close = points[-1].equity
    return output


def holding_duration_diagnostics(trades: list[RoundTrip], initial_capital: float) -> list[dict[str, object]]:
    output = []
    for name, lower, upper in DURATION_BUCKETS:
        selected = [trade for trade in trades
                    if trade.duration >= lower and (upper is None or trade.duration < upper)]
        winners = sum(trade.net_pnl > 0 for trade in selected)
        contribution = sum(trade.net_pnl for trade in selected)
        output.append({
            "duration_bucket": name,
            "trade_count": len(selected),
            "win_rate": None if not selected else winners / len(selected),
            "average_net_return": None if not selected else mean(trade.net_return for trade in selected),
            "cumulative_contribution": contribution,
            "cumulative_contribution_return": contribution / initial_capital,
        })
    return output


def cost_sensitivity(
    signal_rows: list[EMABaselineSignalRow] | tuple[EMABaselineSignalRow, ...],
    initial_capital: float = 10_000.0,
    bps_levels=(0, 1, 2, 5, 10),
) -> list[dict[str, object]]:
    """Rerun locked signals through the engine at alternate all-in friction."""

    if any(row.feature.bar.timestamp.astimezone(timezone.utc) >= HOLDOUT_START
           for row in signal_rows):
        raise ValueError("EXP-003 refuses to access observations from 2025 or later")
    prepared = prepare_backtest(signal_rows)
    output = []
    for bps in bps_levels:
        result = run_prepared_backtest(prepared, BacktestConfig(
            initial_capital=initial_capital,
            spread_bps_per_side=float(bps),
            slippage_bps_per_side=0.0,
            commission_per_order=0.0,
        ))
        stats = result.portfolio_statistics
        final_equity = (initial_capital if not result.equity_curve
                        else result.equity_curve[-1].equity)
        completed_pnls = [float(trade.realized_pnl) for trade in result.trades
                          if trade.realized_pnl is not None]
        winners = [pnl for pnl in completed_pnls if pnl > 0]
        losers = [pnl for pnl in completed_pnls if pnl < 0]
        output.append({
            "bps_per_side": bps,
            "total_return": stats["total_after_cost_return"],
            "cagr": stats["cagr"],
            "sharpe": stats["sharpe_ratio"],
            "sortino": stats["sortino_ratio"],
            "max_drawdown": stats["maximum_drawdown"],
            "completed_trades": stats["completed_trades"],
            "win_rate": None if not completed_pnls else len(winners) / len(completed_pnls),
            "expectancy_per_trade": (None if not completed_pnls
                                     else mean(completed_pnls)),
            "profit_factor": None if not losers else sum(winners) / -sum(losers),
            "total_transaction_costs": stats["total_transaction_costs"],
            "final_portfolio_equity": final_equity,
        })
    return output
