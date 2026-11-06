"""Causal inverse-volatility portfolio risk budgeting for EXP-009."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime

from trading_engine.backtest.engine import BacktestConfig, EquityPoint, PreparedBacktest, TradeSide
from trading_engine.backtest.metrics import cagr, daily_returns, maximum_drawdown, sharpe_ratio, sortino_ratio
from trading_engine.data.alignment import HOLDOUT_START, REQUIRED_SYMBOLS
from trading_engine.risk.volatility_sizing import MARKET_TIMEZONE, position_fraction
from trading_engine.strategies.ema_baseline import SignalState


@dataclass(frozen=True, slots=True)
class Allocation:
    signal_bar_index: int
    signal_timestamp: datetime
    active_symbols: tuple[str, ...]
    annualized_volatility: dict[str, float | None]
    target_weights: dict[str, float]
    aggregate_exposure_budget: float


@dataclass(frozen=True, slots=True)
class RiskBudgetPlan:
    allocations: tuple[Allocation, ...]
    allocations_by_bar: dict[int, Allocation]
    active_symbol_count_by_bar: tuple[int, ...]
    completed_ema_regimes: int


@dataclass(frozen=True, slots=True)
class RebalanceTrade:
    symbol: str
    side: TradeSide
    signal_timestamp: datetime
    execution_timestamp: datetime
    open_price: float
    execution_price: float
    shares: float
    gross_notional: float
    transaction_cost: float


@dataclass(frozen=True, slots=True)
class RiskBudgetResult:
    config: BacktestConfig
    equity_curve: tuple[EquityPoint, ...]
    trades: tuple[RebalanceTrade, ...]
    portfolio_statistics: dict[str, float | int | None]
    buy_and_hold_spy: tuple[tuple[datetime, float], ...]
    exposure_matched_spy: tuple[tuple[datetime, float], ...]
    allocation_history: tuple[Allocation, ...]
    rebalance_turnover: float


def _annualized_volatility(returns: list[float]) -> float | None:
    # position_fraction owns the locked EXP-008 estimator; its second result is vol.
    return position_fraction(returns)[1]


def _weights(active: set[str], volatilities: dict[str, float | None]) -> dict[str, float]:
    output = {symbol: 0.0 for symbol in REQUIRED_SYMBOLS}
    if not active:
        return output
    budget = len(active) / len(REQUIRED_SYMBOLS)
    values = [volatilities[symbol] for symbol in active]
    if any(value is None or value <= 0.0 for value in values):
        for symbol in active:
            output[symbol] = budget / len(active)
        return output
    inverse = {symbol: 1.0 / float(volatilities[symbol]) for symbol in active}
    denominator = sum(inverse.values())
    for symbol in active:
        output[symbol] = budget * inverse[symbol] / denominator
    return output


def build_risk_budget_plan(
    prepared: PreparedBacktest, *, additional_signal_bar_delay: bool = False,
) -> RiskBudgetPlan:
    """Create causal targets only when the EMA active-symbol set changes."""

    closes = {symbol: [] for symbol in REQUIRED_SYMBOLS}
    returns = {symbol: [] for symbol in REQUIRED_SYMBOLS}
    last_close: dict[str, float] = {}
    current_session: date | None = None
    active: set[str] = set()
    allocations: list[Allocation] = []
    by_bar: dict[int, Allocation] = {}
    counts: list[int] = []
    completed = 0
    pending: Allocation | None = None

    for index, (timestamp, current) in enumerate(prepared.grouped):
        if timestamp >= HOLDOUT_START:
            raise ValueError("EXP-009 refuses to access observations from 2025 or later")
        session = timestamp.astimezone(MARKET_TIMEZONE).date()
        if current_session is not None and session != current_session:
            for symbol, close in last_close.items():
                if closes[symbol]:
                    returns[symbol].append(close / closes[symbol][-1] - 1.0)
                closes[symbol].append(close)
        current_session = session

        if pending is not None:
            delayed = Allocation(index, timestamp, pending.active_symbols,
                                 pending.annualized_volatility, pending.target_weights,
                                 pending.aggregate_exposure_budget)
            allocations.append(delayed); by_bar[index] = delayed; pending = None

        new_active = set(active)
        for symbol in REQUIRED_SYMBOLS:
            signal = current[symbol].signal
            if signal is SignalState.LONG:
                new_active.add(symbol)
            elif signal is SignalState.CASH:
                if symbol in new_active:
                    completed += 1
                new_active.discard(symbol)
        if new_active != active:
            active = new_active
            volatilities = {symbol: _annualized_volatility(returns[symbol])
                            for symbol in REQUIRED_SYMBOLS}
            target = _weights(active, volatilities)
            allocation = Allocation(
                index, timestamp, tuple(sorted(active)), volatilities, target,
                len(active) / len(REQUIRED_SYMBOLS),
            )
            if additional_signal_bar_delay:
                pending = allocation
            else:
                allocations.append(allocation); by_bar[index] = allocation
        counts.append(len(active))
        for symbol in REQUIRED_SYMBOLS:
            last_close[symbol] = float(current[symbol].feature.bar.close)
    return RiskBudgetPlan(tuple(allocations), by_bar, tuple(counts), completed)


def run_risk_budget_backtest(
    prepared: PreparedBacktest, plan: RiskBudgetPlan,
    config: BacktestConfig = BacktestConfig(),
) -> RiskBudgetResult:
    """Execute queued portfolio targets at the next aligned open."""

    cash = config.initial_capital
    shares = {symbol: 0.0 for symbol in REQUIRED_SYMBOLS}
    trades: list[RebalanceTrade] = []
    points: list[EquityPoint] = []
    pending: Allocation | None = None
    rebalance_notional = 0.0

    for index, (timestamp, current) in enumerate(prepared.grouped):
        if timestamp >= HOLDOUT_START:
            raise ValueError("EXP-009 refuses to access observations from 2025 or later")
        if pending is not None:
            opens = {s: float(current[s].feature.bar.open) for s in REQUIRED_SYMBOLS}
            equity_at_open = cash + sum(shares[s] * opens[s] for s in REQUIRED_SYMBOLS)
            desired = {s: pending.target_weights[s] * equity_at_open / opens[s]
                       for s in REQUIRED_SYMBOLS}
            # Reductions execute first so their proceeds fund simultaneous increases.
            for symbol in REQUIRED_SYMBOLS:
                quantity = max(0.0, shares[symbol] - desired[symbol])
                if quantity == 0.0:
                    continue
                price = opens[symbol] * (1.0 - config.friction_rate)
                proceeds = quantity * price - config.commission_per_order
                if proceeds < 0.0:
                    raise ValueError("commission would create negative portfolio cash")
                cash += proceeds; shares[symbol] -= quantity
                cost = quantity * (opens[symbol] - price) + config.commission_per_order
                notional = quantity * opens[symbol]; rebalance_notional += notional
                trades.append(RebalanceTrade(symbol, TradeSide.SELL,
                    pending.signal_timestamp, timestamp, opens[symbol], price,
                    quantity, notional, cost))
            purchases = {s: max(0.0, desired[s] - shares[s]) for s in REQUIRED_SYMBOLS}
            required = sum(q * opens[s] * (1.0 + config.friction_rate)
                           + (config.commission_per_order if q > 0 else 0.0)
                           for s, q in purchases.items())
            scale = 1.0 if required <= cash or required == 0.0 else cash / required
            for symbol in REQUIRED_SYMBOLS:
                quantity = purchases[symbol] * scale
                if quantity == 0.0:
                    continue
                price = opens[symbol] * (1.0 + config.friction_rate)
                spend = quantity * price + config.commission_per_order
                cash -= spend; shares[symbol] += quantity
                cost = quantity * (price - opens[symbol]) + config.commission_per_order
                notional = quantity * opens[symbol]; rebalance_notional += notional
                trades.append(RebalanceTrade(symbol, TradeSide.BUY,
                    pending.signal_timestamp, timestamp, opens[symbol], price,
                    quantity, notional, cost))
            if cash < -1e-9:
                raise RuntimeError("portfolio cash became negative")
            cash = max(0.0, cash)
            pending = None

        sleeve_equity = {s: shares[s] * float(current[s].feature.bar.close)
                         for s in REQUIRED_SYMBOLS}
        market_value = sum(sleeve_equity.values())
        equity = cash + market_value
        points.append(EquityPoint(timestamp, equity, cash, market_value,
                                  0.0 if equity == 0 else market_value / equity,
                                  sleeve_equity))
        if index in plan.allocations_by_bar:
            pending = plan.allocations_by_bar[index]

    stats = _portfolio_statistics(points, trades, config.initial_capital,
                                  plan.completed_ema_regimes)
    buy_hold, matched = _benchmarks(prepared, points, config.initial_capital)
    return RiskBudgetResult(config, tuple(points), tuple(trades), stats,
                            buy_hold, matched, plan.allocations,
                            rebalance_notional / config.initial_capital)


def _portfolio_statistics(points, trades, initial, completed):
    returns = daily_returns((point.timestamp, point.equity) for point in points)
    final = points[-1].equity
    return {
        "total_after_cost_return": final / initial - 1.0,
        "cagr": cagr(initial, final, points[0].timestamp, points[-1].timestamp),
        "maximum_drawdown": maximum_drawdown(point.equity for point in points),
        "sharpe_ratio": sharpe_ratio(returns), "sortino_ratio": sortino_ratio(returns),
        "completed_trades": completed,
        "turnover": sum(trade.gross_notional for trade in trades) / initial,
        "time_in_market": sum(point.aggregate_exposure for point in points) / len(points),
        "total_transaction_costs": sum(trade.transaction_cost for trade in trades),
    }


def _benchmarks(prepared, points, initial):
    spy = [(ts, float(rows["SPY"].feature.bar.close)) for ts, rows in prepared.grouped]
    shares = initial / float(prepared.grouped[0][1]["SPY"].feature.bar.open)
    buy_hold = tuple((ts, shares * close) for ts, close in spy)
    value = initial; matched = [(spy[0][0], value)]
    for index in range(1, len(spy)):
        value *= 1.0 + points[index - 1].aggregate_exposure * (
            spy[index][1] / spy[index - 1][1] - 1.0)
        matched.append((spy[index][0], value))
    return buy_hold, tuple(matched)
