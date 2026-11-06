"""Causal, entry-time volatility sizing for EXP-008."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
from math import sqrt
from statistics import stdev
from zoneinfo import ZoneInfo

from trading_engine.backtest.engine import PreparedBacktest
from trading_engine.data.alignment import HOLDOUT_START, REQUIRED_SYMBOLS
from trading_engine.strategies.ema_baseline import SignalState

LOOKBACK_DAILY_RETURNS = 20
TARGET_ANNUALIZED_VOLATILITY = 0.15
ANNUALIZATION_FACTOR = sqrt(252.0)
MARKET_TIMEZONE = ZoneInfo("America/New_York")


@dataclass(frozen=True, slots=True)
class PositionSize:
    symbol: str
    signal_bar_index: int
    signal_timestamp: datetime
    annualized_volatility: float | None
    position_fraction: float
    warmup: bool


@dataclass(frozen=True, slots=True)
class VolatilitySizingPlan:
    entry_fractions: dict[tuple[str, int], float]
    positions: tuple[PositionSize, ...]
    signal_overrides: dict[tuple[str, int], SignalState] | None = None


def position_fraction(daily_returns: list[float] | tuple[float, ...]) -> tuple[float, float | None]:
    """Return the fixed 15%-target fraction from 20 historical daily returns."""

    if len(daily_returns) < LOOKBACK_DAILY_RETURNS:
        return 1.0, None
    trailing = daily_returns[-LOOKBACK_DAILY_RETURNS:]
    annualized = stdev(trailing) * ANNUALIZATION_FACTOR
    if annualized <= 0.0:
        return 1.0, annualized
    return min(1.0, TARGET_ANNUALIZED_VOLATILITY / annualized), annualized


def build_volatility_sizing_plan(
    prepared: PreparedBacktest, *, additional_signal_bar_delay: bool = False,
    observation_end: datetime = HOLDOUT_START,
    warmup: PreparedBacktest | None = None,
) -> VolatilitySizingPlan:
    """Build entry fractions from completed sessions, optionally seeded by context."""

    completed_closes = {symbol: [] for symbol in REQUIRED_SYMBOLS}
    daily_return_history = {symbol: [] for symbol in REQUIRED_SYMBOLS}
    last_session_close: dict[str, float] = {}
    current_session: date | None = None
    previous_signal = {symbol: SignalState.CASH for symbol in REQUIRED_SYMBOLS}
    fractions: dict[tuple[str, int], float] = {}
    positions: list[PositionSize] = []
    delayed: dict[str, tuple[SignalState, float | None]] = {}
    overrides: dict[tuple[str, int], SignalState] = {}

    if (warmup is not None and warmup.grouped and prepared.grouped
            and warmup.grouped[-1][0] >= prepared.grouped[0][0]):
        raise ValueError("volatility warm-up must end before the evaluation panel")

    panels = ((True, warmup.grouped),) if warmup is not None else ()
    panels += ((False, prepared.grouped),)
    for is_warmup, grouped in panels:
        for index, (timestamp, current) in enumerate(grouped):
            if timestamp >= observation_end:
                raise ValueError(
                    f"volatility sizing refuses observations at or after "
                    f"{observation_end.date().isoformat()}"
                )
            session = timestamp.astimezone(MARKET_TIMEZONE).date()
            if current_session is not None and session != current_session:
                for symbol, close in last_session_close.items():
                    history = completed_closes[symbol]
                    if history:
                        daily_return_history[symbol].append(close / history[-1] - 1.0)
                    history.append(close)
            current_session = session

            for symbol in REQUIRED_SYMBOLS:
                if not is_warmup:
                    raw = current[symbol].signal
                    if additional_signal_bar_delay and symbol in delayed:
                        due, fraction = delayed.pop(symbol)
                        if due is SignalState.CASH or raw is SignalState.LONG:
                            overrides[(symbol, index)] = due
                            if due is SignalState.LONG:
                                fractions[(symbol, index)] = float(fraction)

                    if raw is not None and raw is not previous_signal[symbol]:
                        previous_signal[symbol] = raw
                        if raw is SignalState.LONG:
                            fraction, annualized = position_fraction(
                                daily_return_history[symbol])
                            positions.append(PositionSize(
                                symbol, index, timestamp, annualized, fraction,
                                annualized is None,
                            ))
                            if additional_signal_bar_delay:
                                delayed[symbol] = (SignalState.LONG, fraction)
                            else:
                                fractions[(symbol, index)] = fraction
                        elif additional_signal_bar_delay:
                            delayed[symbol] = (SignalState.CASH, None)

                last_session_close[symbol] = float(current[symbol].feature.bar.close)

    return VolatilitySizingPlan(
        fractions, tuple(positions), overrides if additional_signal_bar_delay else None,
    )
