"""Deterministic randomized market-timing controls for a baseline backtest."""

from __future__ import annotations

import random
from dataclasses import dataclass, replace

from trading_engine.backtest.engine import (
    BacktestResult,
    PreparedBacktest,
    TradeSide,
    prepare_backtest,
)
from trading_engine.data.alignment import REQUIRED_SYMBOLS
from trading_engine.strategies.ema_baseline import EMABaselineSignalRow, SignalState


def _random_composition(total: int, parts: int, rng: random.Random) -> list[int]:
    """Allocate indistinguishable bars among gaps using seeded random draws."""

    output = [0] * parts
    for _ in range(total):
        output[rng.randrange(parts)] += 1
    return output


@dataclass(frozen=True, slots=True)
class PreparedNullControl:
    """Baseline holding structure precomputed once for repeated null draws."""

    timestamps: tuple[object, ...]
    completed_durations: dict[str, tuple[int, ...]]
    terminal_durations: dict[str, int | None]


def prepare_null_control(
    prepared: PreparedBacktest, baseline: BacktestResult,
) -> PreparedNullControl:
    timestamps = tuple(timestamp for timestamp, _ in prepared.grouped)
    index = {timestamp: offset for offset, timestamp in enumerate(timestamps)}
    completed_by_symbol = {}
    terminal_by_symbol = {}
    for symbol in REQUIRED_SYMBOLS:
        completed: list[int] = []
        entry: int | None = None
        for trade in baseline.trades:
            if trade.symbol != symbol:
                continue
            execution = index[trade.execution_timestamp]
            if trade.side is TradeSide.BUY:
                if entry is not None:
                    raise ValueError(f"overlapping baseline entries for {symbol}")
                entry = execution
            else:
                if entry is None or execution <= entry:
                    raise ValueError(f"invalid baseline holding spell for {symbol}")
                completed.append(execution - entry)
                entry = None
        completed_by_symbol[symbol] = tuple(completed)
        terminal_by_symbol[symbol] = None if entry is None else len(timestamps) - entry
    return PreparedNullControl(timestamps, completed_by_symbol, terminal_by_symbol)


def randomized_control_signals(
    prepared: PreparedNullControl, *, seed: int,
) -> dict[tuple[str, int], SignalState]:
    """Generate the same sparse randomized transitions without rebuilding rows."""

    rng = random.Random(seed)
    signals: dict[tuple[str, int], SignalState] = {}
    bar_count = len(prepared.timestamps)
    for symbol in REQUIRED_SYMBOLS:
        completed = list(prepared.completed_durations[symbol])
        terminal = prepared.terminal_durations[symbol]
        rng.shuffle(completed)
        durations = completed + ([] if terminal is None else [terminal])
        if not durations:
            continue
        minimum_cash = 1 + max(0, len(durations) - 1)
        cash = bar_count - sum(durations)
        if cash < minimum_cash:
            raise ValueError(f"insufficient cash bars to randomize {symbol}")
        gap_count = len(durations) if terminal is not None else len(durations) + 1
        extras = _random_composition(cash - minimum_cash, gap_count, rng)
        gaps = [1 + extras[0]]
        gaps.extend(1 + value for value in extras[1:len(durations)])
        if terminal is None:
            gaps.append(extras[-1])
        cursor = gaps[0]
        for spell, duration in enumerate(durations):
            start = cursor
            signals[(symbol, start - 1)] = SignalState.LONG
            end = start + duration
            is_terminal = terminal is not None and spell == len(durations) - 1
            if not is_terminal:
                signals[(symbol, end - 1)] = SignalState.CASH
                cursor = end + gaps[spell + 1]
    return signals


def randomized_control_rows(
    rows: list[EMABaselineSignalRow] | tuple[EMABaselineSignalRow, ...],
    baseline: BacktestResult,
    *,
    seed: int,
) -> tuple[EMABaselineSignalRow, ...]:
    """Randomize holding-spell locations while preserving their bar durations.

    Each symbol's completed holding durations are permuted and its original cash
    bars are randomly allocated before, between, and after the spells.  A
    terminal open spell, when present, remains terminal because it is censored.
    Thus entry count and invested-bar exposure are exact, while completed-trade
    count is also unchanged.
    """

    source = tuple(rows)
    prepared_market = prepare_backtest(source)
    if not prepared_market.grouped:
        return source
    prepared_null = prepare_null_control(prepared_market, baseline)
    signals = randomized_control_signals(prepared_null, seed=seed)
    return tuple(
        replace(current[symbol], signal=signals.get((symbol, offset)))
        for offset, (_, current) in enumerate(prepared_market.grouped)
        for symbol in sorted(REQUIRED_SYMBOLS)
    )
