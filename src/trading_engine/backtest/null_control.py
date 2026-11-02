"""Deterministic randomized market-timing controls for a baseline backtest."""

from __future__ import annotations

import random
from dataclasses import replace

from trading_engine.backtest.engine import BacktestResult, TradeSide
from trading_engine.data.alignment import REQUIRED_SYMBOLS
from trading_engine.strategies.ema_baseline import EMABaselineSignalRow, SignalState


def _random_composition(total: int, parts: int, rng: random.Random) -> list[int]:
    """Allocate indistinguishable bars among gaps using seeded random draws."""

    output = [0] * parts
    for _ in range(total):
        output[rng.randrange(parts)] += 1
    return output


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
    timestamps = sorted({row.feature.bar.timestamp for row in source})
    if not timestamps:
        return source
    if len(source) != len(timestamps) * len(REQUIRED_SYMBOLS):
        raise ValueError("null control requires a complete aligned four-symbol panel")
    index = {timestamp: offset for offset, timestamp in enumerate(timestamps)}
    by_key = {(row.feature.bar.symbol, row.feature.bar.timestamp): row for row in source}
    rng = random.Random(seed)
    signals: dict[tuple[str, int], SignalState] = {}

    for symbol in REQUIRED_SYMBOLS:
        symbol_trades = [trade for trade in baseline.trades if trade.symbol == symbol]
        completed: list[int] = []
        entry: int | None = None
        for trade in symbol_trades:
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
        terminal = None if entry is None else len(timestamps) - entry
        rng.shuffle(completed)
        durations = completed + ([] if terminal is None else [terminal])
        if not durations:
            continue

        # One pre-entry bar is required to submit the first next-open order;
        # one cash bar separates sell and subsequent buy executions.
        minimum_cash = 1 + max(0, len(durations) - 1)
        invested = sum(durations)
        cash = len(timestamps) - invested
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

    output = []
    for offset, timestamp in enumerate(timestamps):
        for symbol in sorted(REQUIRED_SYMBOLS):
            row = by_key[(symbol, timestamp)]
            output.append(replace(row, signal=signals.get((symbol, offset))))
    return tuple(output)
