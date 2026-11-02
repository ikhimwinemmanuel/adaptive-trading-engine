"""Target states for the fixed Phase 1 20/100 EMA baseline."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from enum import Enum

from trading_engine.data.validation import validate_bars
from trading_engine.features.ema import EMAFeatureRow


class SignalState(str, Enum):
    """Actionable portfolio target states."""

    LONG = "LONG"
    CASH = "CASH"


@dataclass(frozen=True, slots=True)
class EMABaselineSignalRow:
    """An immutable feature row and its target state, if available."""

    feature: EMAFeatureRow
    signal: SignalState | None


def generate_ema_baseline_signals(
    rows: Iterable[EMAFeatureRow],
) -> tuple[EMABaselineSignalRow, ...]:
    """Generate row-local target states without execution or future data."""

    source = tuple(rows)
    problems = {
        name: indexes
        for name, indexes in validate_bars(row.bar for row in source).items()
        if indexes
    }
    if problems:
        raise ValueError(f"feature rows failed validation: {problems}")

    output: list[EMABaselineSignalRow] = []
    for row in source:
        if row.ema_20 is None or row.ema_100 is None:
            signal = None
        elif row.ema_20 > row.ema_100:
            signal = SignalState.LONG
        else:
            signal = SignalState.CASH
        output.append(EMABaselineSignalRow(feature=row, signal=signal))
    return tuple(output)
