"""Point-in-time exponential moving-average features."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

from trading_engine.data.models import OHLCVBar
from trading_engine.data.validation import validate_bars

EMA_20_PERIOD = 20
EMA_100_PERIOD = 100


class EMAFeatureError(ValueError):
    """Raised when input bars cannot be used for deterministic EMA features."""


@dataclass(frozen=True, slots=True)
class EMAFeatureRow:
    """An immutable source bar with its point-in-time EMA values."""

    bar: OHLCVBar
    ema_20: float | None
    ema_100: float | None


@dataclass(slots=True)
class _EMAState:
    period: int
    closes: list[float]
    value: float | None = None

    def update(self, close: float) -> float | None:
        if self.value is None:
            self.closes.append(close)
            if len(self.closes) < self.period:
                return None
            self.value = sum(self.closes) / self.period
            self.closes.clear()
            return self.value

        alpha = 2.0 / (self.period + 1.0)
        self.value = alpha * close + (1.0 - alpha) * self.value
        return self.value


def calculate_ema_features(bars: Iterable[OHLCVBar]) -> tuple[EMAFeatureRow, ...]:
    """Calculate close-only 20- and 100-period EMAs independently by symbol.

    The first value for each EMA is the simple mean of that symbol's first full
    period. Earlier values are ``None``. Every later value uses only the current
    close and the immediately preceding EMA for the same symbol.
    """

    source = tuple(bars)
    problems = {
        name: indexes
        for name, indexes in validate_bars(source).items()
        if indexes
    }
    if problems:
        raise EMAFeatureError(f"bars failed validation: {problems}")

    states: dict[str, tuple[_EMAState, _EMAState]] = {}
    output: list[EMAFeatureRow] = []
    for bar in source:
        ema_20_state, ema_100_state = states.setdefault(
            bar.symbol,
            (
                _EMAState(EMA_20_PERIOD, []),
                _EMAState(EMA_100_PERIOD, []),
            ),
        )
        output.append(
            EMAFeatureRow(
                bar=bar,
                ema_20=ema_20_state.update(float(bar.close)),
                ema_100=ema_100_state.update(float(bar.close)),
            )
        )
    return tuple(output)
