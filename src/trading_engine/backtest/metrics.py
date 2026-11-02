"""Performance metrics for deterministic backtest outputs."""

from __future__ import annotations

from collections.abc import Iterable
from datetime import datetime
from math import exp, log, sqrt
from statistics import mean, stdev
from zoneinfo import ZoneInfo

_NEW_YORK = ZoneInfo("America/New_York")


def daily_returns(points: Iterable[tuple[datetime, float]]) -> tuple[float, ...]:
    """Return close-to-close returns using the last observation per NY date."""

    daily: dict[object, float] = {}
    for timestamp, equity in points:
        daily[timestamp.astimezone(_NEW_YORK).date()] = equity
    values = [daily[day] for day in sorted(daily)]
    return tuple(
        current / previous - 1.0
        for previous, current in zip(values, values[1:])
        if previous > 0
    )


def maximum_drawdown(values: Iterable[float]) -> float:
    peak = 0.0
    worst = 0.0
    for value in values:
        peak = max(peak, value)
        if peak > 0:
            worst = min(worst, value / peak - 1.0)
    return worst


def sharpe_ratio(returns: Iterable[float]) -> float | None:
    values = tuple(returns)
    if len(values) < 2:
        return None
    volatility = stdev(values)
    return None if volatility == 0 else sqrt(252.0) * mean(values) / volatility


def sortino_ratio(returns: Iterable[float]) -> float | None:
    values = tuple(returns)
    if not values:
        return None
    downside = sqrt(mean(min(value, 0.0) ** 2 for value in values))
    return None if downside == 0 else sqrt(252.0) * mean(values) / downside


def cagr(initial: float, final: float, start: datetime, end: datetime) -> float | None:
    elapsed_years = (end - start).total_seconds() / (365.25 * 24 * 60 * 60)
    if initial <= 0 or final < 0 or elapsed_years <= 0:
        return None
    if final == 0:
        return -1.0
    try:
        return exp(log(final / initial) / elapsed_years) - 1.0
    except OverflowError:
        return float("inf")
