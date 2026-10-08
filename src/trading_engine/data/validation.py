"""Validation helpers for collections of OHLCV bars."""

from collections.abc import Iterable, Mapping
from datetime import datetime
from math import isfinite, isnan
from numbers import Real
from typing import TypeAlias

from trading_engine.data.models import OHLCVBar

BarRecord: TypeAlias = OHLCVBar | Mapping[str, object]

_REQUIRED_FIELDS = ("symbol", "timestamp", "open", "high", "low", "close", "volume")
_PRICE_FIELDS = ("open", "high", "low", "close")


def _get_value(bar: BarRecord, field: str) -> object:
    if isinstance(bar, Mapping):
        return bar.get(field)
    return getattr(bar, field, None)


def _is_missing(value: object) -> bool:
    if value is None:
        return True
    if isinstance(value, str):
        return not value.strip()
    return isinstance(value, Real) and not isinstance(value, bool) and isnan(float(value))


def _is_finite_number(value: object) -> bool:
    return (
        isinstance(value, Real)
        and not isinstance(value, bool)
        and isfinite(float(value))
    )


def _is_timezone_aware(value: object) -> bool:
    return (
        isinstance(value, datetime)
        and value.tzinfo is not None
        and value.utcoffset() is not None
    )


def check_missing_values(bars: Iterable[BarRecord]) -> list[int]:
    """Return indexes of rows with a missing required value."""

    return [
        index
        for index, bar in enumerate(bars)
        if any(_is_missing(_get_value(bar, field)) for field in _REQUIRED_FIELDS)
    ]


def check_duplicate_bars(bars: Iterable[BarRecord]) -> list[int]:
    """Return indexes of repeated symbol/timestamp pairs after their first row."""

    seen: set[tuple[object, object]] = set()
    duplicates: list[int] = []

    for index, bar in enumerate(bars):
        symbol = _get_value(bar, "symbol")
        timestamp = _get_value(bar, "timestamp")
        if _is_missing(symbol) or _is_missing(timestamp):
            continue

        key = (symbol, timestamp)
        if key in seen:
            duplicates.append(index)
        else:
            seen.add(key)

    return duplicates


def check_chronological_order(bars: Iterable[BarRecord]) -> list[int]:
    """Return indexes that move backward in time within the same symbol."""

    latest_by_symbol: dict[object, datetime] = {}
    out_of_order: list[int] = []

    for index, bar in enumerate(bars):
        symbol = _get_value(bar, "symbol")
        timestamp = _get_value(bar, "timestamp")
        if _is_missing(symbol) or _is_missing(timestamp):
            continue
        if not _is_timezone_aware(timestamp):
            out_of_order.append(index)
            continue

        latest = latest_by_symbol.get(symbol)
        if latest is not None and timestamp < latest:
            out_of_order.append(index)
            continue
        latest_by_symbol[symbol] = timestamp

    return out_of_order


def check_ohlc_relationships(bars: Iterable[BarRecord]) -> list[int]:
    """Return indexes with non-positive prices or impossible OHLC relationships."""

    invalid: list[int] = []

    for index, bar in enumerate(bars):
        values = {field: _get_value(bar, field) for field in _PRICE_FIELDS}
        if any(not _is_finite_number(value) or value <= 0 for value in values.values()):
            invalid.append(index)
            continue

        open_price = float(values["open"])
        high_price = float(values["high"])
        low_price = float(values["low"])
        close_price = float(values["close"])
        high_is_invalid = (
            high_price < open_price
            or high_price < close_price
            or high_price < low_price
        )
        low_is_invalid = (
            low_price > open_price
            or low_price > close_price
            or low_price > high_price
        )
        if high_is_invalid or low_is_invalid:
            invalid.append(index)

    return invalid


def check_volume_values(bars: Iterable[BarRecord]) -> list[int]:
    """Return indexes of rows whose volume is not finite and non-negative."""

    invalid: list[int] = []
    for index, bar in enumerate(bars):
        volume = _get_value(bar, "volume")
        if not _is_finite_number(volume) or volume < 0:
            invalid.append(index)
    return invalid


def validate_bars(bars: Iterable[BarRecord]) -> dict[str, list[int]]:
    """Run all collection checks and return offending row indexes by rule."""

    rows = list(bars)
    return {
        "missing_values": check_missing_values(rows),
        "duplicate_bars": check_duplicate_bars(rows),
        "chronological_order": check_chronological_order(rows),
        "ohlc_relationships": check_ohlc_relationships(rows),
        "volume_values": check_volume_values(rows),
    }
