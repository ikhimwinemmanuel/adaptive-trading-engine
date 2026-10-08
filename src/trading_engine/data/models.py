"""Core market-data models."""

from dataclasses import dataclass
from datetime import datetime
from math import isfinite
from numbers import Real


@dataclass(frozen=True, slots=True)
class OHLCVBar:
    """One completed market-data bar for a symbol."""

    symbol: str
    timestamp: datetime
    open: float
    high: float
    low: float
    close: float
    volume: float

    def __post_init__(self) -> None:
        if not isinstance(self.symbol, str) or not self.symbol.strip():
            raise ValueError("symbol must not be empty")

        if self.timestamp is None:
            raise ValueError("timestamp must exist")
        if not isinstance(self.timestamp, datetime):
            raise TypeError("timestamp must be a datetime")
        if self.timestamp.tzinfo is None or self.timestamp.utcoffset() is None:
            raise ValueError("timestamp must be timezone-aware")

        prices = {
            "open": self.open,
            "high": self.high,
            "low": self.low,
            "close": self.close,
        }
        for name, price in prices.items():
            if (
                isinstance(price, bool)
                or not isinstance(price, Real)
                or not isfinite(float(price))
                or price <= 0
            ):
                raise ValueError(f"{name} price must be a positive finite number")

        if self.high < self.open or self.high < self.close or self.high < self.low:
            raise ValueError("high must be greater than or equal to open, close, and low")
        if self.low > self.open or self.low > self.close or self.low > self.high:
            raise ValueError("low must be less than or equal to open, close, and high")

        if (
            isinstance(self.volume, bool)
            or not isinstance(self.volume, Real)
            or not isfinite(float(self.volume))
            or self.volume < 0
        ):
            raise ValueError("volume must be a non-negative finite number")
