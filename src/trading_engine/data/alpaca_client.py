"""Read-only access to Alpaca historical stock bars."""

import os
from collections.abc import Iterable
from datetime import datetime

from alpaca.data.enums import Adjustment, DataFeed
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.models import Bar as AlpacaBar
from alpaca.data.requests import StockBarsRequest
from alpaca.data.timeframe import TimeFrame
from dotenv import load_dotenv

from trading_engine.data.models import OHLCVBar
from trading_engine.data.validation import validate_bars


class AlpacaHistoricalDataClient:
    """Fetch and validate historical stock bars from Alpaca."""

    def __init__(self) -> None:
        load_dotenv()

        api_key = os.getenv("ALPACA_API_KEY")
        secret_key = os.getenv("ALPACA_SECRET_KEY")
        missing = [
            name
            for name, value in (
                ("ALPACA_API_KEY", api_key),
                ("ALPACA_SECRET_KEY", secret_key),
            )
            if not value or not value.strip()
        ]
        if missing:
            raise RuntimeError(
                "Missing required Alpaca environment variable(s): " + ", ".join(missing)
            )

        self._client = StockHistoricalDataClient(
            api_key=api_key.strip(),
            secret_key=secret_key.strip(),
        )

    def fetch_bars(
        self,
        symbols: str | Iterable[str],
        start: datetime,
        end: datetime,
        *,
        feed: DataFeed = DataFeed.SIP,
    ) -> list[OHLCVBar]:
        """Fetch fully adjusted hourly bars.

        SIP is the default because it represents consolidated US exchange data.
        """

        requested_symbols = self._normalise_symbols(symbols)
        self._validate_datetime("start", start)
        self._validate_datetime("end", end)
        if start >= end:
            raise ValueError("start must be earlier than end")

        request = StockBarsRequest(
            symbol_or_symbols=requested_symbols,
            timeframe=TimeFrame.Hour,
            start=start,
            end=end,
            adjustment=Adjustment.ALL,
            feed=feed,
        )
        response = self._client.get_stock_bars(request)

        bars = [
            self._convert_bar(bar)
            for symbol_bars in response.data.values()
            for bar in symbol_bars
        ]
        bars.sort(key=lambda bar: (bar.timestamp, bar.symbol))

        problems = {
            rule: indexes
            for rule, indexes in validate_bars(bars).items()
            if indexes
        }
        if problems:
            raise ValueError(f"Alpaca returned invalid historical bars: {problems}")

        return bars

    @staticmethod
    def _convert_bar(bar: AlpacaBar) -> OHLCVBar:
        return OHLCVBar(
            symbol=bar.symbol,
            timestamp=bar.timestamp,
            open=float(bar.open),
            high=float(bar.high),
            low=float(bar.low),
            close=float(bar.close),
            volume=float(bar.volume),
        )

    @staticmethod
    def _normalise_symbols(symbols: str | Iterable[str]) -> list[str]:
        values = [symbols] if isinstance(symbols, str) else list(symbols)
        if not values:
            raise ValueError("at least one symbol is required")

        normalised: list[str] = []
        for symbol in values:
            if not isinstance(symbol, str) or not symbol.strip():
                raise ValueError("symbols must not be empty")
            normalised.append(symbol.strip())
        return normalised

    @staticmethod
    def _validate_datetime(name: str, value: datetime) -> None:
        if not isinstance(value, datetime):
            raise TypeError(f"{name} must be a datetime")
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError(f"{name} must be timezone-aware")
