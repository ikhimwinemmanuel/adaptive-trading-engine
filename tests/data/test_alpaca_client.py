import os
import unittest
from contextlib import redirect_stdout
from datetime import datetime, timezone
from io import StringIO
from types import SimpleNamespace
from unittest.mock import patch

from alpaca.data.enums import Adjustment, DataFeed
from alpaca.data.timeframe import TimeFrameUnit

from trading_engine.data.alpaca_client import AlpacaHistoricalDataClient
from trading_engine.data.models import OHLCVBar
from scripts.check_alpaca_data import main as run_manual_check


class AlpacaHistoricalDataClientTests(unittest.TestCase):
    def setUp(self) -> None:
        environment = patch.dict(
            os.environ,
            {
                "ALPACA_API_KEY": "unit-test-key",
                "ALPACA_SECRET_KEY": "unit-test-secret",
            },
            clear=True,
        )
        load_dotenv = patch("trading_engine.data.alpaca_client.load_dotenv")
        sdk_client = patch(
            "trading_engine.data.alpaca_client.StockHistoricalDataClient"
        )

        environment.start()
        self.mock_load_dotenv = load_dotenv.start()
        self.mock_sdk_client_class = sdk_client.start()
        self.addCleanup(environment.stop)
        self.addCleanup(load_dotenv.stop)
        self.addCleanup(sdk_client.stop)

        self.mock_sdk_client = self.mock_sdk_client_class.return_value
        self.client = AlpacaHistoricalDataClient()
        self.start = datetime(2024, 1, 2, 0, 0, tzinfo=timezone.utc)
        self.end = datetime(2024, 1, 4, 0, 0, tzinfo=timezone.utc)

    @staticmethod
    def make_alpaca_bar(
        symbol: str = "SPY",
        timestamp: datetime | None = None,
        **changes: object,
    ) -> SimpleNamespace:
        values = {
            "symbol": symbol,
            "timestamp": timestamp
            or datetime(2024, 1, 2, 15, 0, tzinfo=timezone.utc),
            "open": 470.0,
            "high": 472.0,
            "low": 469.5,
            "close": 471.0,
            "volume": 1_000_000.0,
        }
        values.update(changes)
        return SimpleNamespace(**values)

    def set_response(self, data: dict[str, list[SimpleNamespace]]) -> None:
        self.mock_sdk_client.get_stock_bars.return_value = SimpleNamespace(data=data)

    def test_missing_credentials_fail_clearly(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaisesRegex(
                RuntimeError, "ALPACA_API_KEY, ALPACA_SECRET_KEY"
            ):
                AlpacaHistoricalDataClient()

    def test_alpaca_bar_is_converted_to_ohlcv_bar(self) -> None:
        alpaca_bar = self.make_alpaca_bar()
        self.set_response({"SPY": [alpaca_bar]})

        bars = self.client.fetch_bars("SPY", self.start, self.end)

        self.assertEqual(len(bars), 1)
        self.assertIsInstance(bars[0], OHLCVBar)
        self.assertEqual(bars[0].symbol, "SPY")
        self.assertEqual(bars[0].timestamp, alpaca_bar.timestamp)
        self.assertEqual(bars[0].open, 470.0)
        self.assertEqual(bars[0].high, 472.0)
        self.assertEqual(bars[0].low, 469.5)
        self.assertEqual(bars[0].close, 471.0)
        self.assertEqual(bars[0].volume, 1_000_000.0)

        request = self.mock_sdk_client.get_stock_bars.call_args.args[0]
        self.assertEqual(request.symbol_or_symbols, ["SPY"])
        self.assertEqual(request.timeframe.amount, 1)
        self.assertEqual(request.timeframe.unit, TimeFrameUnit.Hour)
        self.assertEqual(request.feed, DataFeed.SIP)
        self.assertEqual(request.adjustment, Adjustment.ALL)

    def test_iex_feed_can_be_requested_explicitly(self) -> None:
        self.set_response({"SPY": []})

        self.client.fetch_bars(
            "SPY",
            self.start,
            self.end,
            feed=DataFeed.IEX,
        )

        request = self.mock_sdk_client.get_stock_bars.call_args.args[0]
        self.assertEqual(request.feed, DataFeed.IEX)
        self.assertEqual(request.adjustment, Adjustment.ALL)

    def test_multiple_symbols_are_requested_and_returned(self) -> None:
        self.set_response(
            {
                "SPY": [self.make_alpaca_bar(symbol="SPY")],
                "QQQ": [
                    self.make_alpaca_bar(
                        symbol="QQQ",
                        timestamp=datetime(2024, 1, 2, 16, 0, tzinfo=timezone.utc),
                    )
                ],
            }
        )

        bars = self.client.fetch_bars(["SPY", "QQQ"], self.start, self.end)

        request = self.mock_sdk_client.get_stock_bars.call_args.args[0]
        self.assertEqual(request.symbol_or_symbols, ["SPY", "QQQ"])
        self.assertEqual([bar.symbol for bar in bars], ["SPY", "QQQ"])

    def test_output_is_chronological_across_symbols(self) -> None:
        early = datetime(2024, 1, 2, 14, 0, tzinfo=timezone.utc)
        middle = datetime(2024, 1, 2, 15, 0, tzinfo=timezone.utc)
        late = datetime(2024, 1, 2, 16, 0, tzinfo=timezone.utc)
        self.set_response(
            {
                "QQQ": [self.make_alpaca_bar(symbol="QQQ", timestamp=late)],
                "SPY": [
                    self.make_alpaca_bar(symbol="SPY", timestamp=middle),
                    self.make_alpaca_bar(symbol="SPY", timestamp=early),
                ],
            }
        )

        bars = self.client.fetch_bars(["SPY", "QQQ"], self.start, self.end)

        self.assertEqual([bar.timestamp for bar in bars], [early, middle, late])

    def test_invalid_received_values_are_rejected(self) -> None:
        self.set_response({"SPY": [self.make_alpaca_bar(volume=-1.0)]})

        with self.assertRaisesRegex(ValueError, "volume"):
            self.client.fetch_bars("SPY", self.start, self.end)

    def test_observed_20_utc_duplicate_payload_is_rejected(self) -> None:
        observed_timestamp = datetime(2024, 1, 2, 20, 0, tzinfo=timezone.utc)
        bar = self.make_alpaca_bar(timestamp=observed_timestamp)
        duplicate = self.make_alpaca_bar(timestamp=observed_timestamp)
        self.set_response({"SPY": [bar, duplicate]})

        with self.assertRaisesRegex(ValueError, "duplicate_bars"):
            self.client.fetch_bars("SPY", self.start, self.end)

    def test_manual_script_prints_each_returned_bar_once(self) -> None:
        bars = [
            OHLCVBar(
                symbol="SPY",
                timestamp=datetime(2024, 1, day, hour, tzinfo=timezone.utc),
                open=470.0,
                high=472.0,
                low=469.5,
                close=471.0,
                volume=1_000_000.0,
            )
            for day in (2, 3)
            for hour in range(14, 22)
        ]

        output = StringIO()
        with patch(
            "scripts.check_alpaca_data.AlpacaHistoricalDataClient"
        ) as manual_client:
            manual_client.return_value.fetch_bars.return_value = bars
            with redirect_stdout(output):
                run_manual_check()

        manual_client.return_value.fetch_bars.assert_called_once_with(
            "SPY",
            start=datetime(2024, 1, 2, tzinfo=timezone.utc),
            end=datetime(2024, 1, 4, tzinfo=timezone.utc),
            feed=DataFeed.SIP,
        )

        output_lines = output.getvalue().splitlines()
        bar_lines = [line for line in output_lines if line.startswith("SPY ")]
        self.assertEqual(len(output_lines), 17)
        self.assertEqual(len(bar_lines), 16)
        self.assertEqual(len(set(bar_lines)), 16)
        self.assertEqual(output_lines[-1], "number of bars returned: 16")


if __name__ == "__main__":
    unittest.main()
