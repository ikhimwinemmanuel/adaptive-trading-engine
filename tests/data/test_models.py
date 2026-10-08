import unittest
from datetime import datetime, timezone

from trading_engine.data.models import OHLCVBar


class OHLCVBarTests(unittest.TestCase):
    def setUp(self) -> None:
        self.valid_values = {
            "symbol": "SPY",
            "timestamp": datetime(2024, 1, 2, 10, 0, tzinfo=timezone.utc),
            "open": 470.0,
            "high": 472.0,
            "low": 469.5,
            "close": 471.0,
            "volume": 1_000_000.0,
        }

    def make_bar(self, **changes: object) -> OHLCVBar:
        values = self.valid_values | changes
        return OHLCVBar(**values)

    def test_valid_bar_stores_ohlcv_values(self) -> None:
        bar = self.make_bar(volume=0.0)

        self.assertEqual(bar.symbol, "SPY")
        self.assertEqual(bar.close, 471.0)
        self.assertEqual(bar.volume, 0.0)

    def test_timestamp_is_required(self) -> None:
        with self.assertRaisesRegex(ValueError, "timestamp must exist"):
            self.make_bar(timestamp=None)

    def test_timestamp_must_be_a_datetime(self) -> None:
        with self.assertRaisesRegex(TypeError, "timestamp must be a datetime"):
            self.make_bar(timestamp="2024-01-02T10:00:00Z")

    def test_timestamp_must_be_timezone_aware(self) -> None:
        with self.assertRaisesRegex(ValueError, "timestamp must be timezone-aware"):
            self.make_bar(timestamp=datetime(2024, 1, 2, 10, 0))

    def test_symbol_must_not_be_empty(self) -> None:
        for symbol in ("", "   "):
            with self.subTest(symbol=symbol):
                with self.assertRaisesRegex(ValueError, "symbol must not be empty"):
                    self.make_bar(symbol=symbol)

    def test_prices_must_be_finite_and_positive(self) -> None:
        for field in ("open", "high", "low", "close"):
            for invalid_price in (0.0, -1.0, float("nan"), float("inf"), float("-inf")):
                with self.subTest(field=field, invalid_price=invalid_price):
                    with self.assertRaisesRegex(ValueError, "price must be a positive"):
                        self.make_bar(**{field: invalid_price})

    def test_equal_ohlc_prices_are_valid(self) -> None:
        bar = self.make_bar(open=470.0, high=470.0, low=470.0, close=470.0)

        self.assertEqual(bar.high, bar.low)

    def test_invalid_ohlc_relationships_are_rejected(self) -> None:
        invalid_values = (
            {"open": 473.0},
            {"close": 473.0},
            {"open": 469.0, "high": 470.0, "low": 471.0, "close": 469.5},
            {"low": 470.5},
            {"open": 472.0, "high": 473.0, "low": 471.5},
        )

        for values in invalid_values:
            with self.subTest(values=values):
                with self.assertRaises(ValueError):
                    self.make_bar(**values)

    def test_volume_must_be_finite_and_non_negative(self) -> None:
        for invalid_volume in (-1.0, float("nan"), float("inf"), float("-inf")):
            with self.subTest(invalid_volume=invalid_volume):
                with self.assertRaisesRegex(ValueError, "volume must be a non-negative"):
                    self.make_bar(volume=invalid_volume)


if __name__ == "__main__":
    unittest.main()
