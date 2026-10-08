import unittest
from datetime import datetime, timezone

from trading_engine.data.models import OHLCVBar
from trading_engine.data.validation import (
    check_chronological_order,
    check_duplicate_bars,
    check_missing_values,
    check_ohlc_relationships,
    check_volume_values,
    validate_bars,
)


class BarValidationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.timestamp = datetime(2024, 1, 2, 10, 0, tzinfo=timezone.utc)
        self.valid_row: dict[str, object] = {
            "symbol": "SPY",
            "timestamp": self.timestamp,
            "open": 470.0,
            "high": 472.0,
            "low": 469.5,
            "close": 471.0,
            "volume": 1_000_000.0,
        }

    def make_row(self, **changes: object) -> dict[str, object]:
        return self.valid_row | changes

    def test_valid_bars_pass_every_check(self) -> None:
        bars = [
            OHLCVBar(**self.valid_row),
            OHLCVBar(
                **self.make_row(
                    timestamp=datetime(2024, 1, 2, 11, 0, tzinfo=timezone.utc)
                )
            ),
        ]

        self.assertEqual(
            validate_bars(bars),
            {
                "missing_values": [],
                "duplicate_bars": [],
                "chronological_order": [],
                "ohlc_relationships": [],
                "volume_values": [],
            },
        )

    def test_missing_values_include_blank_symbols_and_none(self) -> None:
        rows = [self.make_row(symbol=""), self.make_row(close=None), self.make_row()]

        self.assertEqual(check_missing_values(rows), [0, 1])

    def test_duplicate_symbol_timestamp_rows_are_reported(self) -> None:
        rows = [
            self.make_row(),
            self.make_row(),
            self.make_row(symbol="QQQ"),
            self.make_row(
                timestamp=datetime(2024, 1, 2, 11, 0, tzinfo=timezone.utc)
            ),
        ]

        self.assertEqual(check_duplicate_bars(rows), [1])

    def test_order_is_checked_separately_for_each_symbol(self) -> None:
        rows = [
            self.make_row(),
            self.make_row(symbol="QQQ"),
            self.make_row(timestamp=datetime(2024, 1, 2, 11, 0, tzinfo=timezone.utc)),
            self.make_row(
                symbol="QQQ",
                timestamp=datetime(2024, 1, 2, 11, 0, tzinfo=timezone.utc),
            ),
            self.make_row(timestamp=datetime(2024, 1, 2, 9, 0, tzinfo=timezone.utc)),
        ]

        self.assertEqual(check_chronological_order(rows), [4])

    def test_invalid_or_naive_timestamps_are_reported(self) -> None:
        rows = [
            self.make_row(timestamp=datetime(2024, 1, 2, 10, 0)),
            self.make_row(timestamp="2024-01-02T10:00:00Z"),
            self.make_row(),
        ]

        self.assertEqual(check_chronological_order(rows), [0, 1])

    def test_invalid_ohlc_rows_are_reported(self) -> None:
        rows = [
            self.make_row(),
            self.make_row(high=470.5),
            self.make_row(low=470.5),
            self.make_row(open=0.0),
        ]

        self.assertEqual(check_ohlc_relationships(rows), [1, 2, 3])

    def test_non_finite_ohlc_values_are_reported(self) -> None:
        rows = [
            self.make_row(),
            self.make_row(open=float("nan")),
            self.make_row(high=float("inf")),
            self.make_row(low=float("-inf")),
        ]

        self.assertEqual(check_ohlc_relationships(rows), [1, 2, 3])

    def test_invalid_volume_values_are_reported(self) -> None:
        rows = [
            self.make_row(volume=0.0),
            self.make_row(volume=-1.0),
            self.make_row(volume=float("nan")),
            self.make_row(volume=float("inf")),
            self.make_row(volume=float("-inf")),
        ]

        self.assertEqual(check_volume_values(rows), [1, 2, 3, 4])


if __name__ == "__main__":
    unittest.main()
