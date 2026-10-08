import unittest
from datetime import datetime, timezone

from trading_engine.data.models import OHLCVBar
from trading_engine.data.session_filter import filter_phase_one_session_bars


class PhaseOneSessionFilterTests(unittest.TestCase):
    @staticmethod
    def make_bar(timestamp: datetime, symbol: str = "SPY") -> OHLCVBar:
        return OHLCVBar(
            symbol=symbol,
            timestamp=timestamp,
            open=470.0,
            high=472.0,
            low=469.5,
            close=471.0,
            volume=1_000_000.0,
        )

    def test_january_est_keeps_10_through_15_et(self) -> None:
        bars = [
            self.make_bar(datetime(2024, 1, 2, hour, tzinfo=timezone.utc))
            for hour in range(14, 22)
        ]

        filtered = filter_phase_one_session_bars(bars)

        self.assertEqual(
            [bar.timestamp.hour for bar in filtered],
            [15, 16, 17, 18, 19, 20],
        )

    def test_july_edt_keeps_10_through_15_et(self) -> None:
        bars = [
            self.make_bar(datetime(2024, 7, 2, hour, tzinfo=timezone.utc))
            for hour in range(13, 21)
        ]

        filtered = filter_phase_one_session_bars(bars)

        self.assertEqual(
            [bar.timestamp.hour for bar in filtered],
            [14, 15, 16, 17, 18, 19],
        )

    def test_09_and_16_et_are_excluded(self) -> None:
        nine_et = self.make_bar(
            datetime(2024, 1, 2, 14, 0, tzinfo=timezone.utc)
        )
        sixteen_et = self.make_bar(
            datetime(2024, 1, 2, 21, 0, tzinfo=timezone.utc)
        )

        self.assertEqual(
            filter_phase_one_session_bars([nine_et, sixteen_et]),
            [],
        )

    def test_multiple_symbols_keep_chronological_order_and_timestamps(self) -> None:
        excluded = self.make_bar(
            datetime(2024, 1, 2, 14, 0, tzinfo=timezone.utc),
            symbol="SPY",
        )
        spy = self.make_bar(
            datetime(2024, 1, 2, 15, 0, tzinfo=timezone.utc),
            symbol="SPY",
        )
        qqq = self.make_bar(
            datetime(2024, 1, 2, 15, 0, tzinfo=timezone.utc),
            symbol="QQQ",
        )
        later_spy = self.make_bar(
            datetime(2024, 1, 2, 16, 0, tzinfo=timezone.utc),
            symbol="SPY",
        )
        bars = [excluded, qqq, spy, later_spy]

        filtered = filter_phase_one_session_bars(bars)

        self.assertEqual(filtered, [qqq, spy, later_spy])
        self.assertIs(filtered[0], qqq)
        self.assertIs(filtered[1], spy)
        self.assertIs(filtered[2], later_spy)
        self.assertTrue(
            all(bar.timestamp.tzinfo is timezone.utc for bar in filtered)
        )

    def test_input_list_is_not_mutated(self) -> None:
        bars = [
            self.make_bar(datetime(2024, 1, 2, 14, 0, tzinfo=timezone.utc)),
            self.make_bar(datetime(2024, 1, 2, 15, 0, tzinfo=timezone.utc)),
        ]
        original = list(bars)

        filtered = filter_phase_one_session_bars(bars)

        self.assertEqual(bars, original)
        self.assertIs(bars[0], original[0])
        self.assertIs(bars[1], original[1])
        self.assertIsNot(filtered, bars)


if __name__ == "__main__":
    unittest.main()
