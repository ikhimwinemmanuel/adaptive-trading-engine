import unittest
from datetime import date, datetime, timezone
from zoneinfo import ZoneInfo

from trading_engine.data.models import OHLCVBar
from trading_engine.data.session_filter import filter_phase_one_session_bars

_NEW_YORK = ZoneInfo("America/New_York")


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

    def bar_at_et(
        self,
        market_date: date,
        hour: int,
        *,
        minute: int = 0,
        symbol: str = "SPY",
    ) -> OHLCVBar:
        timestamp = datetime(
            market_date.year,
            market_date.month,
            market_date.day,
            hour,
            minute,
            tzinfo=_NEW_YORK,
        ).astimezone(timezone.utc)
        return self.make_bar(timestamp, symbol)

    @staticmethod
    def eastern_hours(bars: list[OHLCVBar]) -> list[int]:
        return [bar.timestamp.astimezone(_NEW_YORK).hour for bar in bars]

    def day_bars(self, market_date: date) -> list[OHLCVBar]:
        return [self.bar_at_et(market_date, hour) for hour in range(9, 17)]

    def test_normal_est_session_keeps_10_through_15(self) -> None:
        filtered = filter_phase_one_session_bars(
            self.day_bars(date(2024, 1, 2))
        )

        self.assertEqual(self.eastern_hours(filtered), [10, 11, 12, 13, 14, 15])
        self.assertEqual(
            [bar.timestamp.hour for bar in filtered],
            [15, 16, 17, 18, 19, 20],
        )

    def test_normal_edt_session_keeps_10_through_15(self) -> None:
        filtered = filter_phase_one_session_bars(
            self.day_bars(date(2024, 7, 2))
        )

        self.assertEqual(self.eastern_hours(filtered), [10, 11, 12, 13, 14, 15])
        self.assertEqual(
            [bar.timestamp.hour for bar in filtered],
            [14, 15, 16, 17, 18, 19],
        )

    def test_thanksgiving_friday_early_close_keeps_10_through_12(self) -> None:
        filtered = filter_phase_one_session_bars(
            self.day_bars(date(2024, 11, 29))
        )

        self.assertEqual(self.eastern_hours(filtered), [10, 11, 12])

    def test_july_3_early_close_keeps_10_through_12(self) -> None:
        filtered = filter_phase_one_session_bars(
            self.day_bars(date(2024, 7, 3))
        )

        self.assertEqual(self.eastern_hours(filtered), [10, 11, 12])

    def test_christmas_eve_early_close_keeps_10_through_12(self) -> None:
        filtered = filter_phase_one_session_bars(
            self.day_bars(date(2024, 12, 24))
        )

        self.assertEqual(self.eastern_hours(filtered), [10, 11, 12])

    def test_holiday_has_no_research_session_bars(self) -> None:
        filtered = filter_phase_one_session_bars(
            self.day_bars(date(2024, 12, 25))
        )

        self.assertEqual(filtered, [])

    def test_09_mixed_bar_and_post_close_bars_are_excluded(self) -> None:
        normal_date = date(2024, 1, 2)
        bars = [
            self.bar_at_et(normal_date, 9),
            self.bar_at_et(normal_date, 16),
        ]

        self.assertEqual(filter_phase_one_session_bars(bars), [])

    def test_full_interval_boundary_behavior(self) -> None:
        early_close_date = date(2024, 7, 3)
        normal_date = date(2024, 7, 2)
        early_boundary = [
            self.bar_at_et(early_close_date, 12),
            self.bar_at_et(early_close_date, 13),
        ]
        normal_boundary = [
            self.bar_at_et(normal_date, 15),
            self.bar_at_et(normal_date, 16),
        ]

        self.assertEqual(
            filter_phase_one_session_bars(early_boundary),
            [early_boundary[0]],
        )
        self.assertEqual(
            filter_phase_one_session_bars(normal_boundary),
            [normal_boundary[0]],
        )

    def test_non_clock_aligned_bar_is_excluded(self) -> None:
        bar = self.bar_at_et(date(2024, 1, 2), 10, minute=30)

        self.assertEqual(filter_phase_one_session_bars([bar]), [])

    def test_multiple_symbols_preserve_order_objects_and_timestamps(self) -> None:
        market_date = date(2024, 1, 2)
        excluded = self.bar_at_et(market_date, 9, symbol="SPY")
        spy = self.bar_at_et(market_date, 10, symbol="SPY")
        qqq = self.bar_at_et(market_date, 10, symbol="QQQ")
        later_spy = self.bar_at_et(market_date, 11, symbol="SPY")
        bars = [excluded, qqq, spy, later_spy]
        original = list(bars)

        filtered = filter_phase_one_session_bars(bars)

        self.assertEqual(filtered, [qqq, spy, later_spy])
        self.assertEqual(bars, original)
        self.assertIs(filtered[0], qqq)
        self.assertIs(filtered[1], spy)
        self.assertIs(filtered[2], later_spy)
        self.assertTrue(
            all(bar.timestamp.tzinfo is timezone.utc for bar in filtered)
        )
        self.assertIsNot(filtered, bars)


if __name__ == "__main__":
    unittest.main()
