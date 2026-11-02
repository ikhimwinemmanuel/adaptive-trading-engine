import unittest
from datetime import datetime, timedelta, timezone

from trading_engine.data.models import OHLCVBar
from trading_engine.features.ema import EMAFeatureRow
from trading_engine.strategies.ema_baseline import (
    SignalState,
    generate_ema_baseline_signals,
)


class EMABaselineSignalTests(unittest.TestCase):
    START = datetime(2024, 1, 2, 15, tzinfo=timezone.utc)

    @classmethod
    def row(cls, symbol="SPY", *, offset=0, ema_20=101.0, ema_100=100.0):
        price = 100.0 + offset
        return EMAFeatureRow(
            bar=OHLCVBar(
                symbol=symbol,
                timestamp=cls.START + timedelta(hours=offset),
                open=price,
                high=price + 1.0,
                low=price - 1.0,
                close=price,
                volume=1_000.0,
            ),
            ema_20=ema_20,
            ema_100=ema_100,
        )

    def test_ema20_above_ema100_is_long(self):
        signal = generate_ema_baseline_signals([self.row(ema_20=101, ema_100=100)])
        self.assertIs(signal[0].signal, SignalState.LONG)

    def test_ema20_below_ema100_is_cash(self):
        signal = generate_ema_baseline_signals([self.row(ema_20=99, ema_100=100)])
        self.assertIs(signal[0].signal, SignalState.CASH)

    def test_equal_emas_are_cash(self):
        signal = generate_ema_baseline_signals([self.row(ema_20=100, ema_100=100)])
        self.assertIs(signal[0].signal, SignalState.CASH)

    def test_missing_either_ema_has_no_actionable_signal(self):
        rows = [
            self.row("SPY", ema_20=None, ema_100=100),
            self.row("QQQ", ema_20=100, ema_100=None),
        ]
        signals = generate_ema_baseline_signals(rows)
        self.assertEqual([signal.signal for signal in signals], [None, None])

    def test_symbols_remain_isolated(self):
        spy = self.row("SPY", ema_20=101, ema_100=100)
        qqq = self.row("QQQ", ema_20=1, ema_100=1_000)
        spy_alone = generate_ema_baseline_signals([spy])[0]
        spy_with_qqq = generate_ema_baseline_signals([spy, qqq])[0]
        self.assertEqual(spy_alone, spy_with_qqq)
        self.assertIs(spy_with_qqq.signal, SignalState.LONG)

    def test_future_rows_do_not_change_existing_signals(self):
        rows = [
            self.row(offset=0, ema_20=101, ema_100=100),
            self.row(offset=1, ema_20=1, ema_100=1_000),
        ]
        prefix = generate_ema_baseline_signals(rows[:1])
        complete = generate_ema_baseline_signals(rows)
        self.assertEqual(prefix, complete[:1])

    def test_input_is_not_mutated_and_values_are_preserved(self):
        rows = [self.row()]
        original = rows.copy()
        signals = generate_ema_baseline_signals(rows)
        self.assertEqual(rows, original)
        self.assertIs(signals[0].feature, rows[0])

    def test_input_order_is_preserved_deterministically(self):
        rows = [
            self.row("DIA", offset=0),
            self.row("IWM", offset=0),
            self.row("QQQ", offset=0),
            self.row("SPY", offset=0),
        ]
        first = generate_ema_baseline_signals(rows)
        second = generate_ema_baseline_signals(rows)
        self.assertEqual(first, second)
        self.assertEqual([row.feature for row in first], rows)


if __name__ == "__main__":
    unittest.main()
