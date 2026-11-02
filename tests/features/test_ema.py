import csv
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

from scripts.build_phase1_features import OUTPUT_FIELDS, write_feature_rows
from trading_engine.data.models import OHLCVBar
from trading_engine.features.ema import (
    EMAFeatureError,
    calculate_ema_features,
)


class EMAFeatureTests(unittest.TestCase):
    START = datetime(2024, 1, 2, 15, tzinfo=timezone.utc)

    @classmethod
    def bars(cls, symbol, closes):
        return [
            OHLCVBar(
                symbol=symbol,
                timestamp=cls.START + timedelta(hours=index),
                open=float(close),
                high=float(close),
                low=float(close),
                close=float(close),
                volume=1_000.0,
            )
            for index, close in enumerate(closes)
        ]

    def test_correct_ema_calculation_uses_sma_seed_and_recursive_formula(self):
        rows = calculate_ema_features(self.bars("SPY", range(1, 22)))
        self.assertAlmostEqual(rows[19].ema_20, 10.5)
        expected = (2.0 / 21.0) * 21.0 + (19.0 / 21.0) * 10.5
        self.assertAlmostEqual(rows[20].ema_20, expected)

    def test_symbols_are_isolated(self):
        spy = self.bars("SPY", [10.0] * 20)
        qqq = self.bars("QQQ", range(100, 120))
        interleaved = [bar for pair in zip(spy, qqq) for bar in pair]
        rows = calculate_ema_features(interleaved)
        spy_rows = [row for row in rows if row.bar.symbol == "SPY"]
        qqq_rows = [row for row in rows if row.bar.symbol == "QQQ"]
        self.assertEqual(spy_rows[-1].ema_20, 10.0)
        self.assertAlmostEqual(qqq_rows[-1].ema_20, 109.5)

    def test_out_of_chronological_order_input_is_rejected(self):
        bars = list(reversed(self.bars("SPY", [10.0, 11.0])))
        with self.assertRaisesRegex(EMAFeatureError, "chronological_order"):
            calculate_ema_features(bars)

    def test_future_prices_do_not_change_existing_features(self):
        bars = self.bars("SPY", range(1, 102))
        prefix = calculate_ema_features(bars[:100])
        complete = calculate_ema_features(bars)
        self.assertEqual(prefix, complete[:100])

    def test_input_is_not_mutated(self):
        bars = self.bars("SPY", range(1, 22))
        original = bars.copy()
        calculate_ema_features(bars)
        self.assertEqual(bars, original)

    def test_insufficient_history_is_explicitly_none(self):
        rows = calculate_ema_features(self.bars("SPY", range(1, 101)))
        self.assertTrue(all(row.ema_20 is None for row in rows[:19]))
        self.assertTrue(all(row.ema_100 is None for row in rows[:99]))
        self.assertAlmostEqual(rows[99].ema_100, 50.5)

    def test_csv_writes_blank_warmup_values_and_expected_header(self):
        rows = calculate_ema_features(self.bars("SPY", [10.0]))
        with TemporaryDirectory() as directory:
            path = Path(directory) / "features.csv"
            write_feature_rows(path, rows)
            with path.open(encoding="utf-8", newline="") as source:
                reader = csv.DictReader(source)
                written = list(reader)
        self.assertEqual(reader.fieldnames, list(OUTPUT_FIELDS))
        self.assertEqual(written[0]["ema_20"], "")
        self.assertEqual(written[0]["ema_100"], "")


if __name__ == "__main__":
    unittest.main()
