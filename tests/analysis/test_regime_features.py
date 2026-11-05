import json
import unittest
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import scripts.run_exp004_regime_features as exp004
from trading_engine.analysis.regime_features import (
    CompletedEntry, build_entry_observations, grouped_analysis,
    quintile_analysis,
)
from trading_engine.data.alignment import REQUIRED_SYMBOLS
from trading_engine.data.models import OHLCVBar
from trading_engine.features.ema import EMAFeatureRow
from trading_engine.strategies.ema_baseline import EMABaselineSignalRow, SignalState

UTC = timezone.utc
START = datetime(2024, 1, 2, 15, tzinfo=UTC)


def panel(*, future_multiplier=1.0):
    rows = []
    for index in range(30):
        timestamp = START + timedelta(hours=index)
        for offset, symbol in enumerate(sorted(REQUIRED_SYMBOLS)):
            base = 100.0 + offset * 10 + index
            price = base if index <= 24 else base * future_multiplier
            ema20 = price * 0.99 + index * 0.2
            ema100 = price * 0.98 + index * 0.1
            rows.append(EMABaselineSignalRow(
                EMAFeatureRow(
                    OHLCVBar(symbol, timestamp, price, price * 1.01,
                             price * 0.99, price, 1_000),
                    ema20, ema100,
                ),
                SignalState.LONG,
            ))
    return rows


def entries():
    output = []
    for entry_id, index in enumerate(range(20, 25), start=1):
        signal = START + timedelta(hours=index)
        execution = signal + timedelta(minutes=30)
        output.append(CompletedEntry(
            entry_id, REQUIRED_SYMBOLS[(entry_id - 1) % 4], signal, execution,
            execution + timedelta(days=entry_id * 7), 2_500,
            (-1 if entry_id % 2 == 0 else 1) * entry_id * 25,
        ))
    return output


def feature_values(observation):
    return (
        observation.ema_separation, observation.ema20_slope,
        observation.ema100_slope, observation.trailing_return,
        observation.realized_volatility, observation.recent_range_to_price,
        observation.cross_asset_breadth, observation.spy_regime_long,
        observation.symbol, observation.calendar_year,
    )


class CausalFeatureTests(unittest.TestCase):
    def test_changing_prices_after_signal_cannot_change_features(self):
        entry = [entries()[0]]
        original = build_entry_observations(panel(), entry)[0]
        changed = build_entry_observations(panel(future_multiplier=50), entry)[0]
        self.assertEqual(feature_values(original), feature_values(changed))

    def test_execution_price_cannot_influence_features(self):
        entry = entries()[0]
        changed = replace(entry, entry_capital=entry.entry_capital * 100)
        first = build_entry_observations(panel(), [entry])[0]
        second = build_entry_observations(panel(), [changed])[0]
        self.assertEqual(feature_values(first), feature_values(second))
        self.assertNotEqual(first.net_trade_return, second.net_trade_return)

    def test_trade_outcome_cannot_influence_features(self):
        entry = entries()[0]
        changed = replace(entry, net_pnl=-entry.net_pnl,
                          exit_timestamp=entry.exit_timestamp + timedelta(days=100))
        first = build_entry_observations(panel(), [entry])[0]
        second = build_entry_observations(panel(), [changed])[0]
        self.assertEqual(feature_values(first), feature_values(second))
        self.assertNotEqual(first.profitable, second.profitable)
        self.assertNotEqual(first.holding_duration_hours, second.holding_duration_hours)

    def test_later_bars_cannot_influence_rolling_features(self):
        entry = [entries()[2]]
        full = build_entry_observations(panel(), entry)[0]
        cutoff = entry[0].signal_timestamp
        prefix = [row for row in panel()
                  if row.feature.bar.timestamp <= cutoff]
        prefix_result = build_entry_observations(prefix, entry)[0]
        self.assertEqual(feature_values(full), feature_values(prefix_result))

    def test_feature_calculation_is_deterministic(self):
        first = build_entry_observations(panel(), entries())
        second = build_entry_observations(panel(), entries())
        self.assertEqual(first, second)
        self.assertEqual(quintile_analysis(first), quintile_analysis(second))

    def test_quintiles_and_required_groups_cover_all_entries(self):
        observations = build_entry_observations(panel(), entries())
        quintiles = quintile_analysis(observations)
        self.assertEqual(len(quintiles), 30)
        self.assertTrue(all(row["trades"] == 1 for row in quintiles))
        self.assertEqual(sum(row["trades"] for row in grouped_analysis(
            observations, "symbol")), len(observations))

    def test_2025_signal_panel_is_rejected(self):
        bad_rows = panel()
        source = bad_rows[0]
        bad_bar = replace(source.feature.bar, timestamp=datetime(2025, 1, 1, tzinfo=UTC))
        bad_rows[0] = replace(source, feature=replace(source.feature, bar=bad_bar))
        with self.assertRaisesRegex(ValueError, "2025"):
            build_entry_observations(bad_rows, entries())


class RunnerSafetyTests(unittest.TestCase):
    def test_dirty_worktree_is_rejected_before_inputs(self):
        with TemporaryDirectory() as directory:
            with patch.object(exp004, "git_provenance",
                              side_effect=RuntimeError("dirty tracked worktree")):
                with self.assertRaisesRegex(RuntimeError, "dirty"):
                    exp004.run_experiment(
                        signals_path=Path(directory) / "missing.csv",
                        baseline_dir=Path(directory) / "missing",
                        result_dir=Path(directory) / "output",
                    )

    def test_existing_result_is_refused_before_inputs(self):
        with TemporaryDirectory() as directory:
            output = Path(directory) / "output"
            output.mkdir()
            with (
                patch.object(exp004, "git_provenance", return_value="a" * 40),
                patch("pathlib.Path.read_text", side_effect=AssertionError("input read")),
            ):
                with self.assertRaisesRegex(FileExistsError, "refusing to overwrite"):
                    exp004.run_experiment(result_dir=output)

    def test_synthetic_run_publishes_exact_required_files(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            baseline = root / "baseline"
            baseline.mkdir()
            signal_path = root / "signals.csv"
            signal_path.write_bytes(b"signals")
            trades_path = baseline / "trades.csv"
            trades_path.write_bytes(b"trades")
            (baseline / "summary.json").write_text(json.dumps({
                "experiment_id": "EXP-001", "signals_sha256": "s" * 64,
                "git_commit": "b" * 40,
            }), encoding="utf-8")
            output = root / "output"
            fixture_entries = entries()
            with (
                patch.object(exp004, "git_provenance", return_value="a" * 40),
                patch.object(exp004, "sha256_file", side_effect=["s" * 64, "t" * 64, "u" * 64]),
                patch.object(exp004, "read_completed_entries", return_value=fixture_entries),
                patch.object(exp004, "read_signal_rows", return_value=panel()),
            ):
                summary = exp004.run_experiment(
                    signals_path=signal_path, baseline_dir=baseline, result_dir=output,
                )
            self.assertEqual({path.name for path in output.iterdir()}, {
                "summary.json", "entry_features.csv", "feature_quintiles.csv",
                "breadth_analysis.csv", "spy_regime_analysis.csv",
            })
            self.assertEqual(summary["number_of_entries"], 5)
            self.assertEqual(summary["development_period"], ["2016-01-01", "2024-12-31"])
            self.assertIn("feature_definitions", summary)
            self.assertIn("leakage_protections", summary)


if __name__ == "__main__":
    unittest.main()
