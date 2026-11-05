import unittest
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import scripts.run_exp005_walk_forward_ml as exp005
from trading_engine.analysis.regime_features import CompletedEntry, EntryObservation
from trading_engine.backtest.engine import BacktestConfig, prepare_backtest, run_prepared_backtest
from trading_engine.data.alignment import REQUIRED_SYMBOLS
from trading_engine.data.models import OHLCVBar
from trading_engine.features.ema import EMAFeatureRow
from trading_engine.ml.walk_forward import (
    THRESHOLD, baseline_oos_signal_overrides, feature_matrix, gated_signal_overrides, pooled_metrics,
    walk_forward_fit,
)
from trading_engine.strategies.ema_baseline import EMABaselineSignalRow, SignalState

UTC = timezone.utc


def observation(entry_id, year, profitable, symbol="SPY", value=0.1):
    return EntryObservation(
        entry_id, symbol, f"{year}-06-01T15:00:00+00:00", year,
        value, value * 2, value * 3, value * 4, abs(value) + .01,
        abs(value) + .02, .5, True, profitable,
        .02 if profitable else -.01, 20 if profitable else -10,
        24 * (30 if profitable else 2), profitable,
    )


def dataset():
    observations, entries = [], []
    specs = [(2017, True, "SPY"), (2017, False, "QQQ"),
             (2018, True, "SPY"), (2019, False, "QQQ")]
    for year in range(2020, 2025):
        specs.extend([(year, True, "IWM"), (year, False, "DIA")])
    for entry_id, (year, profitable, symbol) in enumerate(specs, 1):
        row = observation(entry_id, year, profitable, symbol, entry_id / 100)
        signal = datetime.fromisoformat(row.signal_timestamp)
        observations.append(row)
        entries.append(CompletedEntry(entry_id, symbol, signal, signal + timedelta(hours=1),
                                      signal + timedelta(days=2), 2_500, row.net_pnl))
    return observations, entries


def signal_panel(states):
    start = datetime(2024, 1, 2, 15, tzinfo=UTC)
    rows = []
    for index, state in enumerate(states):
        for symbol in sorted(REQUIRED_SYMBOLS):
            price = 100 + index
            rows.append(EMABaselineSignalRow(
                EMAFeatureRow(OHLCVBar(symbol, start + timedelta(hours=index),
                                      price, price, price, price, 1_000), 101, 100),
                state if symbol == "SPY" else SignalState.CASH,
            ))
    return rows


class WalkForwardTests(unittest.TestCase):
    def test_scaler_is_fit_only_on_training_fold(self):
        rows, entries = dataset()
        _, _, models = walk_forward_fit(rows, entries)
        scaler = models[2020].named_steps["preprocessing"].named_transformers_["continuous"]
        training = [row for row, entry in zip(rows, entries)
                    if entry.exit_timestamp < datetime(2020, 1, 1, tzinfo=UTC)]
        expected = [sum(values) / len(values) for values in zip(*[
            [float(value) for value in feature_matrix([row])[0][:7]] for row in training
        ])]
        self.assertEqual(scaler.mean_.tolist(), expected)

    def test_encoder_is_fit_only_on_training_fold(self):
        rows, entries = dataset()
        _, _, models = walk_forward_fit(rows, entries)
        encoder = models[2020].named_steps["preprocessing"].named_transformers_["symbol"]
        self.assertEqual(set(encoder.categories_[0]), {"SPY", "QQQ"})
        self.assertNotIn("IWM", encoder.categories_[0])

    def test_future_year_observations_cannot_change_earlier_predictions(self):
        rows, entries = dataset()
        _, first, _ = walk_forward_fit(rows, entries)
        changed = [replace(row, ema_separation=999) if row.calendar_year > 2020 else row
                   for row in rows]
        _, second, _ = walk_forward_fit(changed, entries)
        self.assertEqual([row for row in first if row.test_year == 2020],
                         [row for row in second if row.test_year == 2020])

    def test_incomplete_trade_at_boundary_is_excluded_from_training(self):
        rows, entries = dataset()
        late = observation(99, 2019, True, "SPY", .9)
        rows.append(late)
        signal = datetime.fromisoformat(late.signal_timestamp)
        entries.append(CompletedEntry(99, "SPY", signal, signal + timedelta(hours=1),
                                      datetime(2020, 2, 1, tzinfo=UTC), 2_500, 20))
        folds, _, _ = walk_forward_fit(rows, entries)
        self.assertEqual(folds[0]["train_observations"], 4)

    def test_post_entry_outcome_cannot_change_prediction_features(self):
        rows, entries = dataset()
        _, _, models = walk_forward_fit(rows, entries)
        test = next(row for row in rows if row.calendar_year == 2020)
        changed = replace(test, profitable=not test.profitable, net_pnl=-test.net_pnl,
                          net_trade_return=-test.net_trade_return,
                          holding_duration_hours=9999)
        first = models[2020].predict_proba(feature_matrix([test]))
        second = models[2020].predict_proba(feature_matrix([changed]))
        self.assertEqual(first.tolist(), second.tolist())

    def test_rejected_entry_is_not_reconsidered_in_same_regime(self):
        prepared = prepare_backtest(signal_panel([
            SignalState.CASH, SignalState.LONG, SignalState.LONG,
            SignalState.LONG, SignalState.CASH, SignalState.CASH,
        ]))
        timestamp = prepared.grouped[1][0]
        overrides = gated_signal_overrides(prepared, {("SPY", timestamp): False})
        result = run_prepared_backtest(prepared, BacktestConfig(
            spread_bps_per_side=0, slippage_bps_per_side=0))
        filtered = run_prepared_backtest(prepared, BacktestConfig(
            spread_bps_per_side=0, slippage_bps_per_side=0), signal_overrides=overrides)
        self.assertEqual(len(result.trades), 2)
        self.assertEqual(filtered.trades, ())

    def test_accepted_entry_retains_baseline_exit_timing(self):
        prepared = prepare_backtest(signal_panel([
            SignalState.CASH, SignalState.LONG, SignalState.LONG,
            SignalState.CASH, SignalState.CASH,
        ]))
        timestamp = prepared.grouped[1][0]
        baseline = run_prepared_backtest(prepared)
        filtered = run_prepared_backtest(
            prepared, signal_overrides=gated_signal_overrides(
                prepared, {("SPY", timestamp): True}))
        self.assertEqual([trade.execution_timestamp for trade in filtered.trades],
                         [trade.execution_timestamp for trade in baseline.trades])

    def test_pre_oos_long_regime_is_suppressed_for_both_strategies(self):
        prepared = prepare_backtest(signal_panel([
            SignalState.LONG, SignalState.LONG, SignalState.CASH,
            SignalState.LONG, SignalState.LONG, SignalState.CASH,
        ]))
        fresh_entry = prepared.grouped[3][0]
        baseline = run_prepared_backtest(
            prepared, signal_overrides=baseline_oos_signal_overrides(prepared))
        filtered = run_prepared_backtest(
            prepared, signal_overrides=gated_signal_overrides(
                prepared, {("SPY", fresh_entry): True}))
        self.assertEqual(baseline.equity_curve[0].cash, 10_000)
        self.assertEqual(filtered.equity_curve[0].cash, 10_000)
        self.assertEqual(baseline.equity_curve[0].equity, filtered.equity_curve[0].equity)
        self.assertEqual(baseline.trades[0].signal_timestamp, fresh_entry)
        self.assertEqual(filtered.trades[0].signal_timestamp, fresh_entry)
        self.assertEqual(baseline.trades[0].execution_timestamp, prepared.grouped[4][0])

    def test_pre_oos_prices_and_pnl_cannot_enter_oos_metrics(self):
        rows = signal_panel([
            SignalState.LONG, SignalState.LONG, SignalState.CASH,
            SignalState.CASH,
        ])
        prepared = prepare_backtest(rows)
        result = run_prepared_backtest(
            prepared, signal_overrides=baseline_oos_signal_overrides(prepared))
        self.assertEqual(result.trades, ())
        self.assertTrue(all(point.equity == 10_000 for point in result.equity_curve))

    def test_test_year_outcomes_are_not_used_in_model_fitting(self):
        rows, entries = dataset()
        _, first, _ = walk_forward_fit(rows, entries)
        changed = [replace(row, profitable=not row.profitable)
                   if row.calendar_year == 2020 else row for row in rows]
        _, second, _ = walk_forward_fit(changed, entries)
        self.assertEqual([row.probability for row in first if row.test_year == 2020],
                         [row.probability for row in second if row.test_year == 2020])

    def test_results_are_deterministic_and_threshold_is_frozen(self):
        rows, entries = dataset()
        first = walk_forward_fit(rows, entries)[:2]
        second = walk_forward_fit(rows, entries)[:2]
        self.assertEqual(first, second)
        self.assertEqual(THRESHOLD, .50)
        self.assertEqual(pooled_metrics(first[1]), pooled_metrics(second[1]))

    def test_2025_timestamp_is_rejected(self):
        prepared = prepare_backtest(signal_panel([SignalState.CASH]))
        timestamp, current = prepared.grouped[0]
        bad = replace(prepared, grouped=((timestamp.replace(year=2025), current),))
        with self.assertRaisesRegex(ValueError, "2025"):
            gated_signal_overrides(bad, {})


class RunnerSafetyTests(unittest.TestCase):
    def test_dirty_worktree_is_rejected_before_inputs(self):
        with TemporaryDirectory() as directory:
            with patch.object(exp005, "git_provenance", side_effect=RuntimeError("dirty")):
                with self.assertRaisesRegex(RuntimeError, "dirty"):
                    exp005.run_experiment(result_dir=Path(directory) / "output")

    def test_existing_output_is_refused(self):
        with TemporaryDirectory() as directory:
            output = Path(directory) / "output"; output.mkdir()
            with patch.object(exp005, "git_provenance", return_value="a" * 40):
                with self.assertRaisesRegex(FileExistsError, "refusing to overwrite"):
                    exp005.run_experiment(result_dir=output)


if __name__ == "__main__": unittest.main()
