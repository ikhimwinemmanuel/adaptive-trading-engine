import unittest
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import scripts.run_exp006_entry_quality as exp006

from trading_engine.backtest.engine import prepare_backtest, run_prepared_backtest
from trading_engine.ml.entry_quality import (
    ENTRY_THRESHOLD, RIDGE_ALPHA, evaluate_success, pooled_regression_metrics,
    return_per_unit_exposure,
    ridge_candidate_decisions, ridge_walk_forward_fit,
)
from trading_engine.ml.walk_forward import (
    baseline_oos_signal_overrides, feature_matrix, gated_signal_overrides,
)
from trading_engine.strategies.ema_baseline import SignalState
from tests.ml.test_walk_forward_ml import dataset, signal_panel

UTC = timezone.utc


class EntryQualityTests(unittest.TestCase):
    @staticmethod
    def success_inputs():
        ridge = {"sharpe": 1.1, "max_drawdown": -.20,
                 "total_return": .20, "exposure": .50}
        ema = {"sharpe": 1.0, "max_drawdown": -.18,
               "total_return": .18, "exposure": .60}
        pooled = {"spearman_correlation": .1}
        ridge_years = {2020: 1.1, 2021: .9, 2022: 1.2, 2023: .8, 2024: .7}
        ema_years = {year: 1.0 for year in range(2020, 2025)}
        return ridge, ema, pooled, ridge_years, ema_years

    def test_fixed_ridge_configuration_and_threshold(self):
        rows, entries = dataset()
        _, _, models = ridge_walk_forward_fit(rows, entries)
        ridge = models[2020].named_steps["model"]
        self.assertEqual(ridge.alpha, 1.0)
        self.assertIs(ridge.fit_intercept, True)
        self.assertEqual(RIDGE_ALPHA, 1.0)
        self.assertEqual(ENTRY_THRESHOLD, 0.0)

    def test_preprocessing_is_fit_only_on_training_fold(self):
        rows, entries = dataset()
        _, _, models = ridge_walk_forward_fit(rows, entries)
        preprocessing = models[2020].named_steps["preprocessing"]
        scaler = preprocessing.named_transformers_["continuous"]
        encoder = preprocessing.named_transformers_["symbol"]
        training = [row for row, entry in zip(rows, entries)
                    if entry.exit_timestamp < datetime(2020, 1, 1, tzinfo=UTC)]
        expected = [sum(values) / len(values) for values in zip(*[
            [float(value) for value in feature_matrix([row])[0][:7]] for row in training
        ])]
        self.assertEqual(scaler.mean_.tolist(), expected)
        self.assertEqual(set(encoder.categories_[0]), {"SPY", "QQQ"})

    def test_future_outcomes_cannot_change_earlier_model_predictions(self):
        rows, entries = dataset()
        _, first, _ = ridge_walk_forward_fit(rows, entries)
        changed = [replace(row, net_trade_return=999, net_pnl=999)
                   if row.calendar_year > 2020 else row for row in rows]
        _, second, _ = ridge_walk_forward_fit(changed, entries)
        self.assertEqual([row for row in first if row.test_year == 2020],
                         [row for row in second if row.test_year == 2020])

    def test_incomplete_boundary_trade_cannot_train(self):
        rows, entries = dataset()
        late = replace(rows[0], entry_id=99, calendar_year=2019,
                       signal_timestamp="2019-12-20T15:00:00+00:00")
        rows.append(late)
        signal = datetime.fromisoformat(late.signal_timestamp)
        entries.append(replace(entries[0], entry_id=99, signal_timestamp=signal,
                               execution_timestamp=signal + timedelta(hours=1),
                               exit_timestamp=datetime(2020, 2, 1, tzinfo=UTC)))
        folds, _, _ = ridge_walk_forward_fit(rows, entries)
        self.assertEqual(folds[0]["train_observations"], 4)

    def test_targets_never_enter_feature_matrix(self):
        rows, _ = dataset()
        row = rows[0]
        changed = replace(row, net_trade_return=-999, net_pnl=-999,
                          profitable=not row.profitable, holding_duration_hours=99999)
        self.assertEqual(feature_matrix([row]), feature_matrix([changed]))

    def test_rejected_regime_cannot_enter_later(self):
        prepared = prepare_backtest(signal_panel([
            SignalState.CASH, SignalState.LONG, SignalState.LONG,
            SignalState.LONG, SignalState.CASH, SignalState.CASH,
        ]))
        transition = prepared.grouped[1][0]
        result = run_prepared_backtest(
            prepared, signal_overrides=gated_signal_overrides(
                prepared, {("SPY", transition): False}))
        self.assertEqual(result.trades, ())

    def test_accepted_entry_keeps_baseline_exit(self):
        prepared = prepare_backtest(signal_panel([
            SignalState.CASH, SignalState.LONG, SignalState.LONG,
            SignalState.CASH, SignalState.CASH,
        ]))
        transition = prepared.grouped[1][0]
        baseline = run_prepared_backtest(
            prepared, signal_overrides=baseline_oos_signal_overrides(prepared))
        accepted = run_prepared_backtest(
            prepared, signal_overrides=gated_signal_overrides(
                prepared, {("SPY", transition): True}))
        self.assertEqual([trade.execution_timestamp for trade in accepted.trades],
                         [trade.execution_timestamp for trade in baseline.trades])

    def test_boundary_long_is_suppressed_identically(self):
        prepared = prepare_backtest(signal_panel([
            SignalState.LONG, SignalState.LONG, SignalState.CASH,
            SignalState.LONG, SignalState.CASH,
        ]))
        transition = prepared.grouped[3][0]
        baseline = run_prepared_backtest(
            prepared, signal_overrides=baseline_oos_signal_overrides(prepared))
        ridge = run_prepared_backtest(
            prepared, signal_overrides=gated_signal_overrides(
                prepared, {("SPY", transition): True}))
        self.assertEqual(baseline.equity_curve[0].cash, 10_000)
        self.assertEqual(ridge.equity_curve[0].cash, 10_000)
        self.assertEqual(baseline.trades[0].signal_timestamp, transition)
        self.assertEqual(ridge.trades[0].signal_timestamp, transition)

    def test_2025_is_rejected(self):
        prepared = prepare_backtest(signal_panel([SignalState.CASH]))
        timestamp, current = prepared.grouped[0]
        bad = replace(prepared, grouped=((timestamp.replace(year=2025), current),))
        with self.assertRaisesRegex(ValueError, "2025"):
            baseline_oos_signal_overrides(bad)

    def test_results_are_deterministic(self):
        rows, entries = dataset()
        first_folds, first_predictions, first_models = ridge_walk_forward_fit(rows, entries)
        second_folds, second_predictions, _ = ridge_walk_forward_fit(rows, entries)
        self.assertEqual(first_folds, second_folds)
        self.assertEqual(first_predictions, second_predictions)
        self.assertEqual(pooled_regression_metrics(first_predictions),
                         pooled_regression_metrics(second_predictions))
        candidates = [row for row in rows if row.calendar_year >= 2020]
        self.assertEqual(ridge_candidate_decisions(candidates, first_models),
                         ridge_candidate_decisions(candidates, first_models))

    def test_numeric_drawdown_tolerance_is_two_percentage_points(self):
        inputs = self.success_inputs()
        result = evaluate_success(*inputs)
        self.assertTrue(result["criteria"]["B_max_drawdown_within_2_percentage_points"])
        worse_ridge = {**inputs[0], "max_drawdown": -.2000001}
        result = evaluate_success(worse_ridge, *inputs[1:])
        self.assertFalse(result["criteria"]["B_max_drawdown_within_2_percentage_points"])

    def test_return_per_exposure_formula_is_exact(self):
        self.assertEqual(return_per_unit_exposure(.12, .40), .12 / .40)
        self.assertIsNone(return_per_unit_exposure(.12, 0))

    def test_yearly_success_requires_two_sharpe_wins(self):
        inputs = list(self.success_inputs())
        result = evaluate_success(*inputs)
        self.assertEqual(result["ridge_yearly_sharpe_wins"], 2)
        self.assertTrue(result["criteria"]["E_sharpe_exceeds_ema_in_at_least_2_years"])
        inputs[3] = {year: (1.1 if year == 2020 else .9) for year in range(2020, 2025)}
        result = evaluate_success(*inputs)
        self.assertFalse(result["criteria"]["E_sharpe_exceeds_ema_in_at_least_2_years"])

    def test_overall_success_requires_all_five_criteria(self):
        inputs = self.success_inputs()
        self.assertTrue(evaluate_success(*inputs)["exp006_success"])
        failed = {**inputs[0], "sharpe": .99}
        result = evaluate_success(failed, *inputs[1:])
        self.assertFalse(result["criteria"]["A_sharpe_exceeds_ema"])
        self.assertFalse(result["exp006_success"])

    def test_exp005_control_reproduction_uses_strict_tolerance(self):
        metrics = {
            "total_return": .1, "cagr": .02, "sharpe": .5, "sortino": .7,
            "max_drawdown": -.1, "completed_trades": 4, "win_rate": .5,
            "exposure": .4, "transaction_costs": 3.0, "final_equity": 11_000.0,
        }
        exp006._assert_exp005_reproduced(metrics, dict(metrics))
        changed = {**metrics, "total_return": metrics["total_return"] + 1e-8}
        with self.assertRaisesRegex(RuntimeError, "total_return"):
            exp006._assert_exp005_reproduced(changed, metrics)


class RunnerSafetyTests(unittest.TestCase):
    def test_dirty_worktree_is_rejected_before_inputs(self):
        with TemporaryDirectory() as directory:
            with patch.object(exp006, "git_provenance", side_effect=RuntimeError("dirty")):
                with self.assertRaisesRegex(RuntimeError, "dirty"):
                    exp006.run_experiment(result_dir=Path(directory) / "output")

    def test_existing_output_is_refused_before_inputs(self):
        with TemporaryDirectory() as directory:
            output = Path(directory) / "output"
            output.mkdir()
            with patch.object(exp006, "git_provenance", return_value="a" * 40):
                with self.assertRaisesRegex(FileExistsError, "refusing to overwrite"):
                    exp006.run_experiment(result_dir=output)


if __name__ == "__main__":
    unittest.main()
