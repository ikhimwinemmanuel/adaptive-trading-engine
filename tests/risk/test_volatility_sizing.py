import unittest
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import scripts.run_exp008_volatility_sizing as exp008

from trading_engine.backtest.engine import BacktestConfig, prepare_backtest, run_prepared_backtest
from trading_engine.backtest.experiment_io import read_signal_rows
from trading_engine.data.alignment import REQUIRED_SYMBOLS
from trading_engine.data.models import OHLCVBar
from trading_engine.features.ema import EMAFeatureRow
from trading_engine.risk.volatility_sizing import (
    LOOKBACK_DAILY_RETURNS, TARGET_ANNUALIZED_VOLATILITY,
    build_volatility_sizing_plan, position_fraction,
)
from trading_engine.strategies.ema_baseline import EMABaselineSignalRow, SignalState

UTC = timezone.utc
START = datetime(2024, 1, 2, 21, tzinfo=UTC)


def panel(days=27, *, execution_open=None, future_multiplier=1.0,
          signal_multiplier=1.0):
    rows = []
    for index in range(days):
        timestamp = START + timedelta(days=index)
        state = SignalState.CASH if index < 22 or index >= 25 else SignalState.LONG
        for symbol in sorted(REQUIRED_SYMBOLS):
            close = 100.0 * (1.025 if index % 2 else .975) ** index
            if index == 22:
                close *= signal_multiplier
            if index > 22:
                close *= future_multiplier
            open_price = execution_open if index == 23 and execution_open else close
            rows.append(EMABaselineSignalRow(
                EMAFeatureRow(OHLCVBar(symbol, timestamp, open_price,
                                      max(open_price, close), min(open_price, close),
                                      close, 1_000), 101, 100), state,
            ))
    return rows


class VolatilitySizingTests(unittest.TestCase):
    def test_fixed_rule_constants_are_unchanged(self):
        self.assertEqual(LOOKBACK_DAILY_RETURNS, 20)
        self.assertEqual(TARGET_ANNUALIZED_VOLATILITY, .15)

    def test_insufficient_history_uses_full_allocation(self):
        self.assertEqual(position_fraction([.01] * 19), (1.0, None))

    def test_zero_volatility_uses_full_allocation(self):
        fraction, annualized = position_fraction([0.0] * 20)
        self.assertEqual(fraction, 1.0)
        self.assertEqual(annualized, 0.0)

    def test_very_low_volatility_is_capped_at_full_allocation(self):
        fraction, annualized = position_fraction([.001, -.001] * 10)
        self.assertEqual(fraction, 1.0)
        self.assertGreater(annualized, 0.0)

    def test_high_volatility_produces_strictly_fractional_allocation(self):
        returns = [-.02, .02] * 10
        fraction, annualized = position_fraction(returns)
        self.assertAlmostEqual(fraction, .15 / annualized)
        self.assertGreater(fraction, 0.0)
        self.assertLess(fraction, 1.0)

    def test_position_fraction_always_respects_no_leverage_bounds(self):
        cases = ([], [.01] * 19, [.01] * 20, [.001, -.001] * 10,
                 [-.02, .02] * 10, [-1.0, 1.0] * 10)
        for returns in cases:
            fraction, _ = position_fraction(list(returns))
            self.assertGreater(fraction, 0.0)
            self.assertLessEqual(fraction, 1.0)

    def test_only_completed_sessions_feed_signal_day_volatility(self):
        prepared = prepare_backtest(panel(signal_multiplier=100.0))
        position = build_volatility_sizing_plan(prepared).positions[0]
        completed_closes = [float(prepared.grouped[i][1]["SPY"].feature.bar.close)
                            for i in range(22)]
        completed_returns = [completed_closes[i] / completed_closes[i - 1] - 1.0
                             for i in range(1, len(completed_closes))]
        expected_fraction, expected_volatility = position_fraction(completed_returns)
        self.assertAlmostEqual(position.annualized_volatility, expected_volatility)
        self.assertAlmostEqual(position.position_fraction, expected_fraction)

    def test_features_are_causal_and_execution_open_independent(self):
        original = build_volatility_sizing_plan(prepare_backtest(panel()))
        changed_future = build_volatility_sizing_plan(
            prepare_backtest(panel(future_multiplier=9.0)))
        changed_open = build_volatility_sizing_plan(
            prepare_backtest(panel(execution_open=999.0)))
        changed_signal_close = build_volatility_sizing_plan(
            prepare_backtest(panel(signal_multiplier=7.0)))
        self.assertEqual(original.positions[0], changed_future.positions[0])
        self.assertEqual(original.positions, changed_open.positions)
        self.assertEqual(original.positions, changed_signal_close.positions)

    def test_deterministic_and_rejects_2025(self):
        prepared = prepare_backtest(panel())
        self.assertEqual(build_volatility_sizing_plan(prepared),
                         build_volatility_sizing_plan(prepared))
        timestamp, current = prepared.grouped[0]
        bad = replace(prepared, grouped=((timestamp.replace(year=2025), current),))
        with self.assertRaisesRegex(ValueError, "2025"):
            build_volatility_sizing_plan(bad)

    def test_every_regime_is_traded_and_fraction_is_frozen(self):
        prepared = prepare_backtest(panel())
        plan = build_volatility_sizing_plan(prepared)
        config = BacktestConfig(10_000, 0, 0, 0)
        baseline = run_prepared_backtest(prepared, config)
        sized = run_prepared_backtest(prepared, config,
                                      entry_fractions=plan.entry_fractions)
        self.assertEqual(baseline.portfolio_statistics["completed_trades"],
                         sized.portfolio_statistics["completed_trades"])
        self.assertEqual(len([t for t in baseline.trades if t.side.value == "BUY"]),
                         len([t for t in sized.trades if t.side.value == "BUY"]))
        fraction = plan.positions[0].position_fraction
        buy, sell = [t for t in sized.trades if t.symbol == "SPY"]
        self.assertAlmostEqual(buy.gross_notional, 2_500 * fraction)
        self.assertEqual(buy.shares, sell.shares)
        self.assertTrue(all(p.cash >= -1e-10 for p in sized.equity_curve))

    def test_partial_position_exit_preserves_uninvested_cash(self):
        prepared = prepare_backtest(panel())
        result = run_prepared_backtest(
            prepared, BacktestConfig(10_000, 0, 0, 0),
            entry_fractions={(symbol, 22): .5 for symbol in REQUIRED_SYMBOLS})
        final = result.equity_curve[-1]
        self.assertGreater(final.cash, 0)
        self.assertAlmostEqual(final.equity, final.cash)

    def test_one_bar_delay_is_explicit_and_causal(self):
        prepared = prepare_backtest(panel())
        plan = build_volatility_sizing_plan(prepared, additional_signal_bar_delay=True)
        result = run_prepared_backtest(
            prepared, BacktestConfig(10_000, 0, 0, 0),
            signal_overrides=plan.signal_overrides,
            entry_fractions=plan.entry_fractions)
        buy = next(t for t in result.trades if t.side.value == "BUY")
        self.assertEqual(buy.signal_timestamp, prepared.grouped[23][0])
        self.assertEqual(buy.execution_timestamp, prepared.grouped[24][0])

    def test_success_requires_all_six_criteria(self):
        baseline = {"sharpe": 1, "max_drawdown": -.2,
                    "return_per_unit_exposure": .1}
        sized = {"sharpe": 1.1, "max_drawdown": -.19,
                 "return_per_unit_exposure": .2}
        matched = {"sharpe": .9}
        criteria, success = exp008._evaluate_success(
            baseline, sized, matched, {"2016-2019": .1, "2020-2024": .1}, .01)
        self.assertTrue(success); self.assertTrue(all(criteria.values()))
        _, failed = exp008._evaluate_success(
            baseline, sized, matched, {"2016-2019": .1, "2020-2024": .1}, -.01)
        self.assertFalse(failed)


class RunnerSafetyTests(unittest.TestCase):
    def test_dirty_worktree_is_rejected_before_inputs(self):
        with TemporaryDirectory() as directory:
            with patch.object(exp008, "git_provenance", side_effect=RuntimeError("dirty")):
                with self.assertRaisesRegex(RuntimeError, "dirty"):
                    exp008.run_experiment(result_dir=Path(directory) / "output")

    def test_existing_output_is_refused_before_inputs(self):
        with TemporaryDirectory() as directory:
            output = Path(directory) / "output"; output.mkdir()
            with patch.object(exp008, "git_provenance", return_value="a" * 40):
                with self.assertRaisesRegex(FileExistsError, "refusing to overwrite"):
                    exp008.run_experiment(result_dir=output)


class EXP001BackwardCompatibilityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(__file__).resolve().parents[2]
        rows = read_signal_rows(root / "data" / "processed" /
                                "phase1_signals_hourly.csv")
        cls.prepared = prepare_backtest(rows)
        cls.config = BacktestConfig(
            initial_capital=10_000, spread_bps_per_side=2,
            slippage_bps_per_side=0, commission_per_order=0)

    def test_published_exp001_metrics_reproduce_within_1e_12(self):
        result = run_prepared_backtest(self.prepared, self.config)
        stats = result.portfolio_statistics
        expected = {
            "total_after_cost_return": 1.237160683699746,
            "cagr": 0.09368241124846466,
            "sharpe_ratio": 0.9016037715928751,
            "sortino_ratio": 1.277994347986555,
            "maximum_drawdown": -0.18036380035692623,
            "total_transaction_costs": 481.1457360513397,
        }
        for key, value in expected.items():
            self.assertAlmostEqual(stats[key], value, delta=1e-12, msg=key)
        self.assertEqual(stats["completed_trades"], 323)
        self.assertAlmostEqual(result.equity_curve[-1].equity,
                               22371.60683699746, delta=1e-12)

    def test_default_and_explicit_full_allocation_are_identical(self):
        default = run_prepared_backtest(self.prepared, self.config)
        explicit_full = run_prepared_backtest(
            self.prepared, self.config, entry_fractions={})
        self.assertEqual(default, explicit_full)


if __name__ == "__main__": unittest.main()
