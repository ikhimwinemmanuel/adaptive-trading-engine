import json
import unittest
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import scripts.run_exp009_risk_budgeting as exp009_script

from trading_engine.backtest.engine import BacktestConfig, prepare_backtest, run_prepared_backtest
from trading_engine.backtest.experiment_io import read_signal_rows
from trading_engine.data.alignment import REQUIRED_SYMBOLS
from trading_engine.data.models import OHLCVBar
from trading_engine.features.ema import EMAFeatureRow
from trading_engine.risk.risk_budgeting import build_risk_budget_plan, run_risk_budget_backtest
from trading_engine.risk.volatility_sizing import build_volatility_sizing_plan
from trading_engine.strategies.ema_baseline import EMABaselineSignalRow, SignalState

UTC = timezone.utc
START = datetime(2024, 1, 2, 21, tzinfo=UTC)


def panel(*, future_scale=1.0, execution_open=None):
    rows = []
    for index in range(28):
        timestamp = START + timedelta(days=index)
        states = {symbol: SignalState.CASH for symbol in REQUIRED_SYMBOLS}
        if 22 <= index < 26: states["SPY"] = SignalState.LONG
        if 23 <= index < 25: states["QQQ"] = SignalState.LONG
        for offset, symbol in enumerate(sorted(REQUIRED_SYMBOLS)):
            close = (100 + offset * 5) * (1 + (.01 + offset * .002) * (-1) ** index)
            if index > 23: close *= future_scale
            open_price = execution_open if index == 24 and execution_open else close
            rows.append(EMABaselineSignalRow(
                EMAFeatureRow(OHLCVBar(symbol, timestamp, open_price,
                    max(open_price, close), min(open_price, close), close, 1_000), 101, 100),
                states[symbol]))
    return rows


class RiskBudgetPlanTests(unittest.TestCase):
    def test_one_symbol_has_exactly_25_percent_budget(self):
        plan = build_risk_budget_plan(prepare_backtest(panel()))
        first = plan.allocations[0]
        self.assertEqual(first.active_symbols, ("SPY",))
        self.assertEqual(first.aggregate_exposure_budget, .25)
        self.assertEqual(first.target_weights["SPY"], .25)

    def test_weights_sum_to_active_count_times_25_percent(self):
        plan = build_risk_budget_plan(prepare_backtest(panel()))
        for allocation in plan.allocations:
            self.assertAlmostEqual(sum(allocation.target_weights.values()),
                                   allocation.aggregate_exposure_budget)
            self.assertEqual(allocation.aggregate_exposure_budget,
                             len(allocation.active_symbols) * .25)
            self.assertTrue(all(weight >= 0 for weight in allocation.target_weights.values()))

    def test_warmup_uses_equal_weights_without_filtering_entries(self):
        rows = panel()
        for index, row in enumerate(rows):
            if (row.feature.bar.timestamp == START + timedelta(days=1)
                    and row.feature.bar.symbol in ("SPY", "QQQ")):
                rows[index] = replace(row, signal=SignalState.LONG)
        prepared = prepare_backtest(rows)
        plan = build_risk_budget_plan(prepared)
        two_active = plan.allocations[0]
        self.assertEqual(two_active.active_symbols, ("QQQ", "SPY"))
        self.assertEqual(two_active.target_weights["QQQ"], .25)
        self.assertEqual(two_active.target_weights["SPY"], .25)

    def test_rebalances_only_when_active_set_changes(self):
        plan = build_risk_budget_plan(prepare_backtest(panel()))
        self.assertEqual([a.signal_bar_index for a in plan.allocations], [22, 23, 25, 26])
        self.assertEqual(plan.completed_ema_regimes, 2)

    def test_future_and_execution_prices_cannot_change_weights(self):
        original = build_risk_budget_plan(prepare_backtest(panel()))
        future = build_risk_budget_plan(prepare_backtest(panel(future_scale=8)))
        execution = build_risk_budget_plan(prepare_backtest(panel(execution_open=999)))
        self.assertEqual(original.allocations[:2], future.allocations[:2])
        self.assertEqual(original.allocations, execution.allocations)

    def test_current_signal_session_is_excluded(self):
        first = build_risk_budget_plan(prepare_backtest(panel())).allocations[0]
        changed = panel()
        for i, row in enumerate(changed):
            if row.feature.bar.timestamp == START + timedelta(days=22):
                bar = replace(row.feature.bar, close=row.feature.bar.close * 20,
                              high=row.feature.bar.close * 20)
                changed[i] = replace(row, feature=replace(row.feature, bar=bar))
        second = build_risk_budget_plan(prepare_backtest(changed)).allocations[0]
        self.assertEqual(first, second)

    def test_deterministic_and_2025_rejected(self):
        prepared = prepare_backtest(panel())
        self.assertEqual(build_risk_budget_plan(prepared), build_risk_budget_plan(prepared))
        timestamp, current = prepared.grouped[0]
        bad = replace(prepared, grouped=((timestamp.replace(year=2025), current),))
        with self.assertRaisesRegex(ValueError, "2025"):
            build_risk_budget_plan(bad)


class RiskBudgetExecutionTests(unittest.TestCase):
    def test_no_leverage_shorting_or_negative_cash(self):
        prepared = prepare_backtest(panel())
        result = run_risk_budget_backtest(
            prepared, build_risk_budget_plan(prepared), BacktestConfig(10_000, 2, 0, 0))
        self.assertTrue(all(point.cash >= 0 for point in result.equity_curve))
        self.assertTrue(all(point.aggregate_exposure <= 1 + 1e-12
                            for point in result.equity_curve))
        self.assertTrue(all(trade.shares > 0 for trade in result.trades))

    def test_partial_buys_and_sells_pay_transaction_costs(self):
        prepared = prepare_backtest(panel())
        result = run_risk_budget_backtest(
            prepared, build_risk_budget_plan(prepared), BacktestConfig(10_000, 5, 0, 0))
        self.assertTrue(any(t.side.value == "BUY" for t in result.trades))
        self.assertTrue(any(t.side.value == "SELL" for t in result.trades))
        self.assertTrue(all(t.transaction_cost > 0 for t in result.trades))
        expected = sum(t.shares * abs(t.execution_price - t.open_price)
                       for t in result.trades)
        self.assertAlmostEqual(result.portfolio_statistics["total_transaction_costs"], expected)

    def test_one_additional_signal_bar_delay(self):
        prepared = prepare_backtest(panel())
        plan = build_risk_budget_plan(prepared, additional_signal_bar_delay=True)
        self.assertEqual(plan.allocations[0].signal_bar_index, 23)
        result = run_risk_budget_backtest(prepared, plan, BacktestConfig(10_000, 0, 0, 0))
        self.assertEqual(result.trades[0].signal_timestamp, prepared.grouped[23][0])
        self.assertEqual(result.trades[0].execution_timestamp, prepared.grouped[24][0])


class PublishedBackwardCompatibilityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(__file__).resolve().parents[2]
        cls.root = root
        cls.prepared = prepare_backtest(read_signal_rows(
            root / "data" / "processed" / "phase1_signals_hourly.csv"))
        cls.config = BacktestConfig(10_000, 2, 0, 0)

    def test_exp001_remains_exact(self):
        result = run_prepared_backtest(self.prepared, self.config)
        stats = result.portfolio_statistics
        expected = {"total_after_cost_return": 1.237160683699746,
                    "cagr": .09368241124846466,
                    "sharpe_ratio": .9016037715928751,
                    "sortino_ratio": 1.277994347986555,
                    "maximum_drawdown": -.18036380035692623,
                    "total_transaction_costs": 481.1457360513397}
        for key, value in expected.items(): self.assertAlmostEqual(stats[key], value, delta=1e-12)
        self.assertEqual(stats["completed_trades"], 323)
        self.assertAlmostEqual(result.equity_curve[-1].equity, 22371.60683699746, delta=1e-12)

    def test_exp008_remains_exact(self):
        published = json.loads((self.root / "results" / "EXP-008-volatility-sizing" /
                                "summary.json").read_text(encoding="utf-8"))
        plan = build_volatility_sizing_plan(self.prepared)
        result = run_prepared_backtest(self.prepared, self.config,
                                       entry_fractions=plan.entry_fractions)
        actual = result.portfolio_statistics
        expected = published["volatility_sized_metrics"]
        mapping = {"total_return": "total_after_cost_return", "cagr": "cagr",
                   "sharpe": "sharpe_ratio", "sortino": "sortino_ratio",
                   "max_drawdown": "maximum_drawdown", "completed_trades": "completed_trades",
                   "exposure": "time_in_market", "turnover": "turnover",
                   "transaction_costs": "total_transaction_costs"}
        for published_key, actual_key in mapping.items():
            if published_key == "completed_trades":
                self.assertEqual(actual[actual_key], expected[published_key])
            else:
                self.assertAlmostEqual(actual[actual_key], expected[published_key], delta=1e-12)
        self.assertAlmostEqual(result.equity_curve[-1].equity,
                               expected["final_equity"], delta=1e-12)


class SuccessAndRunnerSafetyTests(unittest.TestCase):
    def test_success_requires_all_seven_criteria(self):
        baseline = {"sharpe": 1.0, "max_drawdown": -.2}
        exp008 = {"sharpe": 1.1, "return_per_unit_exposure": .2}
        exp009 = {"sharpe": 1.2, "max_drawdown": -.15,
                  "return_per_unit_exposure": .3}
        criteria, success = exp009_script._evaluate_success(
            baseline, exp008, exp009, {"sharpe": .9},
            {"2016-2019": .1, "2020-2024": .1}, .01)
        self.assertTrue(success); self.assertEqual(len(criteria), 7)
        _, failed = exp009_script._evaluate_success(
            baseline, exp008, exp009, {"sharpe": .9},
            {"2016-2019": .1, "2020-2024": .1}, -.01)
        self.assertFalse(failed)

    def test_dirty_worktree_is_rejected_before_inputs(self):
        with TemporaryDirectory() as directory:
            with patch.object(exp009_script, "git_provenance", side_effect=RuntimeError("dirty")):
                with self.assertRaisesRegex(RuntimeError, "dirty"):
                    exp009_script.run_experiment(result_dir=Path(directory) / "output")

    def test_existing_output_is_refused_before_inputs(self):
        with TemporaryDirectory() as directory:
            output = Path(directory) / "output"; output.mkdir()
            with patch.object(exp009_script, "git_provenance", return_value="a" * 40):
                with self.assertRaisesRegex(FileExistsError, "refusing to overwrite"):
                    exp009_script.run_experiment(result_dir=output)


if __name__ == "__main__": unittest.main()
