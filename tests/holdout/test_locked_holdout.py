import csv
import inspect
import json
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import scripts.run_locked_holdout as holdout
import scripts.build_locked_holdout_dataset as holdout_builder

from trading_engine.backtest.engine import BacktestConfig, PreparedBacktest, prepare_backtest, run_prepared_backtest
from trading_engine.backtest.experiment_io import SIGNAL_FIELDS, read_signal_rows
from trading_engine.backtest.experiment_io import sha256_file
from trading_engine.data.alignment import REQUIRED_SYMBOLS
from trading_engine.data.models import OHLCVBar
from trading_engine.features.ema import EMAFeatureRow
from trading_engine.risk.volatility_sizing import build_volatility_sizing_plan
from trading_engine.strategies.ema_baseline import EMABaselineSignalRow, SignalState

UTC = timezone.utc
ROOT = Path(__file__).resolve().parents[2]


def prepared_panel(states, start=datetime(2025, 1, 2, 15, tzinfo=UTC)):
    grouped = []
    for index, state in enumerate(states):
        timestamp = start + timedelta(hours=index)
        current = {}
        for symbol in REQUIRED_SYMBOLS:
            price = 100 + index
            current[symbol] = EMABaselineSignalRow(
                EMAFeatureRow(OHLCVBar(symbol, timestamp, price, price, price,
                                      price, 1_000), 101, 100), state)
        grouped.append((timestamp, current))
    return PreparedBacktest(tuple(grouped))


def volatility_warmup():
    grouped = []
    for index in range(21):
        timestamp = datetime(2024, 12, 1, 20, tzinfo=UTC) + timedelta(days=index)
        current = {}
        for symbol in REQUIRED_SYMBOLS:
            price = 100 * (1.04 if index % 2 else .96) ** index
            current[symbol] = EMABaselineSignalRow(
                EMAFeatureRow(OHLCVBar(symbol, timestamp, price, price, price,
                                      price, 1_000), 101, 100), SignalState.CASH)
        grouped.append((timestamp, current))
    return PreparedBacktest(tuple(grouped))


def write_signal_csv(path, timestamp):
    with path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=SIGNAL_FIELDS, lineterminator="\n")
        writer.writeheader()
        for symbol in sorted(REQUIRED_SYMBOLS):
            writer.writerow({"symbol": symbol, "timestamp": timestamp.isoformat(),
                             "open": 100, "high": 100, "low": 100, "close": 100,
                             "volume": 1000, "ema_20": 101, "ema_100": 100,
                             "signal": "LONG"})


class FrozenConfigurationTests(unittest.TestCase):
    def test_v1_and_v1_1_have_immutable_distinct_checksums(self):
        v1 = ROOT / "config" / "frozen_system_v1.json"
        v1_1 = ROOT / "config" / "frozen_system_v1_1.json"
        self.assertEqual(sha256_file(v1),
                         "3b7fad5f23fbf2cfb6871e00899f276684964cf13c7590c6d40cb2e0953d9b6c")
        self.assertEqual(sha256_file(v1_1),
                         "cc76796eff5f31d2d934e30becf7395dc24fd9383dad6f0669272f3422944cd7")
        self.assertEqual(holdout.CONFIG, v1_1)

    def test_original_v1_is_rejected_for_holdout001(self):
        with self.assertRaisesRegex(ValueError, "checksum"):
            holdout._validate_frozen_config(
                ROOT / "config" / "frozen_system_v1.json")

    def test_builder_and_runner_default_exclusively_to_v1_1(self):
        self.assertEqual(holdout.CONFIG.name, "frozen_system_v1_1.json")
        source = inspect.getsource(holdout_builder.main)
        self.assertIn('"frozen_system_v1_1.json"', source)
        self.assertNotIn('"frozen_system_v1.json"', source)

    def test_frozen_config_is_exact_exp008_configuration(self):
        config, digest = holdout._validate_frozen_config(holdout.CONFIG)
        self.assertEqual(digest, holdout.FROZEN_CONFIG_SHA256)
        self.assertEqual(config["strategy_version"], "system-freeze-v1.1")
        self.assertEqual(config["ema_periods"], {"fast": 20, "slow": 100})
        self.assertEqual(config["sizing_rule"]["lookback_completed_session_returns"], 20)
        self.assertEqual(config["sizing_rule"]["target_annual_volatility"], .15)
        self.assertEqual(config["sizing_rule"]["formula"],
                         "min(1.0, 0.15 / annualized_realized_volatility)")
        self.assertTrue(config["sizing_rule"]["freeze_at_entry"])

    def test_exp001_configuration_is_unchanged(self):
        config, _ = holdout._validate_frozen_config(holdout.CONFIG)
        self.assertEqual(config["capital"]["initial"], 10_000)
        self.assertEqual(config["capital"]["sleeve_fraction"], .25)
        self.assertEqual(config["costs"]["combined_friction_bps_per_side"], 2)
        self.assertEqual(config["costs"]["commission"], 0)

    def test_any_config_modification_is_detected(self):
        with TemporaryDirectory() as directory:
            changed = Path(directory) / "frozen.json"
            data = json.loads(holdout.CONFIG.read_text(encoding="utf-8"))
            data["sizing_rule"]["target_annual_volatility"] = .16
            changed.write_text(json.dumps(data), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "checksum"):
                holdout._validate_frozen_config(changed)

    def test_runner_contains_no_tuning_hook(self):
        signature = inspect.signature(holdout.run_holdout)
        self.assertEqual(tuple(signature.parameters),
                         ("dataset_path", "warmup_path", "metadata_path",
                          "config_path", "result_dir"))
        source = inspect.getsource(holdout.run_holdout).lower()
        for forbidden in ("optimize", "parameter_search", "threshold_search",
                          "model_selection", "risk_budget"):
            self.assertNotIn(forbidden, source)


class HoldoutBoundaryTests(unittest.TestCase):
    def test_2024_data_is_rejected(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "signals.csv"
            write_signal_csv(path, datetime(2024, 12, 31, 20, tzinfo=UTC))
            with self.assertRaisesRegex(ValueError, "before 2025"):
                holdout._read_holdout_rows(path)

    def test_after_2026_09_30_is_rejected(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "signals.csv"
            write_signal_csv(path, datetime(2026, 10, 1, tzinfo=UTC))
            with self.assertRaisesRegex(ValueError, "after 2026"):
                holdout._read_holdout_rows(path)

    def test_inherited_long_is_suppressed_until_fresh_transition(self):
        prepared = prepared_panel([SignalState.LONG, SignalState.LONG,
                                   SignalState.CASH, SignalState.LONG,
                                   SignalState.LONG])
        overrides = holdout.holdout_signal_overrides(prepared)
        self.assertNotIn(("SPY", 0), overrides)
        self.assertNotIn(("SPY", 1), overrides)
        self.assertEqual(overrides[("SPY", 3)], SignalState.LONG)
        result = run_prepared_backtest(
            prepared, BacktestConfig(10_000, 0, 0, 0), signal_overrides=overrides)
        self.assertEqual(result.trades[0].signal_timestamp, prepared.grouped[3][0])
        self.assertEqual(result.trades[0].execution_timestamp, prepared.grouped[4][0])

    def test_primary_and_baseline_start_with_identical_fresh_cash(self):
        prepared = prepared_panel([SignalState.LONG, SignalState.CASH,
                                   SignalState.LONG, SignalState.LONG])
        overrides = holdout.holdout_signal_overrides(prepared)
        config = BacktestConfig(10_000, 0, 0, 0)
        baseline = run_prepared_backtest(prepared, config, signal_overrides=overrides)
        sizing = build_volatility_sizing_plan(prepared, observation_end=holdout.END_EXCLUSIVE)
        primary = run_prepared_backtest(prepared, config, signal_overrides=overrides,
                                        entry_fractions=sizing.entry_fractions)
        self.assertEqual(baseline.equity_curve[0].cash, 10_000)
        self.assertEqual(primary.equity_curve[0].cash, 10_000)
        self.assertEqual(baseline.equity_curve[0], primary.equity_curve[0])

    def test_early_2025_sizing_uses_completed_2024_sessions(self):
        prepared = prepared_panel([SignalState.LONG, SignalState.LONG])
        with_context = build_volatility_sizing_plan(
            prepared, observation_end=holdout.END_EXCLUSIVE,
            warmup=volatility_warmup())
        without_context = build_volatility_sizing_plan(
            prepared, observation_end=holdout.END_EXCLUSIVE)
        self.assertIsNotNone(with_context.positions[0].annualized_volatility)
        self.assertLess(with_context.positions[0].position_fraction, 1.0)
        self.assertEqual(without_context.positions[0].position_fraction, 1.0)

    def test_warmup_cannot_enter_holdout_trades_equity_or_pnl(self):
        prepared = prepared_panel([SignalState.CASH, SignalState.LONG,
                                   SignalState.LONG])
        sizing = build_volatility_sizing_plan(
            prepared, observation_end=holdout.END_EXCLUSIVE,
            warmup=volatility_warmup())
        result = run_prepared_backtest(
            prepared, BacktestConfig(10_000, 0, 0, 0),
            signal_overrides=holdout.holdout_signal_overrides(prepared),
            entry_fractions=sizing.entry_fractions)
        self.assertEqual(len(result.equity_curve), len(prepared.grouped))
        self.assertEqual(result.equity_curve[0].cash, 10_000)
        self.assertTrue(all(point.timestamp.year >= 2025 for point in result.equity_curve))
        self.assertTrue(all(trade.execution_timestamp.year >= 2025 for trade in result.trades))
        self.assertTrue(all(trade.signal_timestamp.year >= 2025 for trade in result.trades))

    def test_future_holdout_prices_cannot_change_early_context_sizing(self):
        prefix = prepared_panel([SignalState.LONG, SignalState.LONG])
        extended = prepared_panel([SignalState.LONG, SignalState.LONG,
                                   SignalState.CASH, SignalState.LONG])
        warmup = volatility_warmup()
        first = build_volatility_sizing_plan(
            prefix, observation_end=holdout.END_EXCLUSIVE, warmup=warmup)
        second = build_volatility_sizing_plan(
            extended, observation_end=holdout.END_EXCLUSIVE, warmup=warmup)
        self.assertEqual(first.positions[0], second.positions[0])

    def test_success_criteria_are_deterministic_and_all_required(self):
        primary = {"total_return": .1, "sharpe": 1.2, "max_drawdown": -.1}
        baseline = {"sharpe": 1.0, "max_drawdown": -.2}
        matched = {"sharpe": .9}; stress = {"total_return": .01}
        first = holdout.evaluate_success(primary, baseline, matched, stress)
        self.assertEqual(first, holdout.evaluate_success(primary, baseline, matched, stress))
        self.assertTrue(first[1]); self.assertEqual(len(first[0]), 5)
        stress["total_return"] = -.01
        self.assertFalse(holdout.evaluate_success(primary, baseline, matched, stress)[1])

    def test_existing_results_are_refused_before_data_access(self):
        with TemporaryDirectory() as directory:
            output = Path(directory) / "HOLDOUT-001"; output.mkdir()
            missing = Path(directory) / "must-not-be-opened.csv"
            with patch.object(holdout, "git_provenance", return_value="a" * 40):
                with self.assertRaisesRegex(FileExistsError, "refusing overwrite"):
                    holdout.run_holdout(dataset_path=missing, result_dir=output)


class BackwardCompatibilityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.prepared = prepare_backtest(read_signal_rows(
            ROOT / "data" / "processed" / "phase1_signals_hourly.csv"))
        cls.config = BacktestConfig(10_000, 2, 0, 0)

    def test_exp001_published_metrics(self):
        result = run_prepared_backtest(self.prepared, self.config)
        stats = result.portfolio_statistics
        expected = {"total_after_cost_return": 1.237160683699746,
                    "cagr": .09368241124846466, "sharpe_ratio": .9016037715928751,
                    "sortino_ratio": 1.277994347986555,
                    "maximum_drawdown": -.18036380035692623,
                    "total_transaction_costs": 481.1457360513397}
        for key, value in expected.items(): self.assertAlmostEqual(stats[key], value, delta=1e-12)
        self.assertEqual(stats["completed_trades"], 323)
        self.assertAlmostEqual(result.equity_curve[-1].equity, 22371.60683699746, delta=1e-12)

    def test_exp008_published_metrics(self):
        expected = json.loads((ROOT / "results" / "EXP-008-volatility-sizing" /
                               "summary.json").read_text(encoding="utf-8"))["volatility_sized_metrics"]
        plan = build_volatility_sizing_plan(self.prepared)
        result = run_prepared_backtest(self.prepared, self.config,
                                       entry_fractions=plan.entry_fractions)
        stats = result.portfolio_statistics
        mapping = {"total_return": "total_after_cost_return", "cagr": "cagr",
                   "sharpe": "sharpe_ratio", "sortino": "sortino_ratio",
                   "max_drawdown": "maximum_drawdown", "exposure": "time_in_market",
                   "turnover": "turnover", "transaction_costs": "total_transaction_costs"}
        for source, target in mapping.items():
            self.assertAlmostEqual(stats[target], expected[source], delta=1e-12)
        self.assertEqual(stats["completed_trades"], expected["completed_trades"])
        self.assertAlmostEqual(result.equity_curve[-1].equity,
                               expected["final_equity"], delta=1e-12)


if __name__ == "__main__": unittest.main()
