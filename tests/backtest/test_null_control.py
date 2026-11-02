import hashlib
import importlib
import json
import os
import subprocess
import sys
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import scripts.run_exp002_null_control as exp002

from trading_engine.backtest.engine import BacktestConfig, TradeSide, run_backtest
from trading_engine.backtest.null_control import randomized_control_rows
from trading_engine.data.alignment import REQUIRED_SYMBOLS
from trading_engine.data.models import OHLCVBar
from trading_engine.features.ema import EMAFeatureRow
from trading_engine.strategies.ema_baseline import EMABaselineSignalRow, SignalState


def panel(states, *, start=datetime(2024, 1, 2, 15, tzinfo=timezone.utc), step=timedelta(hours=1)):
    rows = []
    for offset, state in enumerate(states):
        for symbol in sorted(REQUIRED_SYMBOLS):
            close = 100 + offset / 10
            rows.append(EMABaselineSignalRow(
                EMAFeatureRow(OHLCVBar(symbol, start + step * offset, 100,
                                       max(101, close), 99, close, 1_000), 101, 100),
                state.get(symbol),
            ))
    return rows


class NullControlTests(unittest.TestCase):
    def setUp(self):
        self.rows = panel([
            {"SPY": SignalState.LONG, "QQQ": SignalState.LONG},
            {}, {"SPY": SignalState.CASH}, {"QQQ": SignalState.CASH},
            {}, {"SPY": SignalState.LONG}, {}, {}, {"SPY": SignalState.CASH},
            {}, {}, {},
        ])
        self.config = BacktestConfig(spread_bps_per_side=0, slippage_bps_per_side=0)
        self.baseline = run_backtest(self.rows, self.config)

    def test_seed_is_deterministic_and_different_seeds_change_timing(self):
        first = randomized_control_rows(self.rows, self.baseline, seed=7)
        self.assertEqual(first, randomized_control_rows(self.rows, self.baseline, seed=7))
        alternatives = [randomized_control_rows(self.rows, self.baseline, seed=n)
                        for n in range(8, 20)]
        self.assertTrue(any(candidate != first for candidate in alternatives))

    def test_preserves_entries_completed_trades_durations_and_exposure(self):
        randomized = run_backtest(
            randomized_control_rows(self.rows, self.baseline, seed=19), self.config
        )
        for symbol in REQUIRED_SYMBOLS:
            original = [trade for trade in self.baseline.trades if trade.symbol == symbol]
            control = [trade for trade in randomized.trades if trade.symbol == symbol]
            self.assertEqual(sum(t.side is TradeSide.BUY for t in original),
                             sum(t.side is TradeSide.BUY for t in control))
            self.assertEqual(sum(t.side is TradeSide.SELL for t in original),
                             sum(t.side is TradeSide.SELL for t in control))
            self.assertEqual(self.baseline.per_symbol_statistics[symbol]["time_in_market"],
                             randomized.per_symbol_statistics[symbol]["time_in_market"])
            def durations(trades):
                entries = {}
                values = []
                for trade in trades:
                    if trade.side is TradeSide.BUY:
                        entries[trade.symbol] = trade.execution_timestamp
                    else:
                        values.append((trade.execution_timestamp - entries.pop(trade.symbol)).total_seconds())
                return sorted(values)
            self.assertEqual(durations(original), durations(control))

    def test_generated_signals_still_execute_on_next_bar(self):
        generated = randomized_control_rows(self.rows, self.baseline, seed=3)
        result = run_backtest(generated, self.config)
        signal_times = {(row.feature.bar.symbol, row.feature.bar.timestamp): row.signal
                        for row in generated if row.signal is not None}
        for trade in result.trades:
            self.assertEqual(signal_times[(trade.symbol, trade.signal_timestamp)],
                             SignalState.LONG if trade.side is TradeSide.BUY else SignalState.CASH)
            self.assertGreater(trade.execution_timestamp, trade.signal_timestamp)

    def test_empty_panel_is_supported(self):
        empty = run_backtest([], self.config)
        self.assertEqual(randomized_control_rows([], empty, seed=1), ())

    def test_terminal_open_spell_remains_terminal_and_preserves_entry(self):
        rows = panel([{}, {"DIA": SignalState.LONG}, {}, {}, {}, {}])
        baseline = run_backtest(rows, self.config)
        control = run_backtest(randomized_control_rows(rows, baseline, seed=44), self.config)
        dia = [trade for trade in control.trades if trade.symbol == "DIA"]
        self.assertEqual([trade.side for trade in dia], [TradeSide.BUY])
        self.assertEqual(baseline.per_symbol_statistics["DIA"]["time_in_market"],
                         control.per_symbol_statistics["DIA"]["time_in_market"])


class Exp002RunnerTests(unittest.TestCase):
    def test_import_has_no_data_or_experiment_side_effect(self):
        with patch("pathlib.Path.open", side_effect=AssertionError("unexpected read")):
            importlib.reload(exp002)

    def test_direct_script_loading_does_not_require_scripts_package(self):
        environment = os.environ.copy()
        environment["PYTHONPATH"] = str(Path.cwd() / "src")
        completed = subprocess.run(
            [sys.executable, "-c",
             "import runpy; runpy.run_path('scripts/run_exp002_null_control.py')"],
            cwd=Path.cwd(), env=environment, capture_output=True, text=True,
            check=False, timeout=10,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)

    def test_dirty_worktree_rejected_before_any_input_read(self):
        with TemporaryDirectory() as directory:
            with patch.object(
                exp002, "_git_provenance", side_effect=RuntimeError("dirty tracked worktree")
            ), patch.object(exp002, "_sha256") as checksum, patch.object(
                exp002, "read_signal_rows"
            ) as reader:
                with self.assertRaisesRegex(RuntimeError, "dirty"):
                    exp002.run_experiment(source_path=Path(directory) / "signals.csv",
                                          baseline_path=Path(directory) / "summary.json",
                                          result_dir=Path(directory) / "results", simulations=1)
        checksum.assert_not_called(); reader.assert_not_called()

    def test_small_synthetic_run_writes_only_required_outputs(self):
        rows = panel([{"SPY": SignalState.LONG}, {}, {"SPY": SignalState.CASH}, {}, {}, {}],
                     step=timedelta(days=1))
        payload = b"synthetic"
        digest = hashlib.sha256(payload).hexdigest()
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "signals.csv"; source.write_bytes(payload)
            baseline_path = root / "baseline.json"
            baseline_path.write_text(json.dumps({"experiment_id": "EXP-001", "signals_sha256": digest,
                                                  "sharpe": 1.0, "total_return": 0.1}), encoding="utf-8")
            output = root / "EXP-002-null-control"
            with patch.object(exp002, "_git_provenance", return_value="a" * 40), \
                 patch.object(exp002, "read_signal_rows", return_value=rows):
                summary = exp002.run_experiment(source_path=source, baseline_path=baseline_path,
                                                result_dir=output, simulations=5, base_seed=100)
            self.assertEqual({p.name for p in output.iterdir()}, {"summary.json", "simulations.csv"})
            self.assertEqual(summary["number_of_simulations"], 5)
            self.assertEqual(summary["signals_sha256"], digest)
            self.assertEqual(summary["random_seed_policy"]["base_seed"], 100)
            self.assertEqual(len((output / "simulations.csv").read_text().splitlines()), 6)
            self.assertIn("exp001_sharpe_percentile_rank", summary["exp001_comparison"])


if __name__ == "__main__":
    unittest.main()
