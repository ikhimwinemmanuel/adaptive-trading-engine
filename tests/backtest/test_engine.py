import hashlib
import importlib
import json
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import scripts.run_phase1_baseline as baseline_script

from trading_engine.backtest.engine import BacktestConfig, TradeSide, run_backtest
from trading_engine.backtest import experiment_io
from trading_engine.data.alignment import REQUIRED_SYMBOLS
from trading_engine.data.models import OHLCVBar
from trading_engine.features.ema import EMAFeatureRow
from trading_engine.strategies.ema_baseline import EMABaselineSignalRow, SignalState


class BacktestEngineTests(unittest.TestCase):
    START = datetime(2024, 1, 2, 15, tzinfo=timezone.utc)

    @classmethod
    def panel(cls, specifications):
        rows = []
        for offset, spec in enumerate(specifications):
            timestamp = cls.START + timedelta(hours=offset)
            for symbol in sorted(REQUIRED_SYMBOLS):
                values = spec.get(symbol, {})
                open_price = float(values.get("open", 100.0))
                close = float(values.get("close", open_price))
                rows.append(EMABaselineSignalRow(
                    feature=EMAFeatureRow(
                        bar=OHLCVBar(
                            symbol, timestamp, open_price,
                            max(open_price, close), min(open_price, close), close, 1_000.0,
                        ),
                        ema_20=101.0,
                        ema_100=100.0,
                    ),
                    signal=values.get("signal"),
                ))
        return rows

    def test_signal_at_t_executes_at_next_open_not_same_bar(self):
        rows = self.panel([
            {"SPY": {"open": 10, "signal": SignalState.LONG}},
            {"SPY": {"open": 20, "signal": SignalState.LONG}},
        ])
        result = run_backtest(rows, BacktestConfig(spread_bps_per_side=0, slippage_bps_per_side=0))
        self.assertEqual(len(result.trades), 1)
        trade = result.trades[0]
        self.assertEqual(trade.signal_timestamp, self.START)
        self.assertEqual(trade.execution_timestamp, self.START + timedelta(hours=1))
        self.assertEqual(trade.open_price, 20.0)
        self.assertEqual(result.equity_curve[0].market_value, 0.0)

    def test_future_rows_do_not_change_prior_results(self):
        prefix_rows = self.panel([
            {"SPY": {"signal": SignalState.LONG}},
            {"SPY": {"open": 110, "close": 111, "signal": SignalState.LONG}},
        ])
        future = self.panel([
            {}, {}, {"SPY": {"open": 1_000, "close": 2_000, "signal": SignalState.CASH}},
        ])[8:]
        prefix = run_backtest(prefix_rows)
        complete = run_backtest(prefix_rows + future)
        self.assertEqual(prefix.equity_curve, complete.equity_curve[:2])
        self.assertEqual(prefix.trades, complete.trades[:len(prefix.trades)])

    def test_unchanged_state_creates_no_additional_trade(self):
        rows = self.panel([
            {"SPY": {"signal": SignalState.LONG}},
            {"SPY": {"signal": SignalState.LONG}},
            {"SPY": {"signal": SignalState.LONG}},
        ])
        result = run_backtest(rows)
        self.assertEqual([trade.side for trade in result.trades], [TradeSide.BUY])

    def test_transaction_friction_reduces_equity_exactly(self):
        rows = self.panel([
            {"SPY": {"signal": SignalState.LONG}},
            {"SPY": {"open": 100, "close": 100, "signal": SignalState.LONG}},
        ])
        result = run_backtest(rows)
        expected_shares = 2_500.0 / 100.02
        expected = 7_500.0 + expected_shares * 100.0
        self.assertAlmostEqual(result.equity_curve[-1].equity, expected)
        self.assertAlmostEqual(result.trades[0].transaction_cost, 2_500 - expected_shares * 100)

    def test_sleeves_are_independent_and_never_leveraged(self):
        rows = self.panel([
            {"SPY": {"signal": SignalState.LONG}},
            {"SPY": {"signal": SignalState.LONG}},
        ])
        result = run_backtest(rows, BacktestConfig(spread_bps_per_side=0, slippage_bps_per_side=0))
        last = result.equity_curve[-1]
        self.assertEqual(last.sleeve_equity["QQQ"], 2_500.0)
        self.assertEqual(last.sleeve_equity["IWM"], 2_500.0)
        self.assertEqual(last.sleeve_equity["DIA"], 2_500.0)
        self.assertGreaterEqual(last.cash, 0.0)
        self.assertLessEqual(
            result.trades[0].shares * result.trades[0].execution_price, 2_500.0
        )

    def test_warmup_rows_remain_cash(self):
        result = run_backtest(self.panel([{}, {}]))
        self.assertEqual(result.trades, ())
        self.assertTrue(all(point.equity == 10_000 for point in result.equity_curve))
        self.assertTrue(all(point.aggregate_exposure == 0 for point in result.equity_curve))

    def test_results_are_deterministic(self):
        rows = self.panel([
            {"SPY": {"signal": SignalState.LONG}},
            {"SPY": {"signal": SignalState.CASH}},
            {"SPY": {"signal": SignalState.CASH}},
        ])
        self.assertEqual(run_backtest(rows), run_backtest(rows))

    def test_benchmarks_use_spy_and_lagged_strategy_exposure(self):
        rows = self.panel([
            {"SPY": {"open": 100, "close": 100, "signal": SignalState.LONG}},
            {"SPY": {"open": 100, "close": 110, "signal": SignalState.LONG}},
            {"SPY": {"open": 110, "close": 121, "signal": SignalState.LONG}},
        ])
        result = run_backtest(rows, BacktestConfig(spread_bps_per_side=0, slippage_bps_per_side=0))
        self.assertAlmostEqual(result.buy_and_hold_spy[-1][1], 12_100.0)
        exposure = result.equity_curve[1].aggregate_exposure
        self.assertAlmostEqual(
            result.exposure_matched_spy[-1][1],
            10_000.0 * (1.0 + exposure * 0.10),
        )

    def test_completed_trade_metrics_and_mark_to_market(self):
        rows = self.panel([
            {"SPY": {"signal": SignalState.LONG}},
            {"SPY": {"open": 100, "close": 110, "signal": SignalState.CASH}},
            {"SPY": {"open": 120, "close": 120, "signal": SignalState.CASH}},
        ])
        result = run_backtest(rows, BacktestConfig(spread_bps_per_side=0, slippage_bps_per_side=0))
        self.assertEqual(result.portfolio_statistics["completed_trades"], 1)
        self.assertEqual(result.portfolio_statistics["win_rate"], 1.0)
        self.assertGreater(result.equity_curve[1].equity, 10_000.0)


class BaselineScriptImportTests(unittest.TestCase):
    def test_import_does_not_read_real_signal_dataset(self):
        with patch("pathlib.Path.open", side_effect=AssertionError("unexpected file read")):
            module = importlib.import_module("scripts.run_phase1_baseline")
            importlib.reload(module)


class BaselineReproducibilityTests(unittest.TestCase):
    def test_dirty_tracked_worktree_is_rejected_before_source_access(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            with (
                patch.object(
                    baseline_script,
                    "_git_provenance",
                    side_effect=RuntimeError("uncommitted tracked-file changes"),
                ),
                patch.object(baseline_script, "_sha256") as checksum,
                patch.object(baseline_script, "read_signal_rows") as read_rows,
            ):
                with self.assertRaisesRegex(RuntimeError, "tracked-file changes"):
                    baseline_script.run_experiment(
                        source_path=root / "signals.csv",
                        result_dir=root / "EXP-001-baseline",
                    )
            checksum.assert_not_called()
            read_rows.assert_not_called()

    def test_git_check_excludes_untracked_and_ignored_files(self):
        commit = Mock(returncode=0, stdout="a" * 40 + "\n")
        status = Mock(returncode=0, stdout="")
        with patch.object(
            experiment_io.subprocess, "run", side_effect=[commit, status]
        ) as run:
            self.assertEqual(baseline_script._git_provenance(), "a" * 40)
        self.assertEqual(
            run.call_args_list[1].args[0],
            ["git", "status", "--porcelain=v1", "--untracked-files=no"],
        )

    def test_existing_experiment_is_not_overwritten_or_read(self):
        with TemporaryDirectory() as directory:
            result_dir = Path(directory) / "EXP-001-baseline"
            result_dir.mkdir()
            marker = result_dir / "summary.json"
            marker.write_text("existing", encoding="utf-8")
            with (
                patch.object(
                    baseline_script, "_git_provenance", return_value="a" * 40
                ),
                patch.object(baseline_script, "_sha256") as checksum,
            ):
                with self.assertRaisesRegex(FileExistsError, "refusing to overwrite"):
                    baseline_script.run_experiment(
                        source_path=Path(directory) / "signals.csv",
                        result_dir=result_dir,
                    )
            checksum.assert_not_called()
            self.assertEqual(marker.read_text(encoding="utf-8"), "existing")

    def test_published_outputs_include_checksum_and_required_summary(self):
        rows = BacktestEngineTests.panel([
            {"SPY": {"signal": SignalState.LONG}},
            {"SPY": {"signal": SignalState.LONG}},
        ])
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "signals.csv"
            source.write_bytes(b"synthetic-signals")
            result_dir = root / "results" / "EXP-001-baseline"
            with (
                patch.object(
                    baseline_script, "_git_provenance", return_value="b" * 40
                ),
                patch.object(baseline_script, "read_signal_rows", return_value=rows),
            ):
                summary = baseline_script.run_experiment(
                    source_path=source, result_dir=result_dir
                )

            self.assertEqual(
                {path.name for path in result_dir.iterdir()},
                {"summary.json", "trades.csv", "equity_curve.csv"},
            )
            written = json.loads(
                (result_dir / "summary.json").read_text(encoding="utf-8")
            )
            self.assertEqual(
                written["signals_sha256"],
                hashlib.sha256(b"synthetic-signals").hexdigest(),
            )
            self.assertEqual(written, summary)
            self.assertEqual(written["experiment_id"], "EXP-001")
            self.assertEqual(written["git_commit"], "b" * 40)
            self.assertIs(written["worktree_clean"], True)
            self.assertEqual(written["initial_capital"], 10_000.0)
            self.assertEqual(written["ema_periods"], [20, 100])
            self.assertEqual(written["spread_bps"], 1.0)
            self.assertEqual(written["slippage_bps"], 1.0)
            self.assertEqual(written["commission"], 0.0)
            required_metrics = {
                "total_return", "cagr", "sharpe", "sortino", "max_drawdown",
                "completed_trades", "win_rate", "turnover", "exposure",
                "transaction_costs", "buy_and_hold_spy_results",
                "exposure_matched_spy_results",
            }
            self.assertTrue(required_metrics.issubset(written))


if __name__ == "__main__":
    unittest.main()
