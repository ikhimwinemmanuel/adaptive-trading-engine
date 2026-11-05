import csv
import json
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import scripts.run_exp003_diagnostics as exp003
from trading_engine.analysis.baseline_diagnostics import (
    EquityObservation, Order, cost_sensitivity, holding_duration_diagnostics,
    pair_round_trips, per_symbol_diagnostics, portfolio_trade_diagnostics,
    read_equity, yearly_diagnostics,
)
from trading_engine.backtest.engine import BacktestConfig, run_backtest
from trading_engine.data.alignment import REQUIRED_SYMBOLS
from trading_engine.data.models import OHLCVBar
from trading_engine.features.ema import EMAFeatureRow
from trading_engine.strategies.ema_baseline import EMABaselineSignalRow, SignalState


UTC = timezone.utc


def order(symbol, side, when, open_price, execution_price, shares=10.0,
          cost=1.0, pnl=None):
    return Order(symbol, side, when, open_price, execution_price, shares, cost, pnl)


def signal_panel():
    start = datetime(2024, 1, 2, 15, tzinfo=UTC)
    specifications = [
        {"SPY": (100, SignalState.LONG)},
        {"SPY": (102, SignalState.CASH)},
        {"SPY": (104, SignalState.CASH), "QQQ": (100, SignalState.LONG)},
        {"QQQ": (110, SignalState.LONG)},
    ]
    rows = []
    for offset, specification in enumerate(specifications):
        timestamp = start + timedelta(days=offset)
        for symbol in sorted(REQUIRED_SYMBOLS):
            price, signal = specification.get(symbol, (100, None))
            rows.append(EMABaselineSignalRow(
                EMAFeatureRow(OHLCVBar(symbol, timestamp, price, price, price,
                                      price, 1_000), 101, 100),
                signal,
            ))
    return rows


class DiagnosticMetricTests(unittest.TestCase):
    def setUp(self):
        start = datetime(2023, 1, 2, tzinfo=UTC)
        self.orders = [
            order("SPY", "BUY", start, 100, 100.1),
            order("SPY", "SELL", start + timedelta(hours=6), 110, 109.9, pnl=98),
            order("QQQ", "BUY", start + timedelta(days=1), 100, 100.1),
            order("QQQ", "SELL", start + timedelta(days=3), 95, 94.9, pnl=-52),
            order("SPY", "BUY", start + timedelta(days=4), 100, 100.1),
            order("SPY", "SELL", start + timedelta(days=10), 120, 119.9, pnl=198),
        ]
        self.trades = pair_round_trips(self.orders)

    def test_pairing_and_per_symbol_statistics(self):
        spy = per_symbol_diagnostics(self.trades)[0]
        self.assertEqual(spy["completed_trades"], 2)
        self.assertEqual(spy["win_rate"], 1.0)
        self.assertEqual(spy["average_winner"], 148)
        self.assertEqual(spy["expectancy_per_trade"], 148)
        self.assertIsNone(spy["profit_factor"])
        self.assertEqual(spy["total_transaction_costs"], 4)

    def test_portfolio_metrics_and_streaks(self):
        metrics = portfolio_trade_diagnostics(self.trades)
        self.assertAlmostEqual(metrics["average_winner"], 148)
        self.assertEqual(metrics["average_loser"], -52)
        self.assertAlmostEqual(metrics["win_loss_ratio"], 148 / 52)
        self.assertEqual(metrics["longest_winning_streak"], 1)
        self.assertEqual(metrics["longest_losing_streak"], 1)

    def test_duration_buckets_partition_completed_trades(self):
        rows = holding_duration_diagnostics(self.trades, 10_000)
        self.assertEqual(sum(row["trade_count"] for row in rows), 3)
        self.assertEqual(rows[0]["trade_count"], 1)
        self.assertEqual(rows[1]["trade_count"], 1)
        self.assertEqual(rows[2]["trade_count"], 1)
        self.assertAlmostEqual(sum(row["cumulative_contribution"] for row in rows), 244)

    def test_cost_sensitivity_reruns_engine_and_is_monotonic(self):
        rows = cost_sensitivity(signal_panel(), 10_000)
        self.assertEqual([row["bps_per_side"] for row in rows], [0, 1, 2, 5, 10])
        equities = [row["final_portfolio_equity"] for row in rows]
        self.assertEqual(equities, sorted(equities, reverse=True))
        self.assertEqual(rows[0]["total_transaction_costs"], 0)

    def test_two_bps_exactly_reproduces_deterministic_baseline(self):
        rows = signal_panel()
        expected = run_backtest(rows, BacktestConfig(
            initial_capital=10_000, spread_bps_per_side=1,
            slippage_bps_per_side=1, commission_per_order=0,
        ))
        actual = next(row for row in cost_sensitivity(rows)
                      if row["bps_per_side"] == 2)
        stats = expected.portfolio_statistics
        self.assertEqual(actual["total_return"], stats["total_after_cost_return"])
        self.assertEqual(actual["cagr"], stats["cagr"])
        self.assertEqual(actual["max_drawdown"], stats["maximum_drawdown"])
        self.assertEqual(actual["sharpe"], stats["sharpe_ratio"])
        self.assertEqual(actual["sortino"], stats["sortino_ratio"])
        self.assertEqual(actual["total_transaction_costs"], stats["total_transaction_costs"])
        self.assertEqual(actual["completed_trades"], stats["completed_trades"])
        self.assertEqual(actual["final_portfolio_equity"], expected.equity_curve[-1].equity)

    def test_invalid_trade_sequence_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "SELL without"):
            pair_round_trips([self.orders[1]])

    def test_yearly_metrics_use_prior_year_close(self):
        points = [
            EquityObservation(datetime(2023, 12, 29, 20, tzinfo=UTC), 11_000, .5),
            EquityObservation(datetime(2024, 1, 2, 20, tzinfo=UTC), 11_550, .7),
            EquityObservation(datetime(2024, 1, 3, 20, tzinfo=UTC), 11_000, .3),
        ]
        rows = yearly_diagnostics(points, self.orders, self.trades, 10_000)
        self.assertAlmostEqual(rows[0]["return"], .1)
        self.assertAlmostEqual(rows[1]["return"], 0)
        self.assertAlmostEqual(rows[1]["max_drawdown"], 11_000 / 11_550 - 1)


class ArtifactSafetyTests(unittest.TestCase):
    def test_2025_equity_is_refused(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "equity.csv"
            path.write_text("timestamp,equity,exposure\n2025-01-01T00:00:00+00:00,1,0\n",
                            encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "2025"):
                read_equity(path)

    def test_dirty_worktree_is_rejected_before_input_access(self):
        with TemporaryDirectory() as directory:
            baseline = Path(directory) / "missing"
            with patch.object(exp003, "git_provenance", side_effect=RuntimeError("dirty tracked worktree")):
                with self.assertRaisesRegex(RuntimeError, "dirty"):
                    exp003.run_experiment(baseline_dir=baseline,
                                          result_dir=Path(directory) / "output")

    def test_runner_writes_only_required_outputs_and_provenance(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            baseline_dir = root / "EXP-001"
            baseline_dir.mkdir()
            fixture_rows = signal_panel()
            baseline_result = run_backtest(fixture_rows, BacktestConfig(
                initial_capital=10_000, spread_bps_per_side=1,
                slippage_bps_per_side=1, commission_per_order=0,
            ))
            stats = baseline_result.portfolio_statistics
            summary = {
                "experiment_id": "EXP-001", "initial_capital": 10_000,
                "signals_sha256": "f" * 64, "git_commit": "a" * 40,
                "symbols": ["SPY", "QQQ", "IWM", "DIA"],
                "ema_periods": [20, 100], "spread_bps": 1.0, "slippage_bps": 1.0,
                "total_return": stats["total_after_cost_return"], "cagr": stats["cagr"],
                "sharpe": stats["sharpe_ratio"], "sortino": stats["sortino_ratio"],
                "max_drawdown": stats["maximum_drawdown"],
                "transaction_costs": stats["total_transaction_costs"],
                "completed_trades": stats["completed_trades"],
            }
            (baseline_dir / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
            with (baseline_dir / "trades.csv").open("w", encoding="utf-8", newline="") as output:
                fields = ["symbol", "side", "signal_timestamp", "execution_timestamp",
                          "open_price", "execution_price", "shares", "gross_notional",
                          "transaction_cost", "realized_pnl"]
                writer = csv.DictWriter(output, fieldnames=fields)
                writer.writeheader()
                for side, timestamp, price, pnl in (
                    ("BUY", "2024-01-02T15:00:00+00:00", 100, ""),
                    ("SELL", "2024-01-03T15:00:00+00:00", 110, 248),
                ):
                    writer.writerow({"symbol": "SPY", "side": side,
                                     "signal_timestamp": timestamp,
                                     "execution_timestamp": timestamp, "open_price": price,
                                     "execution_price": price, "shares": 25,
                                     "gross_notional": price * 25,
                                     "transaction_cost": 1, "realized_pnl": pnl})
            (baseline_dir / "equity_curve.csv").write_text(
                "timestamp,equity,cash,market_value,exposure\n"
                "2024-01-02T15:00:00+00:00,10000,7500,2500,0.25\n"
                "2024-01-03T15:00:00+00:00,10248,10248,0,0\n", encoding="utf-8")
            result_dir = root / "EXP-003"
            with (
                patch.object(exp003, "git_provenance", return_value="b" * 40),
                patch.object(exp003, "sha256_file", return_value="f" * 64),
                patch.object(exp003, "read_signal_rows", return_value=fixture_rows),
            ):
                result = exp003.run_experiment(baseline_dir=baseline_dir,
                                               source_path=root / "signals.csv",
                                               result_dir=result_dir)
            self.assertEqual({path.name for path in result_dir.iterdir()}, {
                "summary.json", "per_symbol.csv", "yearly.csv",
                "holding_duration.csv", "cost_sensitivity.csv",
            })
            self.assertEqual(result["signals_sha256"], "f" * 64)
            self.assertEqual(result["exp001_reference"]["git_commit"], "a" * 40)
            self.assertEqual(result["configuration"]["ema_periods"], [20, 100])


if __name__ == "__main__":
    unittest.main()
