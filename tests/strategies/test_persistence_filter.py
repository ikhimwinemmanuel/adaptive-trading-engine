import unittest
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import scripts.run_exp007_persistence_filter as exp007

from trading_engine.backtest.engine import BacktestConfig, prepare_backtest, run_prepared_backtest
from trading_engine.data.alignment import REQUIRED_SYMBOLS
from trading_engine.data.models import OHLCVBar
from trading_engine.features.ema import EMAFeatureRow
from trading_engine.strategies.ema_baseline import EMABaselineSignalRow, SignalState
from trading_engine.strategies.persistence_filter import (
    CONFIRMATION_BARS, persistence_signal_overrides,
)

UTC = timezone.utc
START = datetime(2024, 1, 2, 15, tzinfo=UTC)


def panel(spy_states, overrides=None):
    overrides = overrides or {}
    rows = []
    for index, spy_state in enumerate(spy_states):
        timestamp = START + timedelta(hours=index)
        for symbol in sorted(REQUIRED_SYMBOLS):
            state = overrides.get((symbol, index),
                                  spy_state if symbol == "SPY" else SignalState.CASH)
            price = 100 + index
            rows.append(EMABaselineSignalRow(
                EMAFeatureRow(OHLCVBar(symbol, timestamp, price, price, price,
                                      price, 1_000), 101, 100), state,
            ))
    return rows


def run(states, *, delayed=False, config=None, overrides=None):
    prepared = prepare_backtest(panel(states, overrides))
    result = run_prepared_backtest(
        prepared, config or BacktestConfig(spread_bps_per_side=0,
                                           slippage_bps_per_side=0),
        signal_overrides=persistence_signal_overrides(
            prepared, additional_execution_delay=delayed),
    )
    return prepared, result


class PersistenceFilterTests(unittest.TestCase):
    def test_rule_is_fixed_at_exactly_six_bars(self):
        self.assertEqual(CONFIRMATION_BARS, 6)
        prepared, result = run([SignalState.CASH] + [SignalState.LONG] * 6 +
                               [SignalState.CASH, SignalState.CASH])
        self.assertEqual(result.trades[0].signal_timestamp, prepared.grouped[6][0])

    def test_five_bar_regime_creates_no_entry(self):
        _, result = run([SignalState.CASH] + [SignalState.LONG] * 5 +
                        [SignalState.CASH, SignalState.CASH])
        self.assertEqual(result.trades, ())

    def test_cash_before_confirmation_resets_counter(self):
        states = ([SignalState.CASH] + [SignalState.LONG] * 4 + [SignalState.CASH]
                  + [SignalState.LONG] * 5 + [SignalState.CASH, SignalState.CASH])
        _, result = run(states)
        self.assertEqual(result.trades, ())

    def test_entry_executes_open_after_sixth_signal_bar(self):
        prepared, result = run([SignalState.CASH] + [SignalState.LONG] * 7 +
                               [SignalState.CASH, SignalState.CASH])
        buy = result.trades[0]
        self.assertEqual(buy.signal_timestamp, prepared.grouped[6][0])
        self.assertEqual(buy.execution_timestamp, prepared.grouped[7][0])
        self.assertNotEqual(buy.signal_timestamp, buy.execution_timestamp)

    def test_future_bars_cannot_change_confirmation(self):
        prefix = [SignalState.CASH] + [SignalState.LONG] * 6
        first = prepare_backtest(panel(prefix + [SignalState.LONG, SignalState.CASH]))
        second = prepare_backtest(panel(prefix + [SignalState.CASH, SignalState.CASH]))
        first_overrides = persistence_signal_overrides(first)
        second_overrides = persistence_signal_overrides(second)
        self.assertEqual(first_overrides[("SPY", 6)], SignalState.LONG)
        self.assertEqual(second_overrides[("SPY", 6)], SignalState.LONG)

    def test_accepted_trade_retains_original_ema_exit(self):
        prepared, result = run([SignalState.CASH] + [SignalState.LONG] * 7 +
                               [SignalState.CASH, SignalState.CASH])
        sell = result.trades[1]
        self.assertEqual(sell.signal_timestamp, prepared.grouped[8][0])
        self.assertEqual(sell.execution_timestamp, prepared.grouped[9][0])

    def test_no_reentry_or_pyramiding_within_long_regime(self):
        _, result = run([SignalState.CASH] + [SignalState.LONG] * 12 +
                        [SignalState.CASH, SignalState.CASH])
        self.assertEqual([trade.side.value for trade in result.trades], ["BUY", "SELL"])

    def test_symbols_confirm_independently(self):
        states = [SignalState.CASH] + [SignalState.LONG] * 7 + [SignalState.CASH, SignalState.CASH]
        overrides = {("QQQ", index): SignalState.LONG for index in range(2, 8)}
        overrides.update({("QQQ", 8): SignalState.CASH, ("QQQ", 9): SignalState.CASH})
        _, result = run(states, overrides=overrides)
        buys = [trade for trade in result.trades if trade.side.value == "BUY"]
        self.assertEqual({trade.symbol for trade in buys}, {"SPY", "QQQ"})
        self.assertNotEqual(buys[0].signal_timestamp, buys[1].signal_timestamp)

    def test_transaction_costs_use_unchanged_engine_friction(self):
        config = BacktestConfig(spread_bps_per_side=2, slippage_bps_per_side=0)
        _, result = run([SignalState.CASH] + [SignalState.LONG] * 7 +
                        [SignalState.CASH, SignalState.CASH], config=config)
        buy = result.trades[0]
        self.assertAlmostEqual(buy.transaction_cost,
                               buy.shares * buy.open_price * 2 / 10_000)

    def test_additional_delay_is_one_causal_signal_bar(self):
        prepared, result = run([SignalState.CASH] + [SignalState.LONG] * 8 +
                               [SignalState.CASH] * 3, delayed=True)
        buy, sell = result.trades
        self.assertEqual(buy.signal_timestamp, prepared.grouped[7][0])
        self.assertEqual(buy.execution_timestamp, prepared.grouped[8][0])
        self.assertEqual(sell.signal_timestamp, prepared.grouped[10][0])
        self.assertEqual(sell.execution_timestamp, prepared.grouped[11][0])

    def test_delayed_entry_is_cancelled_if_next_bar_is_cash(self):
        _, result = run([SignalState.CASH] + [SignalState.LONG] * 6 +
                        [SignalState.CASH, SignalState.CASH], delayed=True)
        self.assertEqual(result.trades, ())

    def test_2025_timestamps_are_rejected(self):
        prepared = prepare_backtest(panel([SignalState.CASH]))
        timestamp, current = prepared.grouped[0]
        bad = replace(prepared, grouped=((timestamp.replace(year=2025), current),))
        with self.assertRaisesRegex(ValueError, "2025"):
            persistence_signal_overrides(bad)

    def test_output_is_deterministic(self):
        prepared = prepare_backtest(panel([SignalState.CASH] + [SignalState.LONG] * 8))
        self.assertEqual(persistence_signal_overrides(prepared),
                         persistence_signal_overrides(prepared))

    def test_preregistered_success_requires_all_six_criteria(self):
        baseline = {"sharpe": 1.0, "max_drawdown": -.18,
                    "return_per_unit_exposure": .2}
        persistence = {"sharpe": 1.1, "max_drawdown": -.20,
                       "return_per_unit_exposure": .3}
        matched = {"sharpe": .9}
        result = exp007._evaluate_success(
            baseline, persistence, matched,
            {"2016-2019": .1, "2020-2024": .2}, .01)
        self.assertTrue(result["exp007_success"])
        failed = exp007._evaluate_success(
            baseline, persistence, matched,
            {"2016-2019": .1, "2020-2024": .2}, -.01)
        self.assertFalse(failed["criteria"]["F_profitable_at_5_bps_per_side"])
        self.assertFalse(failed["exp007_success"])


class RunnerSafetyTests(unittest.TestCase):
    def test_dirty_worktree_is_rejected_before_inputs(self):
        with TemporaryDirectory() as directory:
            with patch.object(exp007, "git_provenance", side_effect=RuntimeError("dirty")):
                with self.assertRaisesRegex(RuntimeError, "dirty"):
                    exp007.run_experiment(result_dir=Path(directory) / "output")

    def test_existing_output_is_refused_before_inputs(self):
        with TemporaryDirectory() as directory:
            output = Path(directory) / "output"; output.mkdir()
            with patch.object(exp007, "git_provenance", return_value="a" * 40):
                with self.assertRaisesRegex(FileExistsError, "refusing to overwrite"):
                    exp007.run_experiment(result_dir=output)


if __name__ == "__main__": unittest.main()
