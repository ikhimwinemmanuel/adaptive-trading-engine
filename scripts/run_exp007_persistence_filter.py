"""Run EXP-007 fixed six-bar trend-persistence diagnostics."""

import csv
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

from trading_engine.backtest.engine import BacktestConfig, prepare_backtest, run_prepared_backtest
from trading_engine.backtest.experiment_io import git_provenance, read_signal_rows, sha256_file
from trading_engine.backtest.metrics import cagr, daily_returns, maximum_drawdown, sharpe_ratio, sortino_ratio
from trading_engine.strategies.persistence_filter import CONFIRMATION_BARS, persistence_signal_overrides

ROOT = Path(__file__).resolve().parents[1]
SIGNALS = ROOT / "data" / "processed" / "phase1_signals_hourly.csv"
EXP001 = ROOT / "results" / "EXP-001-baseline" / "summary.json"
RESULT_DIR = ROOT / "results" / "EXP-007-persistence-filter"
EXPERIMENT_ID = "EXP-007"
FRICTION_LEVELS = (2, 5, 10)


def _metrics(result):
    stats = result.portfolio_statistics
    exposure = stats["time_in_market"]
    return {
        "total_return": stats["total_after_cost_return"], "cagr": stats["cagr"],
        "sharpe": stats["sharpe_ratio"], "sortino": stats["sortino_ratio"],
        "max_drawdown": stats["maximum_drawdown"], "completed_trades": stats["completed_trades"],
        "win_rate": stats["win_rate"], "exposure": exposure, "turnover": stats["turnover"],
        "transaction_costs": stats["total_transaction_costs"],
        "final_equity": result.equity_curve[-1].equity,
        "return_per_unit_exposure": None if exposure == 0 else stats["total_after_cost_return"] / exposure,
    }


def _curve_metrics(curve, initial, exposure):
    returns = daily_returns(curve)
    final = curve[-1][1]
    total_return = final / initial - 1.0
    return {
        "total_return": total_return,
        "cagr": cagr(initial, final, curve[0][0], curve[-1][0]),
        "sharpe": sharpe_ratio(returns), "sortino": sortino_ratio(returns),
        "max_drawdown": maximum_drawdown(value for _, value in curve),
        "completed_trades": None, "win_rate": None, "exposure": exposure,
        "turnover": None, "transaction_costs": 0.0, "final_equity": final,
        "return_per_unit_exposure": None if exposure == 0 else total_return / exposure,
    }


def _period(result, strategy, label, start_year, end_year):
    points = [point for point in result.equity_curve if start_year <= point.timestamp.year <= end_year]
    prior = [point for point in result.equity_curve if point.timestamp.year < start_year]
    initial = prior[-1].equity if prior else result.config.initial_capital
    trades = [trade for trade in result.trades if start_year <= trade.execution_timestamp.year <= end_year]
    completed = [trade for trade in trades if trade.realized_pnl is not None]
    returns = daily_returns([(points[0].timestamp.replace(day=1), initial)] +
                            [(point.timestamp, point.equity) for point in points])
    return {
        "strategy": strategy, "period": label,
        "return": points[-1].equity / initial - 1.0,
        "sharpe": sharpe_ratio(returns),
        "max_drawdown": maximum_drawdown([initial] + [point.equity for point in points]),
        "trades": len(completed),
        "exposure": sum(point.aggregate_exposure for point in points) / len(points),
    }


def _evaluate_success(baseline, persistence, matched_spy, period_returns, five_bps_return):
    criteria = {
        "A_persistence_sharpe_exceeds_baseline": persistence["sharpe"] > baseline["sharpe"],
        "B_persistence_sharpe_exceeds_exposure_matched_spy": persistence["sharpe"] > matched_spy["sharpe"],
        "C_drawdown_within_2_percentage_points": persistence["max_drawdown"] >= baseline["max_drawdown"] - .02 - 1e-12,
        "D_return_per_exposure_exceeds_baseline": persistence["return_per_unit_exposure"] > baseline["return_per_unit_exposure"],
        "E_positive_in_2016_2019_and_2020_2024": period_returns["2016-2019"] > 0 and period_returns["2020-2024"] > 0,
        "F_profitable_at_5_bps_per_side": five_bps_return > 0,
    }
    return {"criteria": criteria, "exp007_success": all(criteria.values())}


def _write_csv(path, rows, fieldnames=None):
    with path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=fieldnames or rows[0].keys(), lineterminator="\n")
        writer.writeheader(); writer.writerows(rows)


def run_experiment(*, signals_path=SIGNALS, exp001_summary_path=EXP001, result_dir=RESULT_DIR):
    commit = git_provenance(ROOT, EXPERIMENT_ID)
    if result_dir.exists():
        raise FileExistsError(f"EXP-007 result directory already exists; refusing to overwrite: {result_dir}")
    exp001 = json.loads(exp001_summary_path.read_text(encoding="utf-8"))
    checksums = {"signals_sha256": sha256_file(signals_path),
                 "exp001_summary_sha256": sha256_file(exp001_summary_path)}
    if checksums["signals_sha256"] != exp001.get("signals_sha256"):
        raise ValueError("locked signals differ from EXP-001")
    rows = read_signal_rows(signals_path)
    if any(row.feature.bar.timestamp.astimezone(timezone.utc).year >= 2025 for row in rows):
        raise ValueError("EXP-007 refuses to access observations from 2025 or later")
    prepared = prepare_backtest(rows)
    baseline_config = BacktestConfig(initial_capital=10_000, spread_bps_per_side=2,
                                     slippage_bps_per_side=0, commission_per_order=0)
    baseline = run_prepared_backtest(prepared, baseline_config)
    persistence = run_prepared_backtest(
        prepared, baseline_config,
        signal_overrides=persistence_signal_overrides(prepared),
    )
    baseline_metrics, persistence_metrics = _metrics(baseline), _metrics(persistence)
    buy_hold = _curve_metrics(persistence.buy_and_hold_spy, 10_000, 1.0)
    matched = _curve_metrics(persistence.exposure_matched_spy, 10_000,
                             persistence_metrics["exposure"])
    robustness = []
    robustness_results = {}
    for bps in FRICTION_LEVELS:
        for delayed in (False, True):
            result = run_prepared_backtest(
                prepared, BacktestConfig(initial_capital=10_000,
                                         spread_bps_per_side=bps,
                                         slippage_bps_per_side=0,
                                         commission_per_order=0),
                signal_overrides=persistence_signal_overrides(
                    prepared, additional_execution_delay=delayed),
            )
            record = {"friction_bps_per_side": bps,
                      "additional_aligned_bar_delay": delayed, **_metrics(result)}
            robustness.append(record)
            robustness_results[f"{bps}bps_{'delayed' if delayed else 'normal'}"] = record
    periods = [(str(year), year, year) for year in range(2016, 2025)] + [
        ("2016-2019", 2016, 2019), ("2020-2022", 2020, 2022),
        ("2023-2024", 2023, 2024), ("2020-2024", 2020, 2024),
    ]
    yearly = [_period(result, name, label, start, end)
              for name, result in (("ema_baseline", baseline), ("six_bar_persistence", persistence))
              for label, start, end in periods]
    persistence_period_returns = {row["period"]: row["return"] for row in yearly
                                  if row["strategy"] == "six_bar_persistence"}
    five_bps = next(row for row in robustness if row["friction_bps_per_side"] == 5
                    and not row["additional_aligned_bar_delay"])
    success = _evaluate_success(baseline_metrics, persistence_metrics, matched,
                                persistence_period_returns, five_bps["total_return"])
    summary = {
        "experiment_id": EXPERIMENT_ID, "git_commit": commit, "worktree_clean": True,
        "source_checksums": checksums,
        "persistence_rule": {
            "confirmation_bars": CONFIRMATION_BARS,
            "initial_transition_counts_as_bar": 1,
            "entry": "emit LONG after sixth consecutive aligned LONG signal bar; engine buys next aligned open",
            "failed_confirmation": "reset on CASH and wait for a fresh CASH-to-LONG transition",
            "exit": "original EMA LONG-to-CASH transition; engine sells next aligned open",
            "pyramiding": False,
        },
        "research_disclosure": "Inspired by development-period diagnostics; EXP-007 is development research, not a pristine OOS test.",
        "development_period": ["2016-01-01", "2024-12-31"],
        "baseline_metrics": baseline_metrics, "persistence_metrics": persistence_metrics,
        "buy_and_hold_spy_metrics": buy_hold,
        "persistence_exposure_matched_spy_metrics": matched,
        "success_criteria_preregistered": {
            "A": "Persistence Sharpe > baseline Sharpe",
            "B": "Persistence Sharpe > exposure-matched SPY Sharpe",
            "C": "Persistence drawdown >= baseline drawdown - 0.02",
            "D": "Persistence total_return / exposure > baseline total_return / exposure",
            "E": "Persistence return positive in both 2016-2019 and 2020-2024",
            "F": "Persistence total return positive at 5 bps per side",
        },
        "success_criteria_evaluation": success["criteria"],
        "exp007_success": success["exp007_success"],
        "robustness_results": robustness_results,
    }
    trades = [{"symbol": trade.symbol, "side": trade.side.value,
               "signal_timestamp": trade.signal_timestamp.isoformat(),
               "execution_timestamp": trade.execution_timestamp.isoformat(),
               "execution_price": trade.execution_price, "shares": trade.shares,
               "transaction_cost": trade.transaction_cost, "realized_pnl": trade.realized_pnl}
              for trade in persistence.trades]
    equity = [{"timestamp": point.timestamp.isoformat(), "equity": point.equity,
               "cash": point.cash, "market_value": point.market_value,
               "exposure": point.aggregate_exposure} for point in persistence.equity_curve]
    result_dir.parent.mkdir(parents=True, exist_ok=True)
    staging = result_dir.with_name(f".{result_dir.name}.tmp")
    if staging.exists(): raise FileExistsError(f"staging result directory already exists: {staging}")
    staging.mkdir()
    try:
        _write_csv(staging / "yearly_performance.csv", yearly)
        _write_csv(staging / "robustness.csv", robustness)
        _write_csv(staging / "trades.csv", trades, ("symbol", "side", "signal_timestamp", "execution_timestamp", "execution_price", "shares", "transaction_cost", "realized_pnl"))
        _write_csv(staging / "equity_curve.csv", equity)
        with (staging / "summary.json").open("w", encoding="utf-8", newline="\n") as output:
            json.dump(summary, output, indent=2, sort_keys=True); output.write("\n")
        staging.replace(result_dir)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True); raise
    return summary


def main():
    run_experiment(); print(f"Wrote {EXPERIMENT_ID} results to {RESULT_DIR}")


if __name__ == "__main__": main()
