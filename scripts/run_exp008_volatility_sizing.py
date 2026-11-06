"""Run EXP-008 causal volatility-based position sizing diagnostics."""

import csv
import json
import shutil
from datetime import timezone
from pathlib import Path
from statistics import median

from trading_engine.backtest.engine import BacktestConfig, prepare_backtest, run_prepared_backtest
from trading_engine.backtest.experiment_io import git_provenance, read_signal_rows, sha256_file
from trading_engine.backtest.metrics import cagr, daily_returns, maximum_drawdown, sharpe_ratio, sortino_ratio
from trading_engine.risk.volatility_sizing import (
    LOOKBACK_DAILY_RETURNS, TARGET_ANNUALIZED_VOLATILITY,
    build_volatility_sizing_plan,
)

ROOT = Path(__file__).resolve().parents[1]
SIGNALS = ROOT / "data" / "processed" / "phase1_signals_hourly.csv"
EXP001 = ROOT / "results" / "EXP-001-baseline" / "summary.json"
RESULT_DIR = ROOT / "results" / "EXP-008-volatility-sizing"
EXPERIMENT_ID = "EXP-008"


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
    returns = daily_returns(curve); final = curve[-1][1]
    total_return = final / initial - 1.0
    return {
        "total_return": total_return, "cagr": cagr(initial, final, curve[0][0], curve[-1][0]),
        "sharpe": sharpe_ratio(returns), "sortino": sortino_ratio(returns),
        "max_drawdown": maximum_drawdown(value for _, value in curve),
        "completed_trades": None, "win_rate": None, "exposure": exposure,
        "turnover": None, "transaction_costs": 0.0, "final_equity": final,
        "return_per_unit_exposure": None if exposure == 0 else total_return / exposure,
    }


def _period(result, strategy, label, start_year, end_year):
    points = [p for p in result.equity_curve if start_year <= p.timestamp.year <= end_year]
    prior = [p for p in result.equity_curve if p.timestamp.year < start_year]
    initial = prior[-1].equity if prior else result.config.initial_capital
    trades = [t for t in result.trades if start_year <= t.execution_timestamp.year <= end_year]
    completed = [t for t in trades if t.realized_pnl is not None]
    returns = daily_returns([(points[0].timestamp.replace(day=1), initial)] +
                            [(p.timestamp, p.equity) for p in points])
    return {"strategy": strategy, "period": label,
            "return": points[-1].equity / initial - 1.0,
            "sharpe": sharpe_ratio(returns),
            "max_drawdown": maximum_drawdown([initial] + [p.equity for p in points]),
            "trades": len(completed),
            "exposure": sum(p.aggregate_exposure for p in points) / len(points)}


def _evaluate_success(baseline, sized, matched, period_returns, five_bps_return):
    criteria = {
        "A_sized_sharpe_exceeds_baseline": sized["sharpe"] > baseline["sharpe"],
        "B_sized_drawdown_better_than_baseline": sized["max_drawdown"] > baseline["max_drawdown"],
        "C_return_per_exposure_exceeds_baseline": sized["return_per_unit_exposure"] > baseline["return_per_unit_exposure"],
        "D_positive_in_2016_2019_and_2020_2024": period_returns["2016-2019"] > 0 and period_returns["2020-2024"] > 0,
        "E_profitable_at_5_bps_per_side": five_bps_return > 0,
        "F_sized_sharpe_exceeds_exposure_matched_spy": sized["sharpe"] > matched["sharpe"],
    }
    return criteria, all(criteria.values())


def _write_csv(path, rows, fieldnames=None):
    with path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=fieldnames or rows[0].keys(), lineterminator="\n")
        writer.writeheader(); writer.writerows(rows)


def run_experiment(*, signals_path=SIGNALS, exp001_summary_path=EXP001, result_dir=RESULT_DIR):
    commit = git_provenance(ROOT, EXPERIMENT_ID)
    if result_dir.exists():
        raise FileExistsError(f"EXP-008 result directory already exists; refusing to overwrite: {result_dir}")
    exp001 = json.loads(exp001_summary_path.read_text(encoding="utf-8"))
    checksums = {"signals_sha256": sha256_file(signals_path),
                 "exp001_summary_sha256": sha256_file(exp001_summary_path)}
    if checksums["signals_sha256"] != exp001.get("signals_sha256"):
        raise ValueError("locked signals differ from EXP-001")
    rows = read_signal_rows(signals_path)
    if any(row.feature.bar.timestamp.astimezone(timezone.utc).year >= 2025 for row in rows):
        raise ValueError("EXP-008 refuses to access observations from 2025 or later")
    prepared = prepare_backtest(rows)
    config = BacktestConfig(10_000, 2, 0, 0)
    baseline = run_prepared_backtest(prepared, config)
    plan = build_volatility_sizing_plan(prepared)
    sized = run_prepared_backtest(prepared, config, entry_fractions=plan.entry_fractions)
    baseline_metrics, sized_metrics = _metrics(baseline), _metrics(sized)
    buy_hold = _curve_metrics(sized.buy_and_hold_spy, 10_000, 1.0)
    matched = _curve_metrics(sized.exposure_matched_spy, 10_000, sized_metrics["exposure"])

    robustness = []
    robustness_results = {}
    for bps in (2, 5, 10):
        result = run_prepared_backtest(
            prepared, BacktestConfig(10_000, bps, 0, 0), entry_fractions=plan.entry_fractions)
        record = {"friction_bps_per_side": bps, "additional_aligned_bar_delay": False,
                  **_metrics(result)}
        robustness.append(record); robustness_results[f"{bps}bps_normal"] = record
    delayed_plan = build_volatility_sizing_plan(prepared, additional_signal_bar_delay=True)
    delayed_result = run_prepared_backtest(
        prepared, config, signal_overrides=delayed_plan.signal_overrides,
        entry_fractions=delayed_plan.entry_fractions)
    delayed_record = {"friction_bps_per_side": 2, "additional_aligned_bar_delay": True,
                      **_metrics(delayed_result)}
    robustness.append(delayed_record); robustness_results["2bps_delayed"] = delayed_record

    periods = [(str(year), year, year) for year in range(2016, 2025)] + [
        ("2016-2019", 2016, 2019), ("2020-2022", 2020, 2022),
        ("2023-2024", 2023, 2024)]
    yearly = [_period(result, name, label, start, end)
              for name, result in (("ema_baseline", baseline), ("volatility_sized", sized))
              for label, start, end in periods]
    period_returns = {
        "2016-2019": next(row["return"] for row in yearly
                          if row["strategy"] == "volatility_sized" and row["period"] == "2016-2019"),
        "2020-2024": _period(sized, "volatility_sized", "2020-2024", 2020, 2024)["return"],
    }
    five = next(row for row in robustness if row["friction_bps_per_side"] == 5)
    criteria, success = _evaluate_success(
        baseline_metrics, sized_metrics, matched, period_returns, five["total_return"])
    fractions = [p.position_fraction for p in plan.positions]
    sizing_stats = {
        "entries": len(fractions), "warmup_entries": sum(p.warmup for p in plan.positions),
        "average_position_fraction": sum(fractions) / len(fractions),
        "median_position_fraction": median(fractions),
        "minimum_position_fraction": min(fractions),
        "entries_below_full_size": sum(f < 1.0 for f in fractions),
        "fraction_of_entries_scaled_below_100_percent": (
            sum(f < 1.0 for f in fractions) / len(fractions)),
    }
    summary = {
        "experiment_id": EXPERIMENT_ID, "git_commit": commit, "worktree_clean": True,
        "source_checksums": checksums, "development_period": ["2016-01-01", "2024-12-31"],
        "sizing_rule": {
            "daily_return_source": "close-to-close returns from aligned hourly session closes",
            "lookback_completed_session_returns": LOOKBACK_DAILY_RETURNS,
            "completed_closes_required": LOOKBACK_DAILY_RETURNS + 1,
            "sample_standard_deviation": True, "annualization": "sqrt(252)",
            "target_annualized_volatility": TARGET_ANNUALIZED_VOLATILITY,
            "formula": "min(1, 0.15 / annualized_volatility)",
            "warmup": "full fraction", "frozen_at_entry": True,
            "current_session_excluded": True, "leverage": False,
        },
        "baseline_metrics": baseline_metrics, "volatility_sized_metrics": sized_metrics,
        "buy_and_hold_spy_metrics": buy_hold, "sized_exposure_matched_spy_metrics": matched,
        "position_sizing_statistics": sizing_stats,
        "success_criteria_evaluation": criteria, "exp008_success": success,
        "robustness_results": robustness_results,
    }
    position_rows = [{"symbol": p.symbol, "signal_bar_index": p.signal_bar_index,
                      "signal_timestamp": p.signal_timestamp.isoformat(),
                      "annualized_volatility": p.annualized_volatility,
                      "position_fraction": p.position_fraction, "warmup": p.warmup}
                     for p in plan.positions]
    trades = [{"symbol": t.symbol, "side": t.side.value,
               "signal_timestamp": t.signal_timestamp.isoformat(),
               "execution_timestamp": t.execution_timestamp.isoformat(),
               "execution_price": t.execution_price, "shares": t.shares,
               "transaction_cost": t.transaction_cost, "realized_pnl": t.realized_pnl}
              for t in sized.trades]
    equity = [{"timestamp": p.timestamp.isoformat(), "equity": p.equity, "cash": p.cash,
               "market_value": p.market_value, "exposure": p.aggregate_exposure}
              for p in sized.equity_curve]
    result_dir.parent.mkdir(parents=True, exist_ok=True)
    staging = result_dir.with_name(f".{result_dir.name}.tmp")
    if staging.exists(): raise FileExistsError(f"staging result directory already exists: {staging}")
    staging.mkdir()
    try:
        _write_csv(staging / "yearly_performance.csv", yearly)
        _write_csv(staging / "position_sizes.csv", position_rows)
        _write_csv(staging / "robustness.csv", robustness)
        _write_csv(staging / "trades.csv", trades)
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
