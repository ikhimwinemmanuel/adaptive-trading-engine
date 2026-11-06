"""Run EXP-009 causal inverse-volatility portfolio risk budgeting."""

import csv
import json
import shutil
from datetime import timezone
from pathlib import Path

from trading_engine.backtest.engine import BacktestConfig, prepare_backtest, run_prepared_backtest
from trading_engine.backtest.experiment_io import git_provenance, read_signal_rows, sha256_file
from trading_engine.backtest.metrics import cagr, daily_returns, maximum_drawdown, sharpe_ratio, sortino_ratio
from trading_engine.data.alignment import REQUIRED_SYMBOLS
from trading_engine.risk.risk_budgeting import build_risk_budget_plan, run_risk_budget_backtest
from trading_engine.risk.volatility_sizing import build_volatility_sizing_plan

ROOT = Path(__file__).resolve().parents[1]
SIGNALS = ROOT / "data" / "processed" / "phase1_signals_hourly.csv"
EXP001 = ROOT / "results" / "EXP-001-baseline" / "summary.json"
EXP008 = ROOT / "results" / "EXP-008-volatility-sizing" / "summary.json"
RESULT_DIR = ROOT / "results" / "EXP-009-risk-budgeting"
EXPERIMENT_ID = "EXP-009"


def _metrics(result):
    stats = result.portfolio_statistics; exposure = stats["time_in_market"]
    return {"total_return": stats["total_after_cost_return"], "cagr": stats["cagr"],
            "sharpe": stats["sharpe_ratio"], "sortino": stats["sortino_ratio"],
            "max_drawdown": stats["maximum_drawdown"],
            "completed_ema_regimes": stats["completed_trades"],
            "exposure": exposure, "turnover": stats["turnover"],
            "transaction_costs": stats["total_transaction_costs"],
            "final_equity": result.equity_curve[-1].equity,
            "return_per_unit_exposure": None if exposure == 0 else stats["total_after_cost_return"] / exposure}


def _curve_metrics(curve, initial, exposure):
    returns = daily_returns(curve); final = curve[-1][1]; total = final / initial - 1
    return {"total_return": total, "cagr": cagr(initial, final, curve[0][0], curve[-1][0]),
            "sharpe": sharpe_ratio(returns), "sortino": sortino_ratio(returns),
            "max_drawdown": maximum_drawdown(v for _, v in curve),
            "completed_ema_regimes": None, "exposure": exposure, "turnover": None,
            "transaction_costs": 0.0, "final_equity": final,
            "return_per_unit_exposure": None if exposure == 0 else total / exposure}


def _period(result, strategy, label, start, end):
    points = [p for p in result.equity_curve if start <= p.timestamp.year <= end]
    prior = [p for p in result.equity_curve if p.timestamp.year < start]
    initial = prior[-1].equity if prior else result.config.initial_capital
    returns = daily_returns([(points[0].timestamp.replace(day=1), initial)] +
                            [(p.timestamp, p.equity) for p in points])
    return {"strategy": strategy, "period": label,
            "return": points[-1].equity / initial - 1,
            "sharpe": sharpe_ratio(returns),
            "max_drawdown": maximum_drawdown([initial] + [p.equity for p in points]),
            "exposure": sum(p.aggregate_exposure for p in points) / len(points)}


def _evaluate_success(baseline, exp008, exp009, matched, periods, five_bps):
    criteria = {
        "A_exp009_sharpe_exceeds_exp001": exp009["sharpe"] > baseline["sharpe"],
        "B_exp009_sharpe_exceeds_exp008": exp009["sharpe"] > exp008["sharpe"],
        "C_exp009_drawdown_better_than_exp001": exp009["max_drawdown"] > baseline["max_drawdown"],
        "D_exp009_return_per_exposure_exceeds_exp008": exp009["return_per_unit_exposure"] > exp008["return_per_unit_exposure"],
        "E_exp009_sharpe_exceeds_exposure_matched_spy": exp009["sharpe"] > matched["sharpe"],
        "F_positive_in_2016_2019_and_2020_2024": periods["2016-2019"] > 0 and periods["2020-2024"] > 0,
        "G_profitable_at_5_bps_per_side": five_bps > 0,
    }
    return criteria, all(criteria.values())


def _allocation_statistics(plan, result):
    histories = {
        symbol: [0.0 if point.equity == 0 else point.sleeve_equity[symbol] / point.equity
                 for point in result.equity_curve]
        for symbol in REQUIRED_SYMBOLS
    }
    return {
        "average_number_of_active_symbols": sum(plan.active_symbol_count_by_bar) / len(plan.active_symbol_count_by_bar),
        "average_portfolio_weight_per_symbol": {s: sum(histories[s]) / len(histories[s]) for s in REQUIRED_SYMBOLS},
        "maximum_portfolio_weight_per_symbol": {s: max(histories[s]) for s in REQUIRED_SYMBOLS},
        "number_of_rebalances": sum(
            allocation.signal_bar_index < len(plan.active_symbol_count_by_bar) - 1
            for allocation in plan.allocations),
    }


def _assert_published(actual, expected, label):
    for key in ("total_return", "cagr", "sharpe", "sortino", "max_drawdown",
                "exposure", "turnover", "transaction_costs", "final_equity"):
        if abs(actual[key] - expected[key]) > 1e-12:
            raise AssertionError(f"{label} no longer reproduces {key}")
    expected_count = expected.get("completed_trades", expected.get("completed_ema_regimes"))
    if actual["completed_ema_regimes"] != expected_count:
        raise AssertionError(f"{label} no longer reproduces completed trades")


def _write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader(); writer.writerows(rows)


def run_experiment(*, signals_path=SIGNALS, exp001_path=EXP001,
                   exp008_path=EXP008, result_dir=RESULT_DIR):
    commit = git_provenance(ROOT, EXPERIMENT_ID)
    if result_dir.exists():
        raise FileExistsError(f"EXP-009 result directory already exists; refusing to overwrite: {result_dir}")
    published001 = json.loads(exp001_path.read_text(encoding="utf-8"))
    published008 = json.loads(exp008_path.read_text(encoding="utf-8"))
    checksums = {"signals_sha256": sha256_file(signals_path),
                 "exp001_summary_sha256": sha256_file(exp001_path),
                 "exp008_summary_sha256": sha256_file(exp008_path)}
    if checksums["signals_sha256"] != published001.get("signals_sha256"):
        raise ValueError("locked signals differ from EXP-001")
    rows = read_signal_rows(signals_path)
    if any(r.feature.bar.timestamp.astimezone(timezone.utc).year >= 2025 for r in rows):
        raise ValueError("EXP-009 refuses to access observations from 2025 or later")
    prepared = prepare_backtest(rows); config = BacktestConfig(10_000, 2, 0, 0)
    baseline = run_prepared_backtest(prepared, config)
    exp008_plan = build_volatility_sizing_plan(prepared)
    exp008 = run_prepared_backtest(prepared, config, entry_fractions=exp008_plan.entry_fractions)
    plan = build_risk_budget_plan(prepared)
    exp009 = run_risk_budget_backtest(prepared, plan, config)
    baseline_metrics, exp008_metrics, exp009_metrics = map(_metrics, (baseline, exp008, exp009))
    _assert_published(baseline_metrics, published008["baseline_metrics"], "EXP-001")
    _assert_published(exp008_metrics, published008["volatility_sized_metrics"], "EXP-008")
    matched = _curve_metrics(exp009.exposure_matched_spy, 10_000, exp009_metrics["exposure"])
    buy_hold = _curve_metrics(exp009.buy_and_hold_spy, 10_000, 1.0)

    robustness = []
    for bps in (2, 5, 10):
        for delayed in (False, True):
            stress_plan = build_risk_budget_plan(prepared, additional_signal_bar_delay=delayed)
            result = run_risk_budget_backtest(prepared, stress_plan, BacktestConfig(10_000, bps, 0, 0))
            robustness.append({"friction_bps_per_side": bps,
                               "additional_aligned_bar_delay": delayed, **_metrics(result)})
    periods = [(str(y), y, y) for y in range(2016, 2025)] + [
        ("2016-2019", 2016, 2019), ("2020-2022", 2020, 2022),
        ("2023-2024", 2023, 2024), ("2020-2024", 2020, 2024)]
    yearly = [_period(result, name, label, start, end)
              for name, result in (("exp001_baseline", baseline),
                                   ("exp008_volatility_sizing", exp008),
                                   ("exp009_risk_budgeting", exp009))
              for label, start, end in periods]
    period_returns = {r["period"]: r["return"] for r in yearly
                      if r["strategy"] == "exp009_risk_budgeting"}
    five = next(r for r in robustness if r["friction_bps_per_side"] == 5
                and not r["additional_aligned_bar_delay"])
    criteria, success = _evaluate_success(baseline_metrics, exp008_metrics, exp009_metrics,
                                          matched, period_returns, five["total_return"])
    allocation_stats = _allocation_statistics(plan, exp009)
    allocation_stats["rebalance_turnover"] = exp009.rebalance_turnover
    summary = {
        "experiment_id": EXPERIMENT_ID, "git_commit": commit, "worktree_clean": True,
        "source_checksums": checksums, "development_period": ["2016-01-01", "2024-12-31"],
        "allocation_formula": "(1/annualized_volatility_i) / sum(1/annualized_volatility_active) * (active_symbols/4)",
        "volatility_estimator": "EXP-008: 20 completed-session close-to-close returns, sample standard deviation, sqrt(252); current session excluded",
        "insufficient_or_zero_volatility": "equal weighting across active symbols",
        "rebalance_rule": "only on EMA active-set change; execute next aligned open",
        "baseline_metrics": baseline_metrics, "exp008_metrics": exp008_metrics,
        "exp009_metrics": exp009_metrics, "exp009_exposure_matched_spy_metrics": matched,
        "buy_and_hold_spy_metrics": buy_hold, "allocation_statistics": allocation_stats,
        "robustness_results": robustness, "success_criteria_evaluation": criteria,
        "exp009_success": success,
    }
    allocation_rows = [{"signal_bar_index": a.signal_bar_index,
                        "signal_timestamp": a.signal_timestamp.isoformat(),
                        "active_symbols": "|".join(a.active_symbols),
                        "aggregate_exposure_budget": a.aggregate_exposure_budget,
                        "symbol": s, "annualized_volatility": a.annualized_volatility[s],
                        "target_portfolio_weight": a.target_weights[s]}
                       for a in plan.allocations for s in REQUIRED_SYMBOLS]
    trade_rows = [{"symbol": t.symbol, "side": t.side.value,
                   "signal_timestamp": t.signal_timestamp.isoformat(),
                   "execution_timestamp": t.execution_timestamp.isoformat(),
                   "open_price": t.open_price, "execution_price": t.execution_price,
                   "shares": t.shares, "gross_notional": t.gross_notional,
                   "transaction_cost": t.transaction_cost} for t in exp009.trades]
    equity_rows = [{"timestamp": p.timestamp.isoformat(), "equity": p.equity,
                    "cash": p.cash, "market_value": p.market_value,
                    "exposure": p.aggregate_exposure} for p in exp009.equity_curve]
    result_dir.parent.mkdir(parents=True, exist_ok=True)
    staging = result_dir.with_name(f".{result_dir.name}.tmp")
    if staging.exists(): raise FileExistsError(f"staging directory exists: {staging}")
    staging.mkdir()
    try:
        _write_csv(staging / "yearly_performance.csv", yearly)
        _write_csv(staging / "allocation_history.csv", allocation_rows)
        _write_csv(staging / "robustness.csv", robustness)
        _write_csv(staging / "trades.csv", trade_rows)
        _write_csv(staging / "equity_curve.csv", equity_rows)
        with (staging / "summary.json").open("w", encoding="utf-8", newline="\n") as output:
            json.dump(summary, output, indent=2, sort_keys=True); output.write("\n")
        staging.replace(result_dir)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True); raise
    return summary


def main():
    run_experiment(); print(f"Wrote {EXPERIMENT_ID} results to {RESULT_DIR}")


if __name__ == "__main__": main()
