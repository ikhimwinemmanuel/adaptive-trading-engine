"""Run EXP-006 Ridge entry-quality prediction with frozen walk-forward folds."""

import csv
import json
import math
import shutil
from datetime import datetime, timezone
from pathlib import Path

from trading_engine.analysis.regime_features import build_entry_observations, read_completed_entries
from trading_engine.backtest.engine import BacktestConfig, prepare_backtest, run_prepared_backtest
from trading_engine.backtest.experiment_io import git_provenance, read_signal_rows, sha256_file
from trading_engine.backtest.metrics import cagr, daily_returns, maximum_drawdown, sharpe_ratio, sortino_ratio
from trading_engine.ml.entry_quality import (
    ENTRY_THRESHOLD, MAX_DRAWDOWN_TOLERANCE, RIDGE_ALPHA, evaluate_success,
    pooled_regression_metrics, return_per_unit_exposure,
    quality_prediction_rows, ridge_candidate_decisions, ridge_walk_forward_fit,
)
from trading_engine.ml.walk_forward import (
    BINARY_FEATURES, CATEGORICAL_FEATURES, CONTINUOUS_FEATURES, TEST_YEARS,
    baseline_oos_signal_overrides, build_oos_candidates, gated_signal_overrides,
    predict_candidates, walk_forward_fit,
)

ROOT = Path(__file__).resolve().parents[1]
SIGNALS = ROOT / "data" / "processed" / "phase1_signals_hourly.csv"
EXP001 = ROOT / "results" / "EXP-001-baseline"
EXP004 = ROOT / "results" / "EXP-004-regime-features" / "summary.json"
EXP005 = ROOT / "results" / "EXP-005-walk-forward-ml" / "summary.json"
RESULT_DIR = ROOT / "results" / "EXP-006-entry-quality"
EXPERIMENT_ID = "EXP-006"
OOS_START = datetime(2020, 1, 1, tzinfo=timezone.utc)


def _trading_metrics(result):
    stats = result.portfolio_statistics
    return {
        "total_return": stats["total_after_cost_return"], "cagr": stats["cagr"],
        "sharpe": stats["sharpe_ratio"], "sortino": stats["sortino_ratio"],
        "max_drawdown": stats["maximum_drawdown"],
        "completed_trades": stats["completed_trades"], "win_rate": stats["win_rate"],
        "exposure": stats["time_in_market"],
        "transaction_costs": stats["total_transaction_costs"],
        "final_equity": result.equity_curve[-1].equity,
        "return_per_unit_exposure": return_per_unit_exposure(
            stats["total_after_cost_return"], stats["time_in_market"]),
    }


def _period_row(result, strategy, label, start_year, end_year):
    points = [point for point in result.equity_curve if start_year <= point.timestamp.year <= end_year]
    prior = [point for point in result.equity_curve if point.timestamp.year < start_year]
    initial = prior[-1].equity if prior else 10_000.0
    returns = daily_returns([(points[0].timestamp.replace(day=1), initial)] +
                            [(point.timestamp, point.equity) for point in points])
    trades = [trade for trade in result.trades
              if start_year <= trade.execution_timestamp.year <= end_year]
    completed = [trade for trade in trades if trade.realized_pnl is not None]
    return {
        "strategy": strategy, "period": label,
        "return": points[-1].equity / initial - 1.0,
        "cagr": cagr(initial, points[-1].equity, points[0].timestamp, points[-1].timestamp),
        "sharpe": sharpe_ratio(returns), "sortino": sortino_ratio(returns),
        "max_drawdown": maximum_drawdown([initial] + [point.equity for point in points]),
        "completed_trades": len(completed),
        "win_rate": None if not completed else sum(float(t.realized_pnl) > 0 for t in completed) / len(completed),
        "exposure": sum(point.aggregate_exposure for point in points) / len(points),
        "return_per_unit_exposure": (None if not any(point.aggregate_exposure for point in points)
                                     else (points[-1].equity / initial - 1.0)
                                     / (sum(point.aggregate_exposure for point in points) / len(points))),
        "transaction_costs": sum(trade.transaction_cost for trade in trades),
        "ending_equity": points[-1].equity,
    }


def _write_csv(path, rows, fieldnames=None):
    with path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=fieldnames or rows[0].keys(), lineterminator="\n")
        writer.writeheader(); writer.writerows(rows)


def _assert_exp005_reproduced(recomputed, published):
    for key in ("total_return", "cagr", "sharpe", "sortino", "max_drawdown",
                "completed_trades", "win_rate", "exposure", "transaction_costs",
                "final_equity"):
        actual, expected = recomputed[key], published[key]
        if isinstance(expected, int):
            matches = actual == expected
        elif actual is None or expected is None:
            matches = actual is expected
        else:
            matches = math.isclose(float(actual), float(expected), rel_tol=1e-12, abs_tol=1e-12)
        if not matches:
            raise RuntimeError(
                f"recomputed EXP-005 control does not reproduce {key}: "
                f"expected {expected!r}, got {actual!r}"
            )


def run_experiment(*, signals_path=SIGNALS, exp001_dir=EXP001,
                   exp004_summary_path=EXP004, exp005_summary_path=EXP005,
                   result_dir=RESULT_DIR):
    commit = git_provenance(ROOT, EXPERIMENT_ID)
    if result_dir.exists():
        raise FileExistsError(f"EXP-006 result directory already exists; refusing to overwrite: {result_dir}")
    baseline_path, trades_path = exp001_dir / "summary.json", exp001_dir / "trades.csv"
    exp001 = json.loads(baseline_path.read_text(encoding="utf-8"))
    exp004 = json.loads(exp004_summary_path.read_text(encoding="utf-8"))
    exp005 = json.loads(exp005_summary_path.read_text(encoding="utf-8"))
    checksums = {
        "signals_sha256": sha256_file(signals_path),
        "exp001_trades_sha256": sha256_file(trades_path),
        "exp001_summary_sha256": sha256_file(baseline_path),
        "exp004_summary_sha256": sha256_file(exp004_summary_path),
        "exp005_summary_sha256": sha256_file(exp005_summary_path),
    }
    if checksums["signals_sha256"] != exp001.get("signals_sha256"):
        raise ValueError("locked signals differ from EXP-001")
    if exp004.get("source_checksums", {}).get("signals_sha256") != checksums["signals_sha256"]:
        raise ValueError("EXP-004 signals differ from EXP-006")
    if exp005.get("experiment_id") != "EXP-005":
        raise ValueError("EXP-005 control summary has the wrong experiment ID")
    if exp005.get("source_checksums", {}).get("signals_sha256") != checksums["signals_sha256"]:
        raise ValueError("EXP-005 control and EXP-006 signals differ")
    rows = read_signal_rows(signals_path)
    if any(row.feature.bar.timestamp.astimezone(timezone.utc).year >= 2025 for row in rows):
        raise ValueError("EXP-006 refuses to access observations from 2025 or later")
    entries = read_completed_entries(trades_path)
    observations = build_entry_observations(rows, entries)
    ridge_folds, ridge_predictions, ridge_models = ridge_walk_forward_fit(observations, entries)
    _, _, logistic_models = walk_forward_fit(observations, entries)
    candidates = build_oos_candidates(rows, start=OOS_START)
    ridge_decisions = ridge_candidate_decisions(candidates, ridge_models)
    logistic_decisions = predict_candidates(candidates, logistic_models)
    oos_rows = [row for row in rows if row.feature.bar.timestamp.astimezone(timezone.utc) >= OOS_START]
    prepared = prepare_backtest(oos_rows)
    config = BacktestConfig(initial_capital=10_000, spread_bps_per_side=1,
                            slippage_bps_per_side=1, commission_per_order=0)
    baseline = run_prepared_backtest(prepared, config,
                                     signal_overrides=baseline_oos_signal_overrides(prepared))
    logistic = run_prepared_backtest(prepared, config,
                                     signal_overrides=gated_signal_overrides(prepared, logistic_decisions))
    ridge = run_prepared_backtest(prepared, config,
                                  signal_overrides=gated_signal_overrides(prepared, ridge_decisions))
    trading = {"ema_baseline": _trading_metrics(baseline),
               "exp005_logistic": _trading_metrics(logistic),
               "exp006_ridge": _trading_metrics(ridge)}
    published_exp005_metrics = exp005.get("filtered_trading_metrics")
    if not isinstance(published_exp005_metrics, dict):
        raise ValueError("EXP-005 summary lacks filtered trading metrics")
    _assert_exp005_reproduced(trading["exp005_logistic"], published_exp005_metrics)
    pooled = pooled_regression_metrics(ridge_predictions)
    periods = [(str(year), year, year) for year in TEST_YEARS] + [("2020-2022", 2020, 2022), ("2023-2024", 2023, 2024)]
    yearly = [_period_row(result, name, label, start, end)
              for name, result in (("ema_baseline", baseline), ("exp005_logistic", logistic), ("exp006_ridge", ridge))
              for label, start, end in periods]
    ridge_yearly = {int(row["period"]): row["sharpe"] for row in yearly
                    if row["strategy"] == "exp006_ridge" and "-" not in row["period"]}
    ema_yearly = {int(row["period"]): row["sharpe"] for row in yearly
                  if row["strategy"] == "ema_baseline" and "-" not in row["period"]}
    success = evaluate_success(trading["exp006_ridge"], trading["ema_baseline"],
                               pooled, ridge_yearly, ema_yearly)
    summary = {
        "experiment_id": EXPERIMENT_ID, "git_commit": commit, "worktree_clean": True,
        "source_checksums": checksums,
        "model_configuration": {"estimator": "sklearn.linear_model.Ridge",
                                "alpha": RIDGE_ALPHA, "fit_intercept": True,
                                "hyperparameter_search": False,
                                "preprocessing": "training-fold StandardScaler + passthrough binary + OneHotEncoder(handle_unknown=ignore)"},
        "features": {"continuous": list(CONTINUOUS_FEATURES), "binary": list(BINARY_FEATURES),
                     "categorical": list(CATEGORICAL_FEATURES)},
        "target_definition": "completed EXP-001 net_trade_return",
        "entry_threshold": {"operator": ">", "value": ENTRY_THRESHOLD},
        "walk_forward_folds": [{"train": f"completed exits before {year}-01-01", "test_year": year}
                               for year in TEST_YEARS],
        "pooled_oos_regression_metrics": pooled,
        "trading_metrics": trading,
        "comparison_against_ema": {key: trading["exp006_ridge"][key] - trading["ema_baseline"][key]
                                   for key in ("total_return", "cagr", "sharpe", "max_drawdown", "exposure")},
        "comparison_against_exp005": {"published_exp005_summary": str(exp005_summary_path),
                                      "published_filtered_metrics": exp005.get("filtered_trading_metrics"),
                                      "recomputed_logistic_metrics": trading["exp005_logistic"]},
        "success_criteria_preregistered": {
            "A": "Ridge Sharpe > EMA baseline Sharpe",
            "B": f"Ridge max drawdown >= EMA max drawdown - {MAX_DRAWDOWN_TOLERANCE}",
            "C": "Ridge total return or total_return / exposure exceeds EMA",
            "D": "pooled OOS Spearman correlation > 0",
            "E": "Ridge Sharpe exceeds EMA Sharpe in at least 2 of 5 OOS years",
        },
        "success_criteria_evaluation": success["criteria"],
        "exp006_success": success["exp006_success"],
        "success_criteria_details": {key: value for key, value in success.items()
                                     if key not in {"criteria", "exp006_success"}},
        "multiple_testing_disclosure": "EXP-005 binary classification and EXP-006 return regression are separate attempted ML hypotheses; EXP-005 underperformed and is retained as the control.",
        "leakage_protections": [
            "fresh preprocessing and Ridge model fitted per fold",
            "training trade exit must precede test-year boundary",
            "target values never enter feature matrices",
            "causal signal-bar features only; no post-entry inputs",
            "all strategies share fresh-cash OOS boundary normalization",
            "rejected regimes cannot re-enter before CASH",
            "2025 and later timestamps are rejected",
        ],
    }
    trades = [{"symbol": t.symbol, "side": t.side.value, "signal_timestamp": t.signal_timestamp.isoformat(),
               "execution_timestamp": t.execution_timestamp.isoformat(), "execution_price": t.execution_price,
               "shares": t.shares, "transaction_cost": t.transaction_cost, "realized_pnl": t.realized_pnl}
              for t in ridge.trades]
    equity = [{"timestamp": p.timestamp.isoformat(), "equity": p.equity, "cash": p.cash,
               "market_value": p.market_value, "exposure": p.aggregate_exposure} for p in ridge.equity_curve]
    result_dir.parent.mkdir(parents=True, exist_ok=True)
    staging = result_dir.with_name(f".{result_dir.name}.tmp")
    if staging.exists(): raise FileExistsError(f"staging result directory already exists: {staging}")
    staging.mkdir()
    try:
        _write_csv(staging / "fold_metrics.csv", ridge_folds)
        _write_csv(staging / "predictions.csv", quality_prediction_rows(ridge_predictions))
        _write_csv(staging / "yearly_performance.csv", yearly)
        _write_csv(staging / "filtered_trades.csv", trades, ("symbol", "side", "signal_timestamp", "execution_timestamp", "execution_price", "shares", "transaction_cost", "realized_pnl"))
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
