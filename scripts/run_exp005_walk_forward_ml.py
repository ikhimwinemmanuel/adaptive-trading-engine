"""Run the frozen EXP-005 annual walk-forward logistic entry gate."""

import csv
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

from trading_engine.analysis.regime_features import build_entry_observations, read_completed_entries
from trading_engine.backtest.engine import (
    BacktestConfig, prepare_backtest, run_prepared_backtest,
)
from trading_engine.backtest.experiment_io import git_provenance, read_signal_rows, sha256_file
from trading_engine.backtest.metrics import daily_returns, sharpe_ratio, sortino_ratio
from trading_engine.ml.walk_forward import (
    BINARY_FEATURES, CATEGORICAL_FEATURES, CONTINUOUS_FEATURES, RANDOM_STATE,
    TEST_YEARS, THRESHOLD, baseline_oos_signal_overrides, build_oos_candidates, gated_signal_overrides,
    pooled_metrics, predict_candidates, prediction_rows, walk_forward_fit,
)

ROOT = Path(__file__).resolve().parents[1]
SIGNALS = ROOT / "data" / "processed" / "phase1_signals_hourly.csv"
EXP001 = ROOT / "results" / "EXP-001-baseline"
EXP004 = ROOT / "results" / "EXP-004-regime-features" / "summary.json"
RESULT_DIR = ROOT / "results" / "EXP-005-walk-forward-ml"
EXPERIMENT_ID = "EXP-005"
OOS_START = datetime(2020, 1, 1, tzinfo=timezone.utc)


def _metrics(result) -> dict[str, object]:
    stats = result.portfolio_statistics
    return {
        "total_return": stats["total_after_cost_return"], "cagr": stats["cagr"],
        "sharpe": stats["sharpe_ratio"], "sortino": stats["sortino_ratio"],
        "max_drawdown": stats["maximum_drawdown"],
        "completed_trades": stats["completed_trades"], "win_rate": stats["win_rate"],
        "exposure": stats["time_in_market"],
        "transaction_costs": stats["total_transaction_costs"],
        "final_equity": result.equity_curve[-1].equity,
    }


def _yearly(result, strategy: str) -> list[dict[str, object]]:
    output = []
    for year in TEST_YEARS:
        points = [point for point in result.equity_curve if point.timestamp.year == year]
        if not points:
            continue
        start_equity = points[0].equity
        peak, drawdown = start_equity, 0.0
        for point in points:
            peak = max(peak, point.equity)
            drawdown = min(drawdown, point.equity / peak - 1.0)
        trades = [trade for trade in result.trades if trade.execution_timestamp.year == year]
        completed = [trade for trade in trades if trade.realized_pnl is not None]
        returns = daily_returns((point.timestamp, point.equity) for point in points)
        output.append({
            "strategy": strategy, "year": year,
            "return": points[-1].equity / start_equity - 1.0,
            "max_drawdown": drawdown,
            "sharpe": sharpe_ratio(returns), "sortino": sortino_ratio(returns),
            "completed_trades": len(completed),
            "win_rate": (None if not completed else
                         sum(float(trade.realized_pnl) > 0 for trade in completed) / len(completed)),
            "exposure": sum(point.aggregate_exposure for point in points) / len(points),
            "transaction_costs": sum(trade.transaction_cost for trade in trades),
            "ending_equity": points[-1].equity,
        })
    return output


def _write_csv(path: Path, rows: list[dict[str, object]],
               fieldnames=None) -> None:
    if not rows and fieldnames is None:
        raise ValueError(f"cannot infer columns for empty output: {path.name}")
    with path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=fieldnames or rows[0].keys(), lineterminator="\n")
        writer.writeheader(); writer.writerows(rows)


def run_experiment(*, signals_path: Path = SIGNALS, exp001_dir: Path = EXP001,
                   exp004_summary_path: Path = EXP004,
                   result_dir: Path = RESULT_DIR) -> dict[str, object]:
    commit = git_provenance(ROOT, EXPERIMENT_ID)
    if result_dir.exists():
        raise FileExistsError(f"EXP-005 result directory already exists; refusing to overwrite: {result_dir}")
    baseline_path = exp001_dir / "summary.json"
    trades_path = exp001_dir / "trades.csv"
    baseline_summary = json.loads(baseline_path.read_text(encoding="utf-8"))
    exp004_summary = json.loads(exp004_summary_path.read_text(encoding="utf-8"))
    checksums = {
        "signals_sha256": sha256_file(signals_path),
        "exp001_trades_sha256": sha256_file(trades_path),
        "exp001_summary_sha256": sha256_file(baseline_path),
        "exp004_summary_sha256": sha256_file(exp004_summary_path),
    }
    if checksums["signals_sha256"] != baseline_summary.get("signals_sha256"):
        raise ValueError("locked signal checksum differs from EXP-001")
    if exp004_summary.get("source_checksums", {}).get("signals_sha256") != checksums["signals_sha256"]:
        raise ValueError("EXP-004 and EXP-005 signal checksums differ")
    all_rows = read_signal_rows(signals_path)
    if any(row.feature.bar.timestamp.astimezone(timezone.utc).year >= 2025 for row in all_rows):
        raise ValueError("EXP-005 refuses to access observations from 2025 or later")
    entries = read_completed_entries(trades_path)
    observations = build_entry_observations(all_rows, entries)
    fold_rows, predictions, models = walk_forward_fit(observations, entries)
    candidates = build_oos_candidates(all_rows, start=OOS_START)
    decisions = predict_candidates(candidates, models)
    oos_rows = [row for row in all_rows
                if row.feature.bar.timestamp.astimezone(timezone.utc) >= OOS_START]
    prepared = prepare_backtest(oos_rows)
    config = BacktestConfig(initial_capital=10_000, spread_bps_per_side=1,
                            slippage_bps_per_side=1, commission_per_order=0)
    baseline = run_prepared_backtest(
        prepared, config, signal_overrides=baseline_oos_signal_overrides(prepared),
    )
    filtered = run_prepared_backtest(
        prepared, config, signal_overrides=gated_signal_overrides(prepared, decisions),
    )
    baseline_metrics, filtered_metrics = _metrics(baseline), _metrics(filtered)
    differences = {name: filtered_metrics[name] - baseline_metrics[name]
                   for name in ("total_return", "cagr", "sharpe", "max_drawdown", "exposure")}
    summary = {
        "experiment_id": EXPERIMENT_ID, "git_commit": commit, "worktree_clean": True,
        "source_checksums": checksums,
        "model_configuration": {
            "estimator": "sklearn.linear_model.LogisticRegression", "penalty": "l2",
            "C": 1.0, "max_iter": 2000, "random_state": RANDOM_STATE,
            "class_weight": None,
            "pipeline": "StandardScaler continuous; passthrough binary; OneHotEncoder symbol",
        },
        "features": {"continuous": list(CONTINUOUS_FEATURES),
                     "binary": list(BINARY_FEATURES),
                     "categorical": list(CATEGORICAL_FEATURES)},
        "target_definition": "profitable_trade = completed EXP-001 net P&L > 0",
        "classification_threshold": THRESHOLD,
        "walk_forward_folds": [
            {"train": f"completed exits before {year}-01-01", "test_year": year}
            for year in TEST_YEARS
        ],
        "pooled_oos_classification_metrics": pooled_metrics(predictions),
        "filtered_trading_metrics": filtered_metrics,
        "same_period_ema_baseline_metrics": baseline_metrics,
        "ml_minus_baseline": differences,
        "oos_period": ["2020-01-01", "2024-12-31"],
        "leakage_protections": [
            "fresh sklearn preprocessing and estimator fitted per annual fold",
            "training labels require trade exit strictly before test-year start",
            "test-year outcomes are excluded from fitting",
            "features are causal EXP-004 signal-bar features only",
            "rejected entries remain cash until the next CASH-to-LONG regime",
            "both OOS strategies start with fresh cash and suppress a LONG regime active at the boundary",
            "2025 and later timestamps are rejected",
        ],
    }
    yearly = _yearly(filtered, "ml_filtered") + _yearly(baseline, "ema_baseline")
    trade_rows = [{
        "symbol": trade.symbol, "side": trade.side.value,
        "signal_timestamp": trade.signal_timestamp.isoformat(),
        "execution_timestamp": trade.execution_timestamp.isoformat(),
        "execution_price": trade.execution_price, "shares": trade.shares,
        "transaction_cost": trade.transaction_cost, "realized_pnl": trade.realized_pnl,
    } for trade in filtered.trades]
    equity_rows = [{"timestamp": point.timestamp.isoformat(), "equity": point.equity,
                    "cash": point.cash, "market_value": point.market_value,
                    "exposure": point.aggregate_exposure} for point in filtered.equity_curve]
    result_dir.parent.mkdir(parents=True, exist_ok=True)
    staging = result_dir.with_name(f".{result_dir.name}.tmp")
    if staging.exists(): raise FileExistsError(f"staging result directory already exists: {staging}")
    staging.mkdir()
    try:
        _write_csv(staging / "fold_metrics.csv", fold_rows)
        _write_csv(staging / "predictions.csv", prediction_rows(predictions))
        _write_csv(staging / "yearly_performance.csv", yearly)
        _write_csv(staging / "filtered_trades.csv", trade_rows, (
            "symbol", "side", "signal_timestamp", "execution_timestamp",
            "execution_price", "shares", "transaction_cost", "realized_pnl",
        ))
        _write_csv(staging / "equity_curve.csv", equity_rows)
        with (staging / "summary.json").open("w", encoding="utf-8", newline="\n") as output:
            json.dump(summary, output, indent=2, sort_keys=True); output.write("\n")
        staging.replace(result_dir)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True); raise
    return summary


def main() -> None:
    run_experiment()
    print(f"Wrote {EXPERIMENT_ID} results to {RESULT_DIR}")


if __name__ == "__main__": main()
