"""Manually run the locked Phase 1 baseline on the generated signal panel."""

import csv
import json
import shutil
from pathlib import Path

from trading_engine.backtest.engine import BacktestConfig, run_backtest
from trading_engine.backtest.experiment_io import (
    git_provenance,
    read_signal_rows,
    sha256_file,
)
from trading_engine.backtest.metrics import (
    cagr,
    daily_returns,
    maximum_drawdown,
    sharpe_ratio,
    sortino_ratio,
)
from trading_engine.features.ema import EMA_20_PERIOD, EMA_100_PERIOD

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
SOURCE = PROCESSED / "phase1_signals_hourly.csv"
EXPERIMENT_ID = "EXP-001"
RESULT_DIR = ROOT / "results" / "EXP-001-baseline"


def _git_provenance() -> str:
    return git_provenance(ROOT, EXPERIMENT_ID)


def _sha256(path: Path) -> str:
    return sha256_file(path)


def _benchmark_statistics(curve, initial_capital):
    if not curve:
        return {
            "total_return": 0.0, "cagr": None, "sharpe": None,
            "sortino": None, "max_drawdown": 0.0,
        }
    returns = daily_returns(curve)
    return {
        "total_return": curve[-1][1] / initial_capital - 1.0,
        "cagr": cagr(initial_capital, curve[-1][1], curve[0][0], curve[-1][0]),
        "sharpe": sharpe_ratio(returns),
        "sortino": sortino_ratio(returns),
        "max_drawdown": maximum_drawdown(value for _, value in curve),
    }


def _summary(result, *, commit: str, signals_sha256: str) -> dict[str, object]:
    stats = result.portfolio_statistics
    return {
        "experiment_id": EXPERIMENT_ID,
        "git_commit": commit,
        "worktree_clean": True,
        "signals_sha256": signals_sha256,
        "initial_capital": result.config.initial_capital,
        "symbols": ["SPY", "QQQ", "IWM", "DIA"],
        "ema_periods": [EMA_20_PERIOD, EMA_100_PERIOD],
        "spread_bps": result.config.spread_bps_per_side,
        "slippage_bps": result.config.slippage_bps_per_side,
        "commission": result.config.commission_per_order,
        "total_return": stats["total_after_cost_return"],
        "cagr": stats["cagr"],
        "sharpe": stats["sharpe_ratio"],
        "sortino": stats["sortino_ratio"],
        "max_drawdown": stats["maximum_drawdown"],
        "completed_trades": stats["completed_trades"],
        "win_rate": stats["win_rate"],
        "turnover": stats["turnover"],
        "exposure": stats["time_in_market"],
        "transaction_costs": stats["total_transaction_costs"],
        "buy_and_hold_spy_results": _benchmark_statistics(
            result.buy_and_hold_spy, result.config.initial_capital
        ),
        "exposure_matched_spy_results": _benchmark_statistics(
            result.exposure_matched_spy, result.config.initial_capital
        ),
    }


def _write_outputs(result, directory: Path, summary: dict[str, object]) -> None:
    with (directory / "equity_curve.csv").open(
        "w", encoding="utf-8", newline=""
    ) as output:
        writer = csv.writer(output, lineterminator="\n")
        writer.writerow(("timestamp", "equity", "cash", "market_value", "exposure"))
        for point in result.equity_curve:
            writer.writerow((point.timestamp.isoformat(), point.equity, point.cash,
                             point.market_value, point.aggregate_exposure))
    with (directory / "trades.csv").open("w", encoding="utf-8", newline="") as output:
        writer = csv.writer(output, lineterminator="\n")
        writer.writerow(("symbol", "side", "signal_timestamp", "execution_timestamp",
                         "open_price", "execution_price", "shares", "gross_notional",
                         "transaction_cost", "realized_pnl"))
        for trade in result.trades:
            writer.writerow((trade.symbol, trade.side.value, trade.signal_timestamp.isoformat(),
                             trade.execution_timestamp.isoformat(), trade.open_price,
                             trade.execution_price, trade.shares, trade.gross_notional,
                             trade.transaction_cost,
                             "" if trade.realized_pnl is None else trade.realized_pnl))
    with (directory / "summary.json").open(
        "w", encoding="utf-8", newline="\n"
    ) as output:
        json.dump(summary, output, indent=2, sort_keys=True)
        output.write("\n")


def run_experiment(
    *, source_path: Path = SOURCE, result_dir: Path = RESULT_DIR
) -> dict[str, object]:
    """Run and publish EXP-001 only from a clean, identified checkout."""

    # Provenance is deliberately checked before source or result-path access.
    commit = _git_provenance()
    if result_dir.exists():
        raise FileExistsError(
            f"EXP-001 result directory already exists; refusing to overwrite: {result_dir}"
        )
    signals_sha256 = _sha256(source_path)
    result = run_backtest(read_signal_rows(source_path), BacktestConfig())
    summary = _summary(result, commit=commit, signals_sha256=signals_sha256)

    result_dir.parent.mkdir(parents=True, exist_ok=True)
    staging = result_dir.with_name(f".{result_dir.name}.tmp")
    if staging.exists():
        raise FileExistsError(f"staging result directory already exists: {staging}")
    staging.mkdir()
    try:
        _write_outputs(result, staging, summary)
        staging.replace(result_dir)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return summary


def main() -> None:
    summary = run_experiment()
    print(f"Wrote {summary['experiment_id']} results to {RESULT_DIR}")


if __name__ == "__main__":
    main()
