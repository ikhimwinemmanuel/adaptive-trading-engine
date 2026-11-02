"""Manually run the locked Phase 1 baseline on the generated signal panel."""

import csv
import hashlib
import json
import re
import shutil
import subprocess
from datetime import datetime
from pathlib import Path

from trading_engine.backtest.engine import BacktestConfig, run_backtest
from trading_engine.backtest.metrics import (
    cagr,
    daily_returns,
    maximum_drawdown,
    sharpe_ratio,
    sortino_ratio,
)
from trading_engine.data.alignment import validate_aligned_bars
from trading_engine.data.models import OHLCVBar
from trading_engine.features.ema import EMAFeatureRow, EMA_20_PERIOD, EMA_100_PERIOD
from trading_engine.strategies.ema_baseline import EMABaselineSignalRow, SignalState

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
SOURCE = PROCESSED / "phase1_signals_hourly.csv"
EXPERIMENT_ID = "EXP-001"
RESULT_DIR = ROOT / "results" / "EXP-001-baseline"
FIELDS = (
    "symbol", "timestamp", "open", "high", "low", "close", "volume",
    "ema_20", "ema_100", "signal",
)


def _git_provenance() -> str:
    """Return HEAD or reject any uncommitted tracked-file change."""

    try:
        commit_result = subprocess.run(
            ["git", "rev-parse", "--verify", "HEAD"], cwd=ROOT,
            capture_output=True, text=True, check=False, timeout=5,
        )
        status_result = subprocess.run(
            ["git", "status", "--porcelain=v1", "--untracked-files=no"],
            cwd=ROOT, capture_output=True, text=True, check=False, timeout=5,
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        raise RuntimeError("could not determine Git provenance") from error
    commit = commit_result.stdout.strip().lower()
    if (
        commit_result.returncode != 0
        or status_result.returncode != 0
        or re.fullmatch(r"[0-9a-f]{40,64}", commit) is None
    ):
        raise RuntimeError("could not determine Git provenance")
    changes = [line for line in status_result.stdout.splitlines() if line]
    if changes:
        raise RuntimeError(
            "EXP-001 requires a clean Git worktree; "
            f"uncommitted tracked-file changes: {changes}"
        )
    return commit


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _optional_float(value: str) -> float | None:
    return None if not value.strip() else float(value)


def read_signal_rows(path: Path) -> list[EMABaselineSignalRow]:
    with path.open("r", encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source)
        if reader.fieldnames != list(FIELDS):
            raise ValueError(f"CSV header must be exactly {list(FIELDS)!r}")
        rows = []
        for raw in reader:
            signal = None if not raw["signal"].strip() else SignalState(raw["signal"])
            rows.append(EMABaselineSignalRow(
                feature=EMAFeatureRow(
                    bar=OHLCVBar(
                        raw["symbol"], datetime.fromisoformat(raw["timestamp"]),
                        float(raw["open"]), float(raw["high"]), float(raw["low"]),
                        float(raw["close"]), float(raw["volume"]),
                    ),
                    ema_20=_optional_float(raw["ema_20"]),
                    ema_100=_optional_float(raw["ema_100"]),
                ),
                signal=signal,
            ))
    validate_aligned_bars(row.feature.bar for row in rows)
    return rows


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
