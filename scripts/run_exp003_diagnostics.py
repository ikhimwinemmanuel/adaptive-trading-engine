"""Run EXP-003 diagnostics from published EXP-001 artifacts only."""

import csv
import json
import math
import shutil
from pathlib import Path

from trading_engine.analysis.baseline_diagnostics import (
    cost_sensitivity, holding_duration_diagnostics, pair_round_trips,
    per_symbol_diagnostics, portfolio_trade_diagnostics, read_equity,
    read_orders, yearly_diagnostics,
)
from trading_engine.backtest.experiment_io import (
    git_provenance, read_signal_rows, sha256_file,
)

ROOT = Path(__file__).resolve().parents[1]
BASELINE_DIR = ROOT / "results" / "EXP-001-baseline"
SOURCE = ROOT / "data" / "processed" / "phase1_signals_hourly.csv"
RESULT_DIR = ROOT / "results" / "EXP-003-baseline-diagnostics"
EXPERIMENT_ID = "EXP-003"


def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        raise ValueError(f"cannot write empty diagnostic table: {path.name}")
    with path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _assert_baseline_reproduced(row: dict[str, object], baseline: dict[str, object]) -> None:
    fields = {
        "total_return": "total_return", "cagr": "cagr",
        "max_drawdown": "max_drawdown", "sharpe": "sharpe",
        "sortino": "sortino", "total_transaction_costs": "transaction_costs",
        "completed_trades": "completed_trades",
    }
    for actual_key, expected_key in fields.items():
        actual, expected = row[actual_key], baseline[expected_key]
        if isinstance(expected, int):
            matches = actual == expected
        elif actual is None or expected is None:
            matches = actual is expected
        else:
            matches = math.isclose(float(actual), float(expected), rel_tol=1e-12, abs_tol=1e-12)
        if not matches:
            raise RuntimeError(
                f"2-bps cost sensitivity does not reproduce EXP-001 {expected_key}: "
                f"expected {expected!r}, got {actual!r}"
            )


def run_experiment(*, baseline_dir: Path = BASELINE_DIR, source_path: Path = SOURCE,
                   result_dir: Path = RESULT_DIR) -> dict[str, object]:
    # Must occur before any baseline or output access.
    commit = git_provenance(ROOT, EXPERIMENT_ID)
    if result_dir.exists():
        raise FileExistsError(f"EXP-003 result directory already exists; refusing to overwrite: {result_dir}")
    baseline = json.loads((baseline_dir / "summary.json").read_text(encoding="utf-8"))
    if baseline.get("experiment_id") != "EXP-001":
        raise ValueError("baseline summary is not EXP-001")
    if baseline.get("symbols") != ["SPY", "QQQ", "IWM", "DIA"]:
        raise ValueError("EXP-001 symbol universe does not match the locked baseline")
    if float(baseline.get("initial_capital", 0)) != 10_000.0:
        raise ValueError("EXP-001 initial capital is not the locked $10,000")
    signals_sha256 = sha256_file(source_path)
    if signals_sha256 != baseline.get("signals_sha256"):
        raise ValueError("EXP-001 summary and signal panel checksums differ")
    signal_rows = read_signal_rows(source_path)
    orders = read_orders(baseline_dir / "trades.csv")
    equity = read_equity(baseline_dir / "equity_curve.csv")
    trades = pair_round_trips(orders)
    initial = float(baseline["initial_capital"])
    per_symbol = per_symbol_diagnostics(trades)
    yearly = yearly_diagnostics(equity, orders, trades, initial)
    holding = holding_duration_diagnostics(trades, initial)
    sensitivity = cost_sensitivity(signal_rows, initial)
    baseline_cost = next(row for row in sensitivity if row["bps_per_side"] == 2)
    _assert_baseline_reproduced(baseline_cost, baseline)
    summary = {
        "experiment_id": EXPERIMENT_ID,
        "git_commit": commit,
        "worktree_clean": True,
        "signals_sha256": signals_sha256,
        "exp001_reference": {
            "experiment_id": "EXP-001", "result_directory": str(baseline_dir),
            "git_commit": baseline["git_commit"],
        },
        "configuration": {
            "input_policy": "published EXP-001 artifacts; locked signal panel used only for full-engine cost sensitivity",
            "symbols": baseline["symbols"], "analysis_end": "2024-12-31",
            "ema_periods": baseline["ema_periods"],
            "baseline_all_in_bps_per_side": baseline["spread_bps"] + baseline["slippage_bps"],
            "cost_sensitivity_bps_per_side": [0, 1, 2, 5, 10],
            "cost_sensitivity_scope": "full existing backtest engine rerun over unchanged EXP-001 signals",
            "holding_duration_units": "elapsed hours",
            "minimum_daily_returns_for_yearly_sharpe": 20,
            "year_boundary_timezone": "UTC",
        },
        "portfolio_trade_diagnostics": portfolio_trade_diagnostics(trades),
        "positive_contributors": {
            "symbols": [row["symbol"] for row in per_symbol if row["cumulative_net_pnl"] > 0],
            "calendar_years": [row["year"] for row in yearly if row["return"] > 0],
        },
        "negative_contributors": {
            "symbols": [row["symbol"] for row in per_symbol if row["cumulative_net_pnl"] < 0],
            "calendar_years": [row["year"] for row in yearly if row["return"] < 0],
        },
    }
    result_dir.parent.mkdir(parents=True, exist_ok=True)
    staging = result_dir.with_name(f".{result_dir.name}.tmp")
    if staging.exists():
        raise FileExistsError(f"staging result directory already exists: {staging}")
    staging.mkdir()
    try:
        _write_csv(staging / "per_symbol.csv", per_symbol)
        _write_csv(staging / "yearly.csv", yearly)
        _write_csv(staging / "holding_duration.csv", holding)
        _write_csv(staging / "cost_sensitivity.csv", sensitivity)
        with (staging / "summary.json").open("w", encoding="utf-8", newline="\n") as output:
            json.dump(summary, output, indent=2, sort_keys=True)
            output.write("\n")
        staging.replace(result_dir)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return summary


def main() -> None:
    run_experiment()
    print(f"Wrote {EXPERIMENT_ID} results to {RESULT_DIR}")


if __name__ == "__main__":
    main()
