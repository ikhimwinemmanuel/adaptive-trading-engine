"""Run EXP-002 randomized null controls after the implementation is committed."""

import csv
import json
import math
import shutil
from pathlib import Path

from scripts.run_phase1_baseline import (
    _git_provenance as _baseline_git_provenance,
    _sha256,
    read_signal_rows,
)
from trading_engine.backtest.engine import BacktestConfig, run_backtest
from trading_engine.backtest.null_control import randomized_control_rows

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data" / "processed" / "phase1_signals_hourly.csv"
BASELINE_SUMMARY = ROOT / "results" / "EXP-001-baseline" / "summary.json"
RESULT_DIR = ROOT / "results" / "EXP-002-null-control"
EXPERIMENT_ID = "EXP-002"
SIMULATIONS = 1_000
BASE_SEED = 202_502_001
METRICS = ("total_return", "cagr", "sharpe", "sortino", "max_drawdown",
           "exposure", "completed_trades", "transaction_costs")


def _git_provenance() -> str:
    try:
        return _baseline_git_provenance()
    except RuntimeError as error:
        raise RuntimeError(str(error).replace("EXP-001", "EXP-002")) from error


def _quantile(values: list[float], probability: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * probability
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def _distribution(simulations: list[dict[str, float | int | None]]) -> dict[str, object]:
    output = {}
    for metric in METRICS:
        values = [float(row[metric]) for row in simulations if row[metric] is not None]
        output[metric] = ({"median": None, "p05": None, "p95": None, "p99": None}
                          if not values else {
                              "median": _quantile(values, 0.50),
                              "p05": _quantile(values, 0.05),
                              "p95": _quantile(values, 0.95),
                              "p99": _quantile(values, 0.99),
                          })
    return output


def _percentile_rank(value: float, samples: list[dict[str, float | int | None]], metric: str) -> float:
    """Empirical percentage at or below the observed baseline value."""
    values = [float(row[metric]) for row in samples if row[metric] is not None]
    if not values:
        raise ValueError(f"null simulations produced no finite {metric} values")
    return 100.0 * sum(sample <= value for sample in values) / len(values)


def run_experiment(*, source_path: Path = SOURCE, baseline_path: Path = BASELINE_SUMMARY,
                   result_dir: Path = RESULT_DIR, simulations: int = SIMULATIONS,
                   base_seed: int = BASE_SEED) -> dict[str, object]:
    commit = _git_provenance()
    if result_dir.exists():
        raise FileExistsError(f"EXP-002 result directory already exists; refusing to overwrite: {result_dir}")
    if simulations <= 0:
        raise ValueError("simulations must be positive")
    baseline_summary = json.loads(baseline_path.read_text(encoding="utf-8"))
    signals_sha256 = _sha256(source_path)
    if baseline_summary.get("experiment_id") != "EXP-001":
        raise ValueError("baseline summary is not EXP-001")
    if baseline_summary.get("signals_sha256") != signals_sha256:
        raise ValueError("EXP-001 and EXP-002 signal checksums differ")
    rows = read_signal_rows(source_path)
    config = BacktestConfig(initial_capital=10_000.0, spread_bps_per_side=1.0,
                            slippage_bps_per_side=1.0, commission_per_order=0.0)
    baseline_result = run_backtest(rows, config)
    records = []
    for simulation in range(simulations):
        seed = base_seed + simulation
        result = run_backtest(randomized_control_rows(rows, baseline_result, seed=seed), config)
        stats = result.portfolio_statistics
        records.append({
            "simulation": simulation + 1, "seed": seed,
            "total_return": stats["total_after_cost_return"], "cagr": stats["cagr"],
            "sharpe": stats["sharpe_ratio"], "sortino": stats["sortino_ratio"],
            "max_drawdown": stats["maximum_drawdown"], "exposure": stats["time_in_market"],
            "completed_trades": stats["completed_trades"],
            "transaction_costs": stats["total_transaction_costs"],
        })
    distributions = _distribution(records)
    comparison = {
        "exp001_sharpe": baseline_summary["sharpe"],
        "exp001_sharpe_percentile_rank": _percentile_rank(baseline_summary["sharpe"], records, "sharpe"),
        "exp001_total_return": baseline_summary["total_return"],
        "exp001_total_return_percentile_rank": _percentile_rank(baseline_summary["total_return"], records, "total_return"),
        "sharpe_beats_null_p95": baseline_summary["sharpe"] > distributions["sharpe"]["p95"],
        "total_return_beats_null_p95": baseline_summary["total_return"] > distributions["total_return"]["p95"],
        "protocol_threshold": "strictly greater than the null 95th percentile",
    }
    summary = {
        "experiment_id": EXPERIMENT_ID, "git_commit": commit, "worktree_clean": True,
        "signals_sha256": signals_sha256, "number_of_simulations": simulations,
        "random_seed_policy": {"generator": "Python random.Random (MT19937)",
                               "base_seed": base_seed, "simulation_seed": "base_seed + zero_based_index"},
        "configuration": {"symbols": ["SPY", "QQQ", "IWM", "DIA"],
                          "development_period": ["2016-01-01", "2024-12-31"],
                          "bar_timeframe": "1 hour", "ema_periods": [20, 100],
                          "initial_capital_usd": config.initial_capital, "sleeves": 4,
                          "sleeve_weight": 0.25, "execution": "next-bar-open",
                          "spread_bps_per_side": config.spread_bps_per_side,
                          "slippage_bps_per_side": config.slippage_bps_per_side,
                          "commission_per_order_usd": config.commission_per_order,
                          "fx_cost_usd": 0.0, "fractional_shares": True,
                          "leverage": False, "short_selling": False},
        "null_generation": "permute completed holding durations per symbol; randomly redistribute fixed cash bars; preserve terminal censored spell",
        "distributions": distributions, "exp001_comparison": comparison,
    }
    result_dir.parent.mkdir(parents=True, exist_ok=True)
    staging = result_dir.with_name(f".{result_dir.name}.tmp")
    if staging.exists():
        raise FileExistsError(f"staging result directory already exists: {staging}")
    staging.mkdir()
    try:
        with (staging / "simulations.csv").open("w", encoding="utf-8", newline="") as output:
            writer = csv.DictWriter(output, fieldnames=("simulation", "seed") + METRICS, lineterminator="\n")
            writer.writeheader(); writer.writerows(records)
        with (staging / "summary.json").open("w", encoding="utf-8", newline="\n") as output:
            json.dump(summary, output, indent=2, sort_keys=True); output.write("\n")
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
