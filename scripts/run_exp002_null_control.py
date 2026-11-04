"""Run EXP-002 randomized null controls after the implementation is committed."""

import csv
import json
import math
import os
import shutil
from pathlib import Path

from trading_engine.backtest.experiment_io import (
    git_provenance,
    read_signal_rows,
    sha256_file,
)
from trading_engine.backtest.engine import (
    BacktestConfig,
    prepare_backtest,
    run_prepared_backtest,
)
from trading_engine.backtest.null_control import (
    prepare_null_control,
    randomized_control_signals,
)

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data" / "processed" / "phase1_signals_hourly.csv"
BASELINE_SUMMARY = ROOT / "results" / "EXP-001-baseline" / "summary.json"
RESULT_DIR = ROOT / "results" / "EXP-002-null-control"
EXPERIMENT_ID = "EXP-002"
SIMULATIONS = 1_000
BASE_SEED = 202_502_001
CHECKPOINT_INTERVAL = 25
PROGRESS_INTERVAL = 50
METRICS = ("total_return", "cagr", "sharpe", "sortino", "max_drawdown",
           "exposure", "completed_trades", "transaction_costs")


def _git_provenance() -> str:
    return git_provenance(ROOT, EXPERIMENT_ID)


def _sha256(path: Path) -> str:
    return sha256_file(path)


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


def _experiment_configuration(config: BacktestConfig) -> dict[str, object]:
    return {
        "symbols": ["SPY", "QQQ", "IWM", "DIA"],
        "development_period": ["2016-01-01", "2024-12-31"],
        "bar_timeframe": "1 hour", "ema_periods": [20, 100],
        "initial_capital_usd": config.initial_capital, "sleeves": 4,
        "sleeve_weight": 0.25, "execution": "next-bar-open",
        "spread_bps_per_side": config.spread_bps_per_side,
        "slippage_bps_per_side": config.slippage_bps_per_side,
        "commission_per_order_usd": config.commission_per_order,
        "fx_cost_usd": 0.0, "fractional_shares": True,
        "leverage": False, "short_selling": False,
    }


def _checkpoint_identity(*, commit: str, signals_sha256: str, simulations: int,
                         base_seed: int, config: BacktestConfig) -> dict[str, object]:
    return {
        "experiment_id": EXPERIMENT_ID, "git_commit": commit,
        "signals_sha256": signals_sha256, "number_of_simulations": simulations,
        "base_seed": base_seed,
        "configuration": _experiment_configuration(config),
        "null_method": "holding-duration-permutation-and-fixed-cash-bar-redistribution-v1",
    }


def _write_checkpoint(path: Path, identity: dict[str, object], records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as output:
        json.dump({"identity": identity, "records": records}, output,
                  indent=2, sort_keys=True)
        output.write("\n")
    os.replace(temporary, path)


def _load_checkpoint(path: Path, identity: dict[str, object]) -> list[dict]:
    if not path.exists():
        return []
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("identity") != identity:
        raise RuntimeError("EXP-002 checkpoint does not match commit, signals, or configuration")
    records = payload.get("records")
    if not isinstance(records, list):
        raise RuntimeError("EXP-002 checkpoint records are invalid")
    base_seed = int(identity["base_seed"])
    for index, record in enumerate(records):
        if record.get("simulation") != index + 1 or record.get("seed") != base_seed + index:
            raise RuntimeError("EXP-002 checkpoint seed ordering is invalid")
    if len(records) > int(identity["number_of_simulations"]):
        raise RuntimeError("EXP-002 checkpoint contains too many simulations")
    return records


def _simulation_record(simulation: int, seed: int, prepared_market,
                       prepared_null, config: BacktestConfig) -> dict[str, float | int | None]:
    result = run_prepared_backtest(
        prepared_market, config,
        signal_overrides=randomized_control_signals(prepared_null, seed=seed),
    )
    stats = result.portfolio_statistics
    return {
        "simulation": simulation + 1, "seed": seed,
        "total_return": stats["total_after_cost_return"], "cagr": stats["cagr"],
        "sharpe": stats["sharpe_ratio"], "sortino": stats["sortino_ratio"],
        "max_drawdown": stats["maximum_drawdown"], "exposure": stats["time_in_market"],
        "completed_trades": stats["completed_trades"],
        "transaction_costs": stats["total_transaction_costs"],
    }


def run_experiment(*, source_path: Path = SOURCE, baseline_path: Path = BASELINE_SUMMARY,
                   result_dir: Path = RESULT_DIR, simulations: int = SIMULATIONS,
                   base_seed: int = BASE_SEED, checkpoint_path: Path | None = None,
                   checkpoint_interval: int = CHECKPOINT_INTERVAL,
                   progress_interval: int = PROGRESS_INTERVAL) -> dict[str, object]:
    commit = _git_provenance()
    if result_dir.exists():
        raise FileExistsError(f"EXP-002 result directory already exists; refusing to overwrite: {result_dir}")
    if simulations <= 0:
        raise ValueError("simulations must be positive")
    if checkpoint_interval <= 0 or progress_interval <= 0:
        raise ValueError("checkpoint and progress intervals must be positive")
    baseline_summary = json.loads(baseline_path.read_text(encoding="utf-8"))
    signals_sha256 = _sha256(source_path)
    if baseline_summary.get("experiment_id") != "EXP-001":
        raise ValueError("baseline summary is not EXP-001")
    if baseline_summary.get("signals_sha256") != signals_sha256:
        raise ValueError("EXP-001 and EXP-002 signal checksums differ")
    rows = read_signal_rows(source_path)
    config = BacktestConfig(initial_capital=10_000.0, spread_bps_per_side=1.0,
                            slippage_bps_per_side=1.0, commission_per_order=0.0)
    prepared_market = prepare_backtest(rows)
    baseline_result = run_prepared_backtest(prepared_market, config)
    prepared_null = prepare_null_control(prepared_market, baseline_result)
    checkpoint_path = checkpoint_path or result_dir.with_name(
        f".{result_dir.name}.checkpoint.json"
    )
    identity = _checkpoint_identity(
        commit=commit, signals_sha256=signals_sha256, simulations=simulations,
        base_seed=base_seed, config=config,
    )
    records = _load_checkpoint(checkpoint_path, identity)
    if records:
        print(f"Resuming from {len(records)} / {simulations} simulations")
    for simulation in range(len(records), simulations):
        seed = base_seed + simulation
        records.append(_simulation_record(simulation, seed, prepared_market,
                                          prepared_null, config))
        completed = simulation + 1
        if completed % checkpoint_interval == 0 or completed == simulations:
            _write_checkpoint(checkpoint_path, identity, records)
        if completed % progress_interval == 0 or completed == simulations:
            print(f"Completed {completed} / {simulations} simulations")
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
        "configuration": _experiment_configuration(config),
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
        checkpoint_path.unlink(missing_ok=True)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return summary


def main() -> None:
    run_experiment()
    print(f"Wrote {EXPERIMENT_ID} results to {RESULT_DIR}")


if __name__ == "__main__":
    main()
