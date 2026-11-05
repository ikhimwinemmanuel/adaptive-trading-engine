"""Run EXP-004 causal pre-entry regime feature diagnostics."""

import csv
import json
import shutil
from pathlib import Path

from trading_engine.analysis.regime_features import (
    CONTINUOUS_FEATURES, SLOPE_LOOKBACK_BARS, TRAILING_LOOKBACK_BARS,
    build_entry_observations, feature_associations, grouped_analysis,
    observation_rows, quintile_analysis, read_completed_entries,
)
from trading_engine.backtest.experiment_io import git_provenance, read_signal_rows, sha256_file

ROOT = Path(__file__).resolve().parents[1]
SIGNALS = ROOT / "data" / "processed" / "phase1_signals_hourly.csv"
BASELINE_DIR = ROOT / "results" / "EXP-001-baseline"
RESULT_DIR = ROOT / "results" / "EXP-004-regime-features"
EXPERIMENT_ID = "EXP-004"


def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        raise ValueError(f"cannot write empty diagnostic table: {path.name}")
    with path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def run_experiment(*, signals_path: Path = SIGNALS, baseline_dir: Path = BASELINE_DIR,
                   result_dir: Path = RESULT_DIR) -> dict[str, object]:
    commit = git_provenance(ROOT, EXPERIMENT_ID)
    if result_dir.exists():
        raise FileExistsError(f"EXP-004 result directory already exists; refusing to overwrite: {result_dir}")
    baseline_path = baseline_dir / "summary.json"
    trades_path = baseline_dir / "trades.csv"
    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    if baseline.get("experiment_id") != "EXP-001":
        raise ValueError("baseline summary is not EXP-001")
    checksums = {
        "signals_sha256": sha256_file(signals_path),
        "exp001_trades_sha256": sha256_file(trades_path),
        "exp001_summary_sha256": sha256_file(baseline_path),
    }
    if checksums["signals_sha256"] != baseline.get("signals_sha256"):
        raise ValueError("EXP-001 summary and locked signals checksum differ")
    entries = read_completed_entries(trades_path)
    observations = build_entry_observations(read_signal_rows(signals_path), entries)
    quintiles = quintile_analysis(observations)
    breadth = grouped_analysis(observations, "cross_asset_breadth")
    spy_regime = grouped_analysis(observations, "spy_regime_long")
    by_symbol = grouped_analysis(observations, "symbol")
    summary = {
        "experiment_id": EXPERIMENT_ID, "git_commit": commit, "worktree_clean": True,
        "source_checksums": checksums,
        "exp001_reference": {"git_commit": baseline["git_commit"], "experiment_id": "EXP-001"},
        "development_period": ["2016-01-01", "2024-12-31"],
        "number_of_entries": len(observations),
        "feature_definitions": {
            "ema_separation": "(EMA20[t] - EMA100[t]) / close[t]",
            "ema20_slope": "(EMA20[t] - EMA20[t-5]) / (5 * close[t])",
            "ema100_slope": "(EMA100[t] - EMA100[t-5]) / (5 * close[t])",
            "trailing_return": "close[t] / close[t-20] - 1",
            "realized_volatility": "sample standard deviation of 20 close-to-close returns ending at t",
            "recent_range_to_price": "(max(high[t-19:t]) - min(low[t-19:t])) / close[t]",
            "cross_asset_breadth": "fraction of the four locked symbols LONG at t",
            "spy_regime_long": "SPY EMA20[t] > EMA100[t]",
            "symbol": "entry symbol", "calendar_year": "UTC year of signal bar; reporting only",
        },
        "lookback_definitions": {
            "ema_slope_bars": SLOPE_LOOKBACK_BARS,
            "trailing_return_intervals": TRAILING_LOOKBACK_BARS,
            "realized_volatility_returns": TRAILING_LOOKBACK_BARS,
            "recent_range_bars": TRAILING_LOOKBACK_BARS,
        },
        "lookback_rationale": (
            "Five bars gives a local EMA direction estimate; 20 bars gives a modest, "
            "fixed multi-session sample for momentum, dispersion, and range without "
            "searching candidate windows."
        ),
        "continuous_features": list(CONTINUOUS_FEATURES),
        "feature_outcome_associations": feature_associations(observations),
        "symbol_analysis": by_symbol,
        "leakage_protections": [
            "features are indexed to the recorded signal timestamp t",
            "only rows at or before signal-bar t are used",
            "execution price and all t+1 data are excluded from features",
            "outcomes are joined only after feature dictionaries are finalized",
            "all timestamps from 2025 onward are rejected",
            "quintiles are deterministic rank groups and are not trading thresholds",
        ],
    }
    result_dir.parent.mkdir(parents=True, exist_ok=True)
    staging = result_dir.with_name(f".{result_dir.name}.tmp")
    if staging.exists():
        raise FileExistsError(f"staging result directory already exists: {staging}")
    staging.mkdir()
    try:
        _write_csv(staging / "entry_features.csv", observation_rows(observations))
        _write_csv(staging / "feature_quintiles.csv", quintiles)
        _write_csv(staging / "breadth_analysis.csv", breadth)
        _write_csv(staging / "spy_regime_analysis.csv", spy_regime)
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
