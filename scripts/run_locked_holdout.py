"""Execute the preregistered frozen holdout after its freeze commit exists."""

import csv
import json
import shutil
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

from trading_engine.backtest.engine import BacktestConfig, PreparedBacktest, run_prepared_backtest
from trading_engine.backtest.experiment_io import SIGNAL_FIELDS, git_provenance, sha256_file
from trading_engine.backtest.metrics import cagr, daily_returns, maximum_drawdown, sharpe_ratio, sortino_ratio
from trading_engine.data.alignment import REQUIRED_SYMBOLS
from trading_engine.data.models import OHLCVBar
from trading_engine.data.validation import validate_bars
from trading_engine.features.ema import EMAFeatureRow
from trading_engine.risk.volatility_sizing import build_volatility_sizing_plan
from trading_engine.strategies.ema_baseline import EMABaselineSignalRow, SignalState

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "config" / "frozen_system_v1_1.json"
HOLDOUT_DATA = ROOT / "data" / "holdout" / "holdout_signals_hourly.csv"
HOLDOUT_WARMUP = ROOT / "data" / "holdout" / "holdout_warmup_hourly.csv"
HOLDOUT_METADATA = ROOT / "data" / "holdout" / "holdout_dataset.metadata.json"
RESULT_DIR = ROOT / "results" / "HOLDOUT-001"
EXPERIMENT_ID = "HOLDOUT-001"
FROZEN_CONFIG_SHA256 = "cc76796eff5f31d2d934e30becf7395dc24fd9383dad6f0669272f3422944cd7"
START = datetime(2025, 1, 1, tzinfo=timezone.utc)
END_EXCLUSIVE = datetime(2026, 10, 1, tzinfo=timezone.utc)
NEW_YORK = ZoneInfo("America/New_York")


def _validate_frozen_config(path):
    digest = sha256_file(path)
    if digest != FROZEN_CONFIG_SHA256:
        raise ValueError("frozen configuration checksum mismatch")
    config = json.loads(path.read_text(encoding="utf-8"))
    required = {
        "strategy_version": "system-freeze-v1.1",
        "symbols": ["SPY", "QQQ", "IWM", "DIA"],
        "ema_periods": {"fast": 20, "slow": 100},
    }
    for key, value in required.items():
        if config.get(key) != value: raise ValueError(f"frozen parameter changed: {key}")
    if config["capital"] != {"currency": "USD", "initial": 10000.0,
                             "sleeves": 4, "sleeve_fraction": .25}:
        raise ValueError("frozen capital configuration changed")
    if config["costs"] != {"commission": 0.0, "combined_friction_bps_per_side": 2.0,
                            "fx": 0.0, "slippage_bps_per_side": 1.0,
                            "spread_bps_per_side": 1.0}:
        raise ValueError("frozen cost configuration changed")
    sizing = config["sizing_rule"]
    if (sizing["lookback_completed_session_returns"] != 20
            or sizing["target_annual_volatility"] != .15
            or not sizing["freeze_at_entry"]):
        raise ValueError("frozen sizing configuration changed")
    if config["holdout"]["start"] != "2025-01-01" or config["holdout"]["end"] != "2026-09-30":
        raise ValueError("frozen holdout period changed")
    return config, digest


def _optional_float(value): return None if not value.strip() else float(value)


def _read_holdout_rows(path):
    return _read_signal_panel(path, warmup=False)


def _read_warmup_rows(path):
    return _read_signal_panel(path, warmup=True)


def _read_signal_panel(path, *, warmup):
    with path.open("r", encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source)
        if reader.fieldnames != list(SIGNAL_FIELDS):
            raise ValueError("holdout CSV header does not match the locked signal schema")
        rows = []
        for raw in reader:
            timestamp = datetime.fromisoformat(raw["timestamp"]).astimezone(timezone.utc)
            if warmup:
                if timestamp >= START:
                    raise ValueError("holdout warm-up contains data from 2025 or later")
            else:
                if timestamp < START: raise ValueError("holdout contains data before 2025-01-01")
                if timestamp >= END_EXCLUSIVE: raise ValueError("holdout contains data after 2026-09-30")
            signal = None if not raw["signal"].strip() else SignalState(raw["signal"])
            rows.append(EMABaselineSignalRow(EMAFeatureRow(OHLCVBar(
                raw["symbol"], timestamp, float(raw["open"]), float(raw["high"]),
                float(raw["low"]), float(raw["close"]), float(raw["volume"])),
                _optional_float(raw["ema_20"]), _optional_float(raw["ema_100"])), signal))
    if not rows: raise ValueError("holdout context dataset is empty")
    problems = {k: v for k, v in validate_bars(r.feature.bar for r in rows).items() if v}
    if problems: raise ValueError(f"holdout rows failed validation: {problems}")
    ordered = sorted(rows, key=lambda r: (r.feature.bar.timestamp, r.feature.bar.symbol))
    if rows != ordered: raise ValueError("holdout rows are not deterministically ordered")
    counts = defaultdict(Counter)
    for row in rows: counts[row.feature.bar.timestamp][row.feature.bar.symbol] += 1
    expected = Counter({symbol: 1 for symbol in REQUIRED_SYMBOLS})
    if any(count != expected for count in counts.values()):
        raise ValueError("holdout context bars are not aligned across the frozen universe")
    grouped = tuple((timestamp, {r.feature.bar.symbol: r for r in rows
                                  if r.feature.bar.timestamp == timestamp})
                    for timestamp in sorted(counts))
    if warmup:
        sessions = {timestamp.astimezone(NEW_YORK).date() for timestamp in counts}
        if len(sessions) != 21:
            raise ValueError("holdout warm-up must contain exactly 21 completed sessions")
    return PreparedBacktest(grouped)


def holdout_signal_overrides(prepared):
    """Suppress boundary-inherited LONG states identically for both systems."""
    blocked = {symbol: True for symbol in REQUIRED_SYMBOLS}
    entered = {symbol: False for symbol in REQUIRED_SYMBOLS}
    previous = {symbol: None for symbol in REQUIRED_SYMBOLS}
    overrides = {}
    for index, (_, current) in enumerate(prepared.grouped):
        for symbol in REQUIRED_SYMBOLS:
            signal = current[symbol].signal
            if signal is SignalState.CASH:
                blocked[symbol] = False
                if entered[symbol]:
                    overrides[(symbol, index)] = SignalState.CASH; entered[symbol] = False
            elif (signal is SignalState.LONG and not blocked[symbol]
                  and previous[symbol] is not SignalState.LONG and not entered[symbol]):
                overrides[(symbol, index)] = SignalState.LONG; entered[symbol] = True
            if signal is not None: previous[symbol] = signal
    return overrides


def _metrics(result):
    stats = result.portfolio_statistics; exposure = stats["time_in_market"]
    return {"total_return": stats["total_after_cost_return"], "cagr": stats["cagr"],
            "sharpe": stats["sharpe_ratio"], "sortino": stats["sortino_ratio"],
            "max_drawdown": stats["maximum_drawdown"],
            "completed_trades": stats["completed_trades"], "exposure": exposure,
            "turnover": stats["turnover"], "transaction_costs": stats["total_transaction_costs"],
            "final_equity": result.equity_curve[-1].equity,
            "return_per_unit_exposure": None if exposure == 0 else stats["total_after_cost_return"] / exposure}


def _curve_metrics(curve, initial, exposure):
    returns = daily_returns(curve); final = curve[-1][1]
    return {"total_return": final / initial - 1,
            "cagr": cagr(initial, final, curve[0][0], curve[-1][0]),
            "sharpe": sharpe_ratio(returns), "sortino": sortino_ratio(returns),
            "max_drawdown": maximum_drawdown(v for _, v in curve),
            "exposure": exposure, "final_equity": final}


def evaluate_success(primary, baseline, matched, stress):
    greater = lambda left, right: left is not None and right is not None and left > right
    criteria = {"A_positive_total_return": greater(primary["total_return"], 0),
                "B_sharpe_exceeds_exp001": greater(primary["sharpe"], baseline["sharpe"]),
                "C_drawdown_better_than_exp001": primary["max_drawdown"] > baseline["max_drawdown"],
                "D_sharpe_exceeds_exposure_matched_spy": greater(primary["sharpe"], matched["sharpe"]),
                "E_profitable_at_5_bps_per_side": greater(stress["total_return"], 0)}
    return criteria, all(criteria.values())


def run_holdout(*, dataset_path=HOLDOUT_DATA, warmup_path=HOLDOUT_WARMUP,
                metadata_path=HOLDOUT_METADATA, config_path=CONFIG,
                result_dir=RESULT_DIR):
    commit = git_provenance(ROOT, EXPERIMENT_ID)
    if result_dir.exists(): raise FileExistsError(f"HOLDOUT-001 exists; refusing overwrite: {result_dir}")
    config, config_hash = _validate_frozen_config(config_path)
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    dataset_hash = sha256_file(dataset_path)
    warmup_hash = sha256_file(warmup_path)
    if metadata.get("holdout_signals_sha256") != dataset_hash:
        raise ValueError("holdout signal dataset checksum mismatch")
    if metadata.get("holdout_warmup_sha256") != warmup_hash:
        raise ValueError("holdout warm-up dataset checksum mismatch")
    if metadata.get("freeze_config_sha256") != config_hash:
        raise ValueError("holdout metadata frozen-config checksum mismatch")
    warmup = _read_warmup_rows(warmup_path)
    prepared = _read_holdout_rows(dataset_path)
    overrides = holdout_signal_overrides(prepared)
    base_config = BacktestConfig(10_000, 1, 1, 0)
    baseline = run_prepared_backtest(prepared, base_config, signal_overrides=overrides)
    sizing = build_volatility_sizing_plan(
        prepared, observation_end=END_EXCLUSIVE, warmup=warmup)
    primary = run_prepared_backtest(prepared, base_config, signal_overrides=overrides,
                                    entry_fractions=sizing.entry_fractions)
    stress = run_prepared_backtest(prepared, BacktestConfig(10_000, 5, 0, 0),
                                   signal_overrides=overrides,
                                   entry_fractions=sizing.entry_fractions)
    primary_metrics, baseline_metrics, stress_metrics = map(_metrics, (primary, baseline, stress))
    matched = _curve_metrics(primary.exposure_matched_spy, 10_000, primary_metrics["exposure"])
    buy_hold = _curve_metrics(primary.buy_and_hold_spy, 10_000, 1.0)
    criteria, success = evaluate_success(primary_metrics, baseline_metrics, matched, stress_metrics)
    summary = {"experiment_id": EXPERIMENT_ID, "git_commit": commit,
               "dataset_sha256": dataset_hash,
               "holdout_signals_sha256": dataset_hash,
               "holdout_warmup_sha256": warmup_hash,
               "frozen_config_sha256": config_hash,
               "exact_period": config["holdout"], "primary_metrics": primary_metrics,
               "exp001_metrics": baseline_metrics, "exposure_matched_spy_metrics": matched,
               "buy_and_hold_spy_metrics": buy_hold, "primary_5bps_metrics": stress_metrics,
               "success_criteria": criteria, "holdout_success": success}
    equity = [{"timestamp": p.timestamp.isoformat(), "primary_equity": p.equity,
               "primary_cash": p.cash, "primary_exposure": p.aggregate_exposure,
               "exp001_equity": baseline.equity_curve[i].equity,
               "exposure_matched_spy": primary.exposure_matched_spy[i][1],
               "buy_and_hold_spy": primary.buy_and_hold_spy[i][1]}
              for i, p in enumerate(primary.equity_curve)]
    trades = [{"system": name, "symbol": t.symbol, "side": t.side.value,
               "signal_timestamp": t.signal_timestamp.isoformat(),
               "execution_timestamp": t.execution_timestamp.isoformat(),
               "execution_price": t.execution_price, "shares": t.shares,
               "transaction_cost": t.transaction_cost, "realized_pnl": t.realized_pnl}
              for name, result in (("primary", primary), ("exp001", baseline)) for t in result.trades]
    staging = result_dir.with_name(f".{result_dir.name}.tmp")
    if staging.exists(): raise FileExistsError(f"holdout staging directory exists: {staging}")
    result_dir.parent.mkdir(parents=True, exist_ok=True); staging.mkdir()
    try:
        outputs = (
            ("equity_curve.csv", equity,
             ("timestamp", "primary_equity", "primary_cash", "primary_exposure",
              "exp001_equity", "exposure_matched_spy", "buy_and_hold_spy")),
            ("trades.csv", trades,
             ("system", "symbol", "side", "signal_timestamp", "execution_timestamp",
              "execution_price", "shares", "transaction_cost", "realized_pnl")),
        )
        for filename, rows, fieldnames in outputs:
            with (staging / filename).open("w", encoding="utf-8", newline="") as output:
                writer = csv.DictWriter(output, fieldnames=fieldnames, lineterminator="\n")
                writer.writeheader(); writer.writerows(rows)
        with (staging / "summary.json").open("w", encoding="utf-8", newline="\n") as output:
            json.dump(summary, output, indent=2, sort_keys=True); output.write("\n")
        staging.replace(result_dir)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True); raise
    return summary


def main():
    run_holdout(); print(f"Wrote locked holdout results to {RESULT_DIR}")


if __name__ == "__main__": main()
