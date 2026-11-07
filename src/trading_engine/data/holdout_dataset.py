"""Build the locked holdout signal panel with causal development warm-up."""

from __future__ import annotations

import csv
import hashlib
import json
import subprocess
from collections import Counter
from dataclasses import dataclass
from datetime import date, datetime, time, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

from alpaca.data.enums import Adjustment, DataFeed

from trading_engine.backtest.experiment_io import SIGNAL_FIELDS, git_provenance, sha256_file
from trading_engine.data.alignment import (
    NO_IMPUTATION_STATEMENT, REQUIRED_SYMBOLS, AlignmentResult,
    align_phase_one_bars, read_bars, validate_aligned_bars,
)
from trading_engine.data.alpaca_client import AlpacaHistoricalDataClient
from trading_engine.data.models import OHLCVBar
from trading_engine.data.session_filter import (
    CALENDAR_LIBRARY, CALENDAR_LIBRARY_VERSION, NEW_YORK_TIMEZONE,
    NYSE_CALENDAR_NAME, filter_phase_one_session_bars,
)
from trading_engine.data.validation import validate_bars
from trading_engine.features.ema import calculate_ema_features
from trading_engine.strategies.ema_baseline import generate_ema_baseline_signals

HOLDOUT_START_DATE = date(2025, 1, 1)
HOLDOUT_END_DATE = date(2026, 9, 30)
HOLDOUT_START = datetime(2025, 1, 1, tzinfo=timezone.utc)
HOLDOUT_END_EXCLUSIVE = datetime(2026, 10, 1, tzinfo=timezone.utc)
FROZEN_CONFIG_SHA256 = "cc76796eff5f31d2d934e30becf7395dc24fd9383dad6f0669272f3422944cd7"
DEVELOPMENT_ALIGNED_SHA256 = "a6dbb857130d6d1f350d4a1043200ae11cfdcb1134ada812ebd94956e7b0f76a"
FREEZE_TAG = "system-freeze-v1.1"
WARMUP_SESSION_COUNT = 21
_NEW_YORK = ZoneInfo(NEW_YORK_TIMEZONE)


@dataclass(frozen=True, slots=True)
class HoldoutDatasetArtifacts:
    csv_path: Path
    warmup_path: Path
    metadata_path: Path
    row_count: int
    csv_sha256: str
    warmup_sha256: str


def build_locked_holdout_dataset(
    client: AlpacaHistoricalDataClient, *, root: Path, config_path: Path,
    development_path: Path, development_metadata_path: Path,
    output_path: Path, warmup_path: Path, metadata_path: Path,
) -> HoldoutDatasetArtifacts:
    """Download only holdout bars and publish continuously warmed signals."""

    commit = git_provenance(root, "HOLDOUT-DATASET-001")
    freeze_commit = _freeze_commit(root)
    config_checksum = _canonical_text_sha256(config_path)
    if config_checksum != FROZEN_CONFIG_SHA256:
        raise RuntimeError("system-freeze-v1 configuration checksum mismatch")
    if output_path.exists() or warmup_path.exists() or metadata_path.exists():
        raise FileExistsError("locked holdout dataset already exists; refusing overwrite")

    development_metadata = json.loads(development_metadata_path.read_text(encoding="utf-8"))
    development_checksum = sha256_file(development_path)
    if (development_checksum != DEVELOPMENT_ALIGNED_SHA256
            or development_metadata.get("aligned_dataset_sha256") != development_checksum):
        raise RuntimeError("development warm-up dataset checksum mismatch")
    development_bars = read_bars(development_path)
    validate_aligned_bars(development_bars)

    request_start = datetime.combine(HOLDOUT_START_DATE, time.min, _NEW_YORK).astimezone(timezone.utc)
    request_end = datetime.combine(HOLDOUT_END_DATE, time.max, _NEW_YORK).astimezone(timezone.utc)
    raw = list(client.fetch_bars(list(REQUIRED_SYMBOLS), request_start, request_end,
                                 feed=DataFeed.SIP))
    _validate_raw(raw)
    filtered = filter_phase_one_session_bars(raw)
    filtered.sort(key=lambda bar: (bar.timestamp.astimezone(timezone.utc), bar.symbol))
    _validate_raw(filtered)
    alignment = align_phase_one_bars(filtered, observation_end=HOLDOUT_END_EXCLUSIVE)

    combined = [*development_bars, *alignment.bars]
    features = calculate_ema_features(combined)
    signals = generate_ema_baseline_signals(features)
    development_signals = tuple(row for row in signals
                                if row.feature.bar.timestamp.astimezone(timezone.utc)
                                < HOLDOUT_START)
    session_dates = sorted({row.feature.bar.timestamp.astimezone(_NEW_YORK).date()
                            for row in development_signals})
    if len(session_dates) < WARMUP_SESSION_COUNT:
        raise ValueError("development history lacks 21 completed warm-up sessions")
    selected_sessions = set(session_dates[-WARMUP_SESSION_COUNT:])
    warmup_signals = tuple(row for row in development_signals
                           if row.feature.bar.timestamp.astimezone(_NEW_YORK).date()
                           in selected_sessions)
    holdout_signals = tuple(row for row in signals
                            if HOLDOUT_START <= row.feature.bar.timestamp.astimezone(timezone.utc)
                            < HOLDOUT_END_EXCLUSIVE)
    _validate_output(holdout_signals)
    _validate_warmup(warmup_signals)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_csv = output_path.with_name(f".{output_path.name}.tmp")
    temporary_warmup = warmup_path.with_name(f".{warmup_path.name}.tmp")
    temporary_metadata = metadata_path.with_name(f".{metadata_path.name}.tmp")
    try:
        _write_signals(temporary_csv, holdout_signals)
        _write_signals(temporary_warmup, warmup_signals)
        dataset_checksum = sha256_file(temporary_csv)
        warmup_checksum = sha256_file(temporary_warmup)
        metadata = _metadata(alignment, holdout_signals, dataset_checksum,
                             warmup_signals, warmup_checksum, config_checksum, development_checksum,
                             freeze_commit, commit)
        with temporary_metadata.open("w", encoding="utf-8", newline="\n") as output:
            json.dump(metadata, output, indent=2, sort_keys=True); output.write("\n")
        if git_provenance(root, "HOLDOUT-DATASET-001") != commit:
            raise RuntimeError("Git commit changed during holdout dataset build")
        temporary_csv.replace(output_path)
        temporary_warmup.replace(warmup_path)
        temporary_metadata.replace(metadata_path)
    finally:
        temporary_csv.unlink(missing_ok=True)
        temporary_warmup.unlink(missing_ok=True)
        temporary_metadata.unlink(missing_ok=True)
    return HoldoutDatasetArtifacts(output_path, warmup_path, metadata_path,
                                   len(holdout_signals), dataset_checksum,
                                   warmup_checksum)


def _validate_raw(bars: list[OHLCVBar]) -> None:
    problems = {name: indexes for name, indexes in validate_bars(bars).items() if indexes}
    if problems: raise ValueError(f"holdout OHLCV failed validation: {problems}")
    observed = {bar.symbol for bar in bars}
    if observed != set(REQUIRED_SYMBOLS):
        raise ValueError(f"holdout symbol universe mismatch: {sorted(observed)}")
    for bar in bars:
        market_date = bar.timestamp.astimezone(_NEW_YORK).date()
        if not HOLDOUT_START_DATE <= market_date <= HOLDOUT_END_DATE:
            raise ValueError("download returned a row outside the locked holdout interval")


def _validate_output(rows) -> None:
    if not rows: raise ValueError("holdout signal output is empty")
    bars = tuple(row.feature.bar for row in rows)
    validate_aligned_bars(bars, observation_end=HOLDOUT_END_EXCLUSIVE)
    if any(bar.timestamp.astimezone(timezone.utc) < HOLDOUT_START for bar in bars):
        raise ValueError("pre-2025 row would enter holdout output")
    if {bar.symbol for bar in bars} != set(REQUIRED_SYMBOLS):
        raise ValueError("holdout output symbol universe mismatch")


def _validate_warmup(rows) -> None:
    if not rows: raise ValueError("holdout warm-up output is empty")
    bars = tuple(row.feature.bar for row in rows)
    validate_aligned_bars(bars)
    sessions = {bar.timestamp.astimezone(_NEW_YORK).date() for bar in bars}
    if len(sessions) != WARMUP_SESSION_COUNT:
        raise ValueError("holdout warm-up must contain exactly 21 completed sessions")
    if any(bar.timestamp.astimezone(timezone.utc) >= HOLDOUT_START for bar in bars):
        raise ValueError("holdout warm-up contains a 2025+ row")


def _write_signals(path, rows) -> None:
    with path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=SIGNAL_FIELDS, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            feature, bar = row.feature, row.feature.bar
            writer.writerow({"symbol": bar.symbol,
                "timestamp": bar.timestamp.astimezone(timezone.utc).isoformat(),
                "open": bar.open, "high": bar.high, "low": bar.low,
                "close": bar.close, "volume": bar.volume,
                "ema_20": "" if feature.ema_20 is None else feature.ema_20,
                "ema_100": "" if feature.ema_100 is None else feature.ema_100,
                "signal": "" if row.signal is None else row.signal.value})


def _metadata(alignment: AlignmentResult, rows, dataset_checksum, warmup_rows,
              warmup_checksum, config_checksum, development_checksum,
              freeze_commit, creation_commit):
    counts = Counter(row.feature.bar.symbol for row in rows)
    warmup_counts = Counter(row.feature.bar.symbol for row in warmup_rows)
    return {"dataset_sha256": dataset_checksum,
            "holdout_signals_sha256": dataset_checksum,
            "holdout_warmup_sha256": warmup_checksum,
            "freeze_config_sha256": config_checksum,
            "system_freeze_git_tag": FREEZE_TAG,
            "system_freeze_git_commit": freeze_commit,
            "creation_git_commit": creation_commit,
            "symbols": list(REQUIRED_SYMBOLS), "feed": DataFeed.SIP.value,
            "adjustment": Adjustment.ALL.value, "timeframe": "1 hour",
            "session_calendar_rule": {"exchange_calendar": NYSE_CALENDAR_NAME,
                "timezone": NEW_YORK_TIMEZONE, "calendar_library": CALENDAR_LIBRARY,
                "calendar_library_version": CALENDAR_LIBRARY_VERSION,
                "rule": "retain clock-aligned bars only when the full one-hour interval is inside the official regular session"},
            "holdout_start": HOLDOUT_START_DATE.isoformat(),
            "holdout_end": HOLDOUT_END_DATE.isoformat(), "row_count": len(rows),
            "per_symbol_row_counts": {s: counts[s] for s in REQUIRED_SYMBOLS},
            "warmup_row_count": len(warmup_rows),
            "warmup_completed_session_count": WARMUP_SESSION_COUNT,
            "warmup_per_symbol_row_counts": {s: warmup_counts[s] for s in REQUIRED_SYMBOLS},
            "alignment": {"source_row_count": alignment.source_row_count,
                "common_timestamp_count": alignment.common_timestamp_count,
                "incomplete_timestamps_removed": alignment.incomplete_timestamps_removed,
                "rows_removed": alignment.rows_removed,
                "missing_observations_per_symbol": alignment.missing_observations_per_symbol},
            "development_warmup_source_checksum": development_checksum,
            "warmup_statement": "Pre-2025 rows are historical causal context only and are excluded from HOLDOUT-001 positions, trades, equity, P&L, and performance calculations.",
            "no_imputation": True, "no_imputation_statement": NO_IMPUTATION_STATEMENT}


def _freeze_commit(root: Path) -> str:
    result = subprocess.run(["git", "rev-parse", f"refs/tags/{FREEZE_TAG}^{{commit}}"], cwd=root,
                            capture_output=True, text=True, check=False, timeout=5)
    commit = result.stdout.strip().lower()
    if result.returncode != 0 or not commit:
        raise RuntimeError(f"required Git tag does not exist: {FREEZE_TAG}")
    return commit


def _canonical_text_sha256(path: Path) -> str:
    """Hash the frozen JSON's canonical LF representation across platforms."""
    content = path.read_bytes().replace(b"\r\n", b"\n")
    return hashlib.sha256(content).hexdigest()
