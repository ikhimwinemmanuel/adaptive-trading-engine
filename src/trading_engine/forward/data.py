"""Canonical continuity and completed-bar data plumbing for FORWARD-001."""

from __future__ import annotations

import csv
import json
import os
import subprocess
import tempfile
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, time, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

from alpaca.data.enums import Adjustment, DataFeed

from trading_engine.data.alignment import (
    NO_IMPUTATION_STATEMENT, REQUIRED_SYMBOLS, align_phase_one_bars, read_bars,
    sha256_file, validate_aligned_bars, write_bars,
)
from trading_engine.data.alpaca_client import AlpacaHistoricalDataClient
from trading_engine.data.models import OHLCVBar
from trading_engine.data.session_filter import (
    BAR_DURATION, CALENDAR_LIBRARY, CALENDAR_LIBRARY_VERSION,
    NEW_YORK_TIMEZONE, NYSE_CALENDAR_NAME, filter_phase_one_session_bars,
)
from trading_engine.data.validation import validate_bars
from trading_engine.features.ema import calculate_ema_features

POST_HOLDOUT_DATE = datetime(2026, 10, 1).date()
_NY = ZoneInfo(NEW_YORK_TIMEZONE)


@dataclass(frozen=True, slots=True)
class ForwardWarmupArtifacts:
    csv_path: Path
    metadata_path: Path
    row_count: int
    sha256: str


class ForwardDataAccessError(RuntimeError):
    """A forward-data entitlement or availability failure."""


def build_forward_warmup(
    client: AlpacaHistoricalDataClient, *, root: Path, activation: datetime,
    development_path: Path, development_metadata_path: Path,
    holdout_path: Path, holdout_metadata_path: Path,
    output_path: Path, metadata_path: Path, feed: DataFeed = DataFeed.SIP,
    now_utc: datetime | None = None,
) -> ForwardWarmupArtifacts:
    """Build full causal history through the instant before activation."""

    activation = _aware_utc("activation", activation)
    current = _aware_utc(
        "current UTC time",
        datetime.now(timezone.utc) if now_utc is None else now_utc,
    )
    if activation > current:
        raise ValueError(
            "canonical FORWARD-001 warm-up cannot be built before activation; "
            "all pre-activation history must actually exist before publication"
        )
    if feed is not DataFeed.SIP:
        raise ValueError("FORWARD-001 is SIP-versioned; refusing feed substitution")
    post_holdout_start = datetime.combine(POST_HOLDOUT_DATE, time.min, _NY).astimezone(timezone.utc)
    if activation <= post_holdout_start:
        raise ValueError("activation must be after the locked holdout interval")
    if output_path.exists() or metadata_path.exists():
        raise FileExistsError("refusing to overwrite canonical FORWARD-001 warm-up")

    development_hash = _verify_metadata_checksum(
        development_path, development_metadata_path, "aligned_dataset_sha256")
    holdout_hash = _verify_metadata_checksum(
        holdout_path, holdout_metadata_path, "holdout_signals_sha256")
    development = tuple(read_bars(development_path))
    holdout = _read_signal_bars(holdout_path)
    validate_aligned_bars(development, observation_end=activation)
    validate_aligned_bars(holdout, observation_end=activation)
    if not development or max(b.timestamp.astimezone(_NY).date() for b in development).year > 2024:
        raise ValueError("development source exceeds its canonical 2024 boundary")
    holdout_dates = {b.timestamp.astimezone(_NY).date() for b in holdout}
    if (not holdout_dates or min(holdout_dates).year < 2025
            or max(holdout_dates) != datetime(2026, 9, 30).date()):
        raise ValueError("holdout source does not reach its canonical 2026-09-30 boundary")
    if development and holdout and development[-1].timestamp >= holdout[0].timestamp:
        raise ValueError("canonical development and holdout histories overlap")

    raw = _fetch_sip(client, post_holdout_start, activation)
    _validate_download(raw, lower_bound=post_holdout_start, upper_bound=activation)
    completed_raw = tuple(bar for bar in raw
                          if bar.timestamp.astimezone(timezone.utc) + BAR_DURATION <= activation)
    filtered = filter_phase_one_session_bars(completed_raw)
    alignment = align_phase_one_bars(filtered, observation_end=activation)
    combined = tuple((*development, *holdout, *alignment.bars))
    validate_aligned_bars(combined, observation_end=activation)
    session_count = len({bar.timestamp.astimezone(_NY).date() for bar in combined})
    if session_count < 21:
        raise ValueError("canonical warm-up lacks 21 completed sessions")
    features = calculate_ema_features(combined)
    if not features or any(features[-index].ema_100 is None for index in range(1, 5)):
        raise ValueError("combined canonical history is insufficient for EMA100")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_csv = _temporary_path(output_path)
    temporary_metadata = _temporary_path(metadata_path)
    try:
        write_bars(temporary_csv, combined)
        checksum = sha256_file(temporary_csv)
        counts = Counter(bar.symbol for bar in combined)
        last_features = {row.bar.symbol: row for row in features[-len(REQUIRED_SYMBOLS):]}
        metadata = {
            "experiment_id": "FORWARD-001", "activation_timestamp": activation.isoformat(),
            "creation_git_commit": _git_commit(root),
            "source_dataset_checksums": {
                "phase1_development_aligned": development_hash,
                "holdout_001_signals": holdout_hash,
            },
            "feed": DataFeed.SIP.value, "adjustment": Adjustment.ALL.value,
            "timeframe": "1 hour", "symbols": list(REQUIRED_SYMBOLS),
            "session_calendar_rule": {
                "exchange_calendar": NYSE_CALENDAR_NAME,
                "timezone": NEW_YORK_TIMEZONE,
                "calendar_library": CALENDAR_LIBRARY,
                "calendar_library_version": CALENDAR_LIBRARY_VERSION,
                "rule": "retain clock-aligned bars only when the full one-hour interval lies inside the official regular session",
            },
            "warmup_first_timestamp": combined[0].timestamp.astimezone(timezone.utc).isoformat(),
            "warmup_last_timestamp": combined[-1].timestamp.astimezone(timezone.utc).isoformat(),
            "row_count": len(combined),
            "completed_session_count": session_count,
            "per_symbol_row_counts": {s: counts[s] for s in REQUIRED_SYMBOLS},
            "warmup_sha256": checksum,
            "post_holdout_alignment": {
                "incomplete_timestamps_removed": alignment.incomplete_timestamps_removed,
                "rows_removed": alignment.rows_removed,
                "missing_observations_per_symbol": alignment.missing_observations_per_symbol,
            },
            "final_pre_activation_ema": {
                s: {"ema_20": last_features[s].ema_20, "ema_100": last_features[s].ema_100}
                for s in REQUIRED_SYMBOLS
            },
            "performance_exclusion": "Warm-up rows initialize EMA/regime/volatility state only and are excluded from all forward trades, P&L, equity curves, and performance metrics.",
            "no_imputation": True, "no_imputation_statement": NO_IMPUTATION_STATEMENT,
        }
        _write_json(temporary_metadata, metadata)
        os.replace(temporary_csv, output_path)
        os.replace(temporary_metadata, metadata_path)
    finally:
        temporary_csv.unlink(missing_ok=True)
        temporary_metadata.unlink(missing_ok=True)
    return ForwardWarmupArtifacts(output_path, metadata_path, len(combined), checksum)


def fetch_completed_forward_bars(
    client: AlpacaHistoricalDataClient, *, last_processed_timestamp: datetime,
    observed_at: datetime, output_path: Path, feed: DataFeed = DataFeed.SIP,
) -> tuple[OHLCVBar, ...]:
    """Fetch and atomically publish only new, complete, aligned bars."""

    last = _aware_utc("last_processed_timestamp", last_processed_timestamp)
    observed = _aware_utc("observed_at", observed_at)
    if feed is not DataFeed.SIP:
        raise ValueError("FORWARD-001 is SIP-versioned; refusing feed substitution")
    if output_path.exists():
        raise FileExistsError("refusing to overwrite a forward bar batch")
    request_start = last + BAR_DURATION
    if request_start >= observed:
        raise ValueError("no completed interval can exist after last processed timestamp")
    raw = _fetch_sip(client, request_start, observed)
    _validate_download(raw, lower_bound=request_start, upper_bound=observed)
    complete = tuple(bar for bar in raw
                     if bar.timestamp.astimezone(timezone.utc) + BAR_DURATION <= observed)
    if not complete:
        raise ValueError("no new completed hourly bars are available")
    filtered = filter_phase_one_session_bars(complete)
    alignment = align_phase_one_bars(filtered, observation_end=observed)
    if not alignment.bars:
        raise ValueError("no complete cross-symbol aligned bars are available")
    if any(bar.timestamp.astimezone(timezone.utc) <= last for bar in alignment.bars):
        raise ValueError("forward fetch returned an already processed timestamp")
    temporary = _temporary_path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        write_bars(temporary, alignment.bars)
        os.replace(temporary, output_path)
    finally:
        temporary.unlink(missing_ok=True)
    return alignment.bars


def _read_signal_bars(path: Path) -> tuple[OHLCVBar, ...]:
    with path.open("r", encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source)
        required = {"symbol", "timestamp", "open", "high", "low", "close", "volume"}
        if reader.fieldnames is None or not required.issubset(reader.fieldnames):
            raise ValueError("holdout signal CSV lacks required OHLCV fields")
        return tuple(OHLCVBar(row["symbol"], datetime.fromisoformat(row["timestamp"]),
                              float(row["open"]), float(row["high"]), float(row["low"]),
                              float(row["close"]), float(row["volume"])) for row in reader)


def _validate_download(bars: tuple[OHLCVBar, ...], *, lower_bound: datetime,
                       upper_bound: datetime) -> None:
    problems = {name: indexes for name, indexes in validate_bars(bars).items() if indexes}
    if problems:
        raise ValueError(f"downloaded OHLCV failed validation: {problems}")
    if bars and {bar.symbol for bar in bars} != set(REQUIRED_SYMBOLS):
        raise ValueError("downloaded symbol universe mismatch")
    for bar in bars:
        timestamp = bar.timestamp.astimezone(timezone.utc)
        if timestamp < lower_bound or timestamp >= upper_bound:
            raise ValueError("download returned a row outside the requested interval")


def _verify_metadata_checksum(path: Path, metadata_path: Path, key: str) -> str:
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    checksum = sha256_file(path)
    if metadata.get(key) != checksum:
        raise ValueError(f"canonical source checksum mismatch: {path.name}")
    return checksum


def _fetch_sip(client: AlpacaHistoricalDataClient, start: datetime,
               end: datetime) -> tuple[OHLCVBar, ...]:
    try:
        return tuple(client.fetch_bars(REQUIRED_SYMBOLS, start, end, feed=DataFeed.SIP))
    except Exception as error:
        message = str(error).lower()
        if "subscription" in message and ("sip" in message or "recent" in message):
            raise ForwardDataAccessError(
                "FORWARD-001 SIP data is unavailable for the requested recent interval "
                "under the current Alpaca subscription; no IEX fallback was attempted. "
                "Build only when the configured SIP entitlement can serve the full interval."
            ) from error
        raise


def _aware_utc(name: str, value: datetime) -> datetime:
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f"{name} must be timezone-aware")
    return value.astimezone(timezone.utc)


def _temporary_path(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    os.close(fd)
    return Path(name)


def _write_json(path: Path, value: object) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as output:
        json.dump(value, output, indent=2, sort_keys=True, allow_nan=False)
        output.write("\n")


def _git_commit(root: Path) -> str:
    return subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, check=True,
                          capture_output=True, text=True).stdout.strip()
