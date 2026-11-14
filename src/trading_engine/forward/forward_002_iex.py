"""Isolated IEX-only data contract for FORWARD-002-IEX."""

from __future__ import annotations

import json
import os
import tempfile
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

from alpaca.data.enums import Adjustment, DataFeed

from trading_engine.data.alignment import (
    NO_IMPUTATION_STATEMENT, REQUIRED_SYMBOLS, align_phase_one_bars,
    sha256_file, write_bars,
)
from trading_engine.data.alpaca_client import AlpacaHistoricalDataClient
from trading_engine.data.models import OHLCVBar
from trading_engine.data.session_filter import (
    BAR_DURATION, CALENDAR_LIBRARY, CALENDAR_LIBRARY_VERSION,
    NEW_YORK_TIMEZONE, NYSE_CALENDAR_NAME, filter_phase_one_session_bars,
)
from trading_engine.data.validation import validate_bars
from trading_engine.features.ema import calculate_ema_features
from trading_engine.forward.engine import newer_completed_eligible_bar_starts

EXPERIMENT_ID = "FORWARD-002-IEX"
WARMUP_START = datetime(2025, 1, 1, tzinfo=timezone.utc)
COMPARABILITY_WARNING = (
    "FORWARD-002-IEX uses IEX market data and is not directly comparable to the "
    "historical SIP experiments."
)
_NY = ZoneInfo(NEW_YORK_TIMEZONE)


@dataclass(frozen=True, slots=True)
class IEXWarmupArtifacts:
    csv_path: Path
    metadata_path: Path
    row_count: int
    sha256: str


def experiment_root(root: Path) -> Path:
    return root / "data" / "forward" / EXPERIMENT_ID


def build_iex_warmup(
    client: AlpacaHistoricalDataClient, *, root: Path, activation: datetime,
    output_path: Path, metadata_path: Path, feed: DataFeed = DataFeed.IEX,
    now_utc: datetime | None = None,
) -> IEXWarmupArtifacts:
    activation = _utc("activation", activation)
    current = _utc("current UTC time", datetime.now(timezone.utc) if now_utc is None else now_utc)
    _require_iex(feed)
    if activation > current:
        raise ValueError(
            "canonical FORWARD-002-IEX warm-up cannot be built before activation; "
            "all pre-activation IEX history must actually exist before publication"
        )
    if activation <= WARMUP_START:
        raise ValueError("activation must be after the fixed IEX warm-up start")
    if output_path.exists() or metadata_path.exists():
        raise FileExistsError("refusing to overwrite canonical FORWARD-002-IEX warm-up")
    raw = _fetch_iex(client, WARMUP_START, activation)
    _validate_download(raw, WARMUP_START, activation)
    complete = tuple(bar for bar in raw if bar.timestamp.astimezone(timezone.utc) + BAR_DURATION <= activation)
    filtered = filter_phase_one_session_bars(complete)
    alignment = align_phase_one_bars(filtered, observation_end=activation)
    if not alignment.bars:
        raise ValueError("IEX warm-up contains no complete aligned observations")
    features = calculate_ema_features(alignment.bars)
    last = {row.bar.symbol: row for row in features[-len(REQUIRED_SYMBOLS):]}
    if set(last) != set(REQUIRED_SYMBOLS) or any(row.ema_100 is None for row in last.values()):
        raise ValueError("IEX warm-up is insufficient for EMA100")
    sessions = {bar.timestamp.astimezone(_NY).date() for bar in alignment.bars}
    if len(sessions) < 21:
        raise ValueError("IEX warm-up lacks 21 completed sessions")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    csv_temp = _temp(output_path); metadata_temp = _temp(metadata_path)
    try:
        write_bars(csv_temp, alignment.bars)
        checksum = sha256_file(csv_temp)
        counts = Counter(bar.symbol for bar in alignment.bars)
        metadata = {
            "experiment_id": EXPERIMENT_ID,
            "activation_timestamp": activation.isoformat(),
            "warmup_start": WARMUP_START.isoformat(),
            "feed": DataFeed.IEX.value, "adjustment": Adjustment.ALL.value,
            "timeframe": "1 hour", "symbols": list(REQUIRED_SYMBOLS),
            "warmup_first_timestamp": alignment.bars[0].timestamp.astimezone(timezone.utc).isoformat(),
            "warmup_last_timestamp": alignment.bars[-1].timestamp.astimezone(timezone.utc).isoformat(),
            "row_count": len(alignment.bars),
            "per_symbol_row_counts": {s: counts[s] for s in REQUIRED_SYMBOLS},
            "completed_session_count": len(sessions), "warmup_sha256": checksum,
            "git_commit": _git_commit(root),
            "session_calendar_rule": {
                "exchange_calendar": NYSE_CALENDAR_NAME, "timezone": NEW_YORK_TIMEZONE,
                "calendar_library": CALENDAR_LIBRARY,
                "calendar_library_version": CALENDAR_LIBRARY_VERSION,
                "rule": "retain clock-aligned bars only when the full one-hour interval lies inside the official regular session",
            },
            "alignment": {"incomplete_timestamps_removed": alignment.incomplete_timestamps_removed,
                          "rows_removed": alignment.rows_removed},
            "no_imputation": True, "no_imputation_statement": NO_IMPUTATION_STATEMENT,
            "performance_exclusion": "Warm-up rows initialize state only and cannot create trades, P&L, equity observations, or forward performance.",
            "comparability_warning": COMPARABILITY_WARNING,
        }
        _json(metadata_temp, metadata)
        os.replace(csv_temp, output_path); os.replace(metadata_temp, metadata_path)
    finally:
        csv_temp.unlink(missing_ok=True); metadata_temp.unlink(missing_ok=True)
    return IEXWarmupArtifacts(output_path, metadata_path, len(alignment.bars), checksum)


def fetch_iex_completed_bars(
    client: AlpacaHistoricalDataClient, *, last_processed_timestamp: datetime,
    observed_at: datetime, output_path: Path, feed: DataFeed = DataFeed.IEX,
) -> tuple[OHLCVBar, ...]:
    last = _utc("last_processed_timestamp", last_processed_timestamp)
    observed = _utc("observed_at", observed_at)
    _require_iex(feed)
    if output_path.exists():
        raise FileExistsError("refusing to overwrite FORWARD-002-IEX bar batch")
    expected = newer_completed_eligible_bar_starts(last, observed)
    if not expected:
        return ()
    start = last + BAR_DURATION
    raw = _fetch_iex(client, start, observed)
    _validate_download(raw, start, observed)
    if not raw:
        raise ValueError("new completed IEX bars should exist, but the provider returned none")
    complete = tuple(bar for bar in raw if bar.timestamp.astimezone(timezone.utc) + BAR_DURATION <= observed)
    if not complete:
        raise ValueError("new completed IEX bars should exist, but none were fully complete")
    alignment = align_phase_one_bars(filter_phase_one_session_bars(complete), observation_end=observed)
    aligned_timestamps = {bar.timestamp.astimezone(timezone.utc) for bar in alignment.bars}
    if set(expected) - aligned_timestamps:
        raise ValueError(
            "IEX response is missing one or more expected complete four-symbol timestamps"
        )
    temporary = _temp(output_path)
    try:
        write_bars(temporary, alignment.bars); os.replace(temporary, output_path)
    finally:
        temporary.unlink(missing_ok=True)
    return alignment.bars


def _require_iex(feed: DataFeed) -> None:
    if feed is not DataFeed.IEX:
        raise ValueError("FORWARD-002-IEX requires IEX exactly; SIP and fallback feeds are forbidden")


def _fetch_iex(client, start, end) -> tuple[OHLCVBar, ...]:
    try:
        return tuple(client.fetch_bars(REQUIRED_SYMBOLS, start, end, feed=DataFeed.IEX))
    except Exception as error:
        raise RuntimeError("FORWARD-002-IEX could not obtain the required IEX data; no feed fallback was attempted") from error


def _validate_download(bars, start, end) -> None:
    problems = {name: indexes for name, indexes in validate_bars(bars).items() if indexes}
    if problems: raise ValueError(f"IEX OHLCV failed validation: {problems}")
    if bars and {bar.symbol for bar in bars} != set(REQUIRED_SYMBOLS):
        raise ValueError("IEX symbol universe mismatch")
    if any(not start <= bar.timestamp.astimezone(timezone.utc) < end for bar in bars):
        raise ValueError("IEX response contains data outside the requested interval")


def _utc(name, value):
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f"{name} must be timezone-aware")
    return value.astimezone(timezone.utc)


def _temp(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    os.close(descriptor); return Path(name)


def _json(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _git_commit(root):
    import subprocess
    return subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, check=True,
                          capture_output=True, text=True).stdout.strip()
