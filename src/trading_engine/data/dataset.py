"""Build the locked Phase 1 historical research dataset."""

import csv
import hashlib
import json
import re
import subprocess
from collections import Counter
from dataclasses import dataclass
from datetime import date, datetime, time, timezone
from pathlib import Path
from typing import Iterator
from zoneinfo import ZoneInfo

from alpaca.data.enums import Adjustment, DataFeed

from trading_engine.data.alpaca_client import AlpacaHistoricalDataClient
from trading_engine.data.models import OHLCVBar
from trading_engine.data.session_filter import (
    CALENDAR_LIBRARY,
    CALENDAR_LIBRARY_VERSION,
    NEW_YORK_TIMEZONE,
    NYSE_CALENDAR_NAME,
    filter_phase_one_session_bars,
)
from trading_engine.data.validation import validate_bars

PHASE_ONE_SYMBOLS = ("SPY", "QQQ", "IWM", "DIA")
DEVELOPMENT_START = date(2016, 1, 1)
DEVELOPMENT_END = date(2024, 12, 31)
HOLDOUT_START = date(2025, 1, 1)

_HOLDOUT_START_UTC = datetime(2025, 1, 1, tzinfo=timezone.utc)
_CSV_FIELDS = ("symbol", "timestamp", "open", "high", "low", "close", "volume")
_REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
_NEW_YORK = ZoneInfo("America/New_York")
_FINAL_INCLUDED_BAR_END = time(15, 59, 59, 999999)


class DatasetIntegrityError(ValueError):
    """Raised when fetched data violates the locked dataset rules."""


@dataclass(frozen=True, slots=True)
class DatasetArtifacts:
    """Paths and identity information for a completed dataset build."""

    csv_path: Path
    metadata_path: Path
    row_count: int
    csv_sha256: str


def build_phase_one_dataset(
    client: AlpacaHistoricalDataClient,
    *,
    start_date: date = DEVELOPMENT_START,
    end_date: date = DEVELOPMENT_END,
    data_root: Path | str | None = None,
) -> DatasetArtifacts:
    """Fetch, filter, validate, and save the Phase 1 development dataset."""

    git_commit = require_clean_worktree()
    _validate_requested_dates(start_date, end_date)

    raw_bars: list[OHLCVBar] = []
    for chunk_start, chunk_end in _yearly_chunks(start_date, end_date):
        chunk = list(
            client.fetch_bars(
                list(PHASE_ONE_SYMBOLS),
                chunk_start,
                chunk_end,
                feed=DataFeed.SIP,
            )
        )
        _raise_bar_validation_errors(chunk, "raw chunk")
        _reject_unexpected_symbols(chunk)
        raw_bars.extend(chunk)

    _raise_bar_validation_errors(raw_bars, "combined raw data")
    _validate_symbol_coverage(raw_bars)
    _validate_timestamp_range(raw_bars, start_date, end_date)

    filtered_bars = filter_phase_one_session_bars(raw_bars)
    filtered_bars.sort(key=lambda bar: (bar.timestamp, bar.symbol))

    _raise_bar_validation_errors(filtered_bars, "filtered data")
    _validate_symbol_coverage(filtered_bars)
    _validate_timestamp_range(filtered_bars, start_date, end_date)
    if filter_phase_one_session_bars(filtered_bars) != filtered_bars:
        raise DatasetIntegrityError("filtered data contains disallowed session bars")

    root = _REPOSITORY_ROOT / "data" if data_root is None else Path(data_root)
    raw_directory = root / "raw"
    processed_directory = root / "processed"
    csv_path = processed_directory / "phase1_development_hourly.csv"
    metadata_path = processed_directory / "phase1_development_hourly.metadata.json"
    raw_directory.mkdir(parents=True, exist_ok=True)
    processed_directory.mkdir(parents=True, exist_ok=True)

    temporary_csv_path = processed_directory / f".{csv_path.name}.tmp"
    temporary_metadata_path = processed_directory / f".{metadata_path.name}.tmp"
    try:
        _write_csv(temporary_csv_path, filtered_bars)
        metadata_path.unlink(missing_ok=True)
        temporary_csv_path.replace(csv_path)
        checksum = _sha256(csv_path)
        metadata = _build_metadata(
            filtered_bars,
            start_date=start_date,
            end_date=end_date,
            csv_sha256=checksum,
            git_commit=git_commit,
        )
        _write_metadata(temporary_metadata_path, metadata)

        final_git_commit = require_clean_worktree()
        if final_git_commit != git_commit:
            raise RuntimeError("Git commit changed during the dataset build; run it again")

        temporary_metadata_path.replace(metadata_path)
    finally:
        temporary_csv_path.unlink(missing_ok=True)
        temporary_metadata_path.unlink(missing_ok=True)

    return DatasetArtifacts(
        csv_path=csv_path,
        metadata_path=metadata_path,
        row_count=len(filtered_bars),
        csv_sha256=checksum,
    )


def require_clean_worktree() -> str:
    """Return the current commit or refuse to build from uncommitted code."""

    commit = _get_git_commit()
    if commit is None:
        raise RuntimeError(
            "Cannot determine the Git commit for the Phase 1 dataset build"
        )

    changes = _get_git_worktree_changes()
    if changes is None:
        raise RuntimeError(
            "Cannot verify that the Git worktree is clean for the Phase 1 dataset build"
        )
    if changes:
        raise RuntimeError(
            "Phase 1 dataset build requires a clean Git worktree. "
            "Commit or discard tracked changes before building; commit or remove "
            "non-ignored untracked files."
        )

    return commit


def _validate_requested_dates(start_date: date, end_date: date) -> None:
    for name, value in (("start_date", start_date), ("end_date", end_date)):
        if isinstance(value, datetime) or not isinstance(value, date):
            raise TypeError(f"{name} must be a date")

    if start_date < DEVELOPMENT_START:
        raise ValueError(f"start_date must not be before {DEVELOPMENT_START.isoformat()}")
    if end_date >= HOLDOUT_START:
        raise ValueError(
            f"end_date must be before the holdout start {HOLDOUT_START.isoformat()}"
        )
    if start_date > end_date:
        raise ValueError("start_date must not be after end_date")


def _yearly_chunks(
    start_date: date,
    end_date: date,
) -> Iterator[tuple[datetime, datetime]]:
    for year in range(start_date.year, end_date.year + 1):
        chunk_start_date = max(start_date, date(year, 1, 1))
        chunk_end_date = min(end_date, date(year, 12, 31))
        yield (
            datetime.combine(
                chunk_start_date,
                time.min,
                tzinfo=_NEW_YORK,
            ).astimezone(timezone.utc),
            datetime.combine(
                chunk_end_date,
                _FINAL_INCLUDED_BAR_END,
                tzinfo=_NEW_YORK,
            ).astimezone(timezone.utc),
        )


def _raise_bar_validation_errors(bars: list[OHLCVBar], label: str) -> None:
    problems = {
        rule: indexes
        for rule, indexes in validate_bars(bars).items()
        if indexes
    }
    if problems:
        raise DatasetIntegrityError(f"{label} failed validation: {problems}")


def _reject_unexpected_symbols(bars: list[OHLCVBar]) -> None:
    unexpected = sorted({bar.symbol for bar in bars} - set(PHASE_ONE_SYMBOLS))
    if unexpected:
        raise DatasetIntegrityError(f"unexpected symbols returned: {unexpected}")


def _validate_symbol_coverage(bars: list[OHLCVBar]) -> None:
    _reject_unexpected_symbols(bars)
    observed = {bar.symbol for bar in bars}
    missing = sorted(set(PHASE_ONE_SYMBOLS) - observed)
    if missing:
        raise DatasetIntegrityError(f"expected symbols have no rows: {missing}")


def _validate_timestamp_range(
    bars: list[OHLCVBar],
    start_date: date,
    end_date: date,
) -> None:
    for index, bar in enumerate(bars):
        timestamp_utc = bar.timestamp.astimezone(timezone.utc)
        market_date = bar.timestamp.astimezone(_NEW_YORK).date()
        if timestamp_utc >= _HOLDOUT_START_UTC or market_date >= HOLDOUT_START:
            raise DatasetIntegrityError(
                f"row {index} belongs to the locked holdout period"
            )
        if not start_date <= market_date <= end_date:
            raise DatasetIntegrityError(
                f"row {index} is outside the requested development period"
            )


def _write_csv(path: Path, bars: list[OHLCVBar]) -> None:
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=_CSV_FIELDS, lineterminator="\n")
        writer.writeheader()
        for bar in bars:
            writer.writerow(
                {
                    "symbol": bar.symbol,
                    "timestamp": _iso_utc(bar.timestamp),
                    "open": bar.open,
                    "high": bar.high,
                    "low": bar.low,
                    "close": bar.close,
                    "volume": bar.volume,
                }
            )


def _build_metadata(
    bars: list[OHLCVBar],
    *,
    start_date: date,
    end_date: date,
    csv_sha256: str,
    git_commit: str,
) -> dict[str, object]:
    counts = Counter(bar.symbol for bar in bars)
    rows_per_symbol = {symbol: counts[symbol] for symbol in PHASE_ONE_SYMBOLS}
    earliest = {
        symbol: _iso_utc(min(bar.timestamp for bar in bars if bar.symbol == symbol))
        for symbol in PHASE_ONE_SYMBOLS
    }
    latest = {
        symbol: _iso_utc(max(bar.timestamp for bar in bars if bar.symbol == symbol))
        for symbol in PHASE_ONE_SYMBOLS
    }

    return {
        "symbols": list(PHASE_ONE_SYMBOLS),
        "requested_start_date": start_date.isoformat(),
        "requested_end_date": end_date.isoformat(),
        "alpaca_feed": DataFeed.SIP.value,
        "adjustment_mode": Adjustment.ALL.value,
        "session_filter_rule": {
            "timezone": NEW_YORK_TIMEZONE,
            "exchange_calendar": NYSE_CALENDAR_NAME,
            "calendar_library": CALENDAR_LIBRARY,
            "calendar_library_version": CALENDAR_LIBRARY_VERSION,
            "bar_duration": "1 hour",
            "description": (
                "retain clock-aligned bars only when the full one-hour interval "
                "is inside the official regular session"
            ),
            "normal_session_start_times": [
                "10:00",
                "11:00",
                "12:00",
                "13:00",
                "14:00",
                "15:00",
            ],
            "shortened_sessions": "retain fewer bars according to market_close",
        },
        "number_of_rows": len(bars),
        "rows_per_symbol": rows_per_symbol,
        "earliest_timestamp_per_symbol": earliest,
        "latest_timestamp_per_symbol": latest,
        "creation_timestamp": _iso_utc(_current_utc_time()),
        "git_commit": git_commit,
        "worktree_clean": True,
        "csv_sha256": csv_sha256,
    }


def _write_metadata(path: Path, metadata: dict[str, object]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as file:
        json.dump(metadata, file, indent=2, sort_keys=True)
        file.write("\n")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _iso_utc(timestamp: datetime) -> str:
    return timestamp.astimezone(timezone.utc).isoformat()


def _current_utc_time() -> datetime:
    return datetime.now(timezone.utc)


def _get_git_commit() -> str | None:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--verify", "HEAD"],
            cwd=_REPOSITORY_ROOT,
            capture_output=True,
            text=True,
            check=False,
            timeout=5,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None

    commit = result.stdout.strip()
    if result.returncode != 0 or re.fullmatch(r"[0-9a-fA-F]{40,64}", commit) is None:
        return None
    return commit.lower()


def _get_git_worktree_changes() -> list[str] | None:
    try:
        result = subprocess.run(
            ["git", "status", "--porcelain=v1", "--untracked-files=normal"],
            cwd=_REPOSITORY_ROOT,
            capture_output=True,
            text=True,
            check=False,
            timeout=5,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None

    if result.returncode != 0:
        return None
    return [line for line in result.stdout.splitlines() if line]
