"""Deterministic, no-imputation alignment for the Phase 1 research panel."""

from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter, defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from trading_engine.data.models import OHLCVBar
from trading_engine.data.validation import validate_bars

REQUIRED_SYMBOLS = ("SPY", "QQQ", "IWM", "DIA")
CSV_FIELDS = ("symbol", "timestamp", "open", "high", "low", "close", "volume")
HOLDOUT_START = datetime(2025, 1, 1, tzinfo=timezone.utc)
NO_IMPUTATION_STATEMENT = (
    "No imputation was performed; incomplete timestamps were removed in full."
)


class AlignmentError(ValueError):
    """Raised when bars cannot form the locked Phase 1 panel."""


@dataclass(frozen=True, slots=True)
class AlignmentResult:
    bars: tuple[OHLCVBar, ...]
    source_row_count: int
    source_timestamp_count: int
    common_timestamp_count: int
    incomplete_timestamps_removed: int
    rows_removed: int
    missing_observations_per_symbol: dict[str, int]


def align_phase_one_bars(
    bars: Iterable[OHLCVBar], *, observation_end: datetime = HOLDOUT_START,
) -> AlignmentResult:
    """Retain only timestamps containing exactly one valid bar for every ETF."""

    source = tuple(bars)
    problems = {name: indexes for name, indexes in validate_bars(source).items() if indexes}
    if problems:
        raise AlignmentError(f"source bars failed validation: {problems}")
    observed = {bar.symbol for bar in source}
    if observed != set(REQUIRED_SYMBOLS):
        missing = sorted(set(REQUIRED_SYMBOLS) - observed)
        unexpected = sorted(observed - set(REQUIRED_SYMBOLS))
        raise AlignmentError(
            f"required universe mismatch; missing={missing}, unexpected={unexpected}"
        )

    by_timestamp: dict[datetime, list[OHLCVBar]] = defaultdict(list)
    timestamps_by_symbol = {symbol: set() for symbol in REQUIRED_SYMBOLS}
    for bar in source:
        timestamp = bar.timestamp.astimezone(timezone.utc)
        if timestamp >= observation_end:
            raise AlignmentError(
                f"source bars must be before {observation_end.date().isoformat()}"
            )
        by_timestamp[timestamp].append(bar)
        timestamps_by_symbol[bar.symbol].add(timestamp)

    all_timestamps = set(by_timestamp)
    common = set.intersection(*timestamps_by_symbol.values())
    aligned = tuple(sorted(
        (bar for timestamp in common for bar in by_timestamp[timestamp]),
        key=lambda bar: (bar.timestamp.astimezone(timezone.utc), bar.symbol),
    ))
    validate_aligned_bars(aligned, observation_end=observation_end)
    return AlignmentResult(
        bars=aligned,
        source_row_count=len(source),
        source_timestamp_count=len(all_timestamps),
        common_timestamp_count=len(common),
        incomplete_timestamps_removed=len(all_timestamps - common),
        rows_removed=len(source) - len(aligned),
        missing_observations_per_symbol={
            symbol: len(all_timestamps - timestamps)
            for symbol, timestamps in timestamps_by_symbol.items()
        },
    )


def validate_aligned_bars(
    bars: Iterable[OHLCVBar], *, observation_end: datetime = HOLDOUT_START,
) -> None:
    """Validate all structural and value invariants of an aligned panel."""

    rows = tuple(bars)
    problems = {name: indexes for name, indexes in validate_bars(rows).items() if indexes}
    if problems:
        raise AlignmentError(f"aligned bars failed validation: {problems}")
    expected_order = tuple(sorted(
        rows, key=lambda bar: (bar.timestamp.astimezone(timezone.utc), bar.symbol)
    ))
    if rows != expected_order:
        raise AlignmentError("aligned bars are not deterministically ordered")
    groups: dict[datetime, Counter[str]] = defaultdict(Counter)
    for bar in rows:
        timestamp = bar.timestamp.astimezone(timezone.utc)
        if timestamp >= observation_end:
            raise AlignmentError(
                f"aligned bars must be before {observation_end.date().isoformat()}"
            )
        groups[timestamp][bar.symbol] += 1
    expected = Counter({symbol: 1 for symbol in REQUIRED_SYMBOLS})
    if any(counts != expected for counts in groups.values()):
        raise AlignmentError("every timestamp must contain each required symbol exactly once")


def read_bars(path: Path | str) -> list[OHLCVBar]:
    """Read the locked OHLCV CSV representation."""

    with Path(path).open("r", encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source)
        if reader.fieldnames != list(CSV_FIELDS):
            raise AlignmentError(f"CSV header must be exactly {list(CSV_FIELDS)!r}")
        try:
            return [OHLCVBar(
                symbol=row["symbol"], timestamp=datetime.fromisoformat(row["timestamp"]),
                open=float(row["open"]), high=float(row["high"]), low=float(row["low"]),
                close=float(row["close"]), volume=float(row["volume"]),
            ) for row in reader]
        except (KeyError, TypeError, ValueError) as error:
            raise AlignmentError(f"invalid source CSV: {error}") from error


def write_bars(path: Path | str, bars: Iterable[OHLCVBar]) -> None:
    with Path(path).open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=CSV_FIELDS, lineterminator="\n")
        writer.writeheader()
        for bar in bars:
            writer.writerow({
                "symbol": bar.symbol,
                "timestamp": bar.timestamp.astimezone(timezone.utc).isoformat(),
                "open": bar.open, "high": bar.high, "low": bar.low,
                "close": bar.close, "volume": bar.volume,
            })


def sha256_file(path: Path | str) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_alignment_metadata(
    result: AlignmentResult, *, source_sha256: str, aligned_sha256: str,
    git_commit: str,
) -> dict[str, object]:
    return {
        "source_dataset_sha256": source_sha256,
        "aligned_dataset_sha256": aligned_sha256,
        "required_symbols": list(REQUIRED_SYMBOLS),
        "source_row_count": result.source_row_count,
        "aligned_row_count": len(result.bars),
        "source_timestamp_count": result.source_timestamp_count,
        "common_timestamp_count": result.common_timestamp_count,
        "incomplete_timestamps_removed": result.incomplete_timestamps_removed,
        "rows_removed": result.rows_removed,
        "missing_observations_per_symbol_before_alignment": result.missing_observations_per_symbol,
        "no_imputation": True,
        "no_imputation_statement": NO_IMPUTATION_STATEMENT,
        "git_commit": git_commit,
        "worktree_clean": True,
    }


def write_metadata(path: Path | str, metadata: dict[str, object]) -> None:
    with Path(path).open("w", encoding="utf-8", newline="\n") as output:
        json.dump(metadata, output, indent=2, sort_keys=True)
        output.write("\n")
