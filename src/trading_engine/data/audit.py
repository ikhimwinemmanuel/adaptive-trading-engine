"""Read-only structural auditing for the Phase 1 development dataset."""

import csv
import hashlib
import json
from collections import Counter
from datetime import date, datetime, timezone
from math import isfinite
from pathlib import Path
from zoneinfo import ZoneInfo

from trading_engine.data.session_filter import (
    CALENDAR_LIBRARY,
    CALENDAR_LIBRARY_VERSION,
    NEW_YORK_TIMEZONE,
    NYSE_CALENDAR_NAME,
    RegularSession,
    get_nyse_regular_sessions,
    is_phase_one_session_start,
    phase_one_bar_starts,
)

EXPECTED_SYMBOLS = ("SPY", "QQQ", "IWM", "DIA")
CSV_FIELDS = ("symbol", "timestamp", "open", "high", "low", "close", "volume")
PRICE_FIELDS = ("open", "high", "low", "close")
NUMERIC_FIELDS = (*PRICE_FIELDS, "volume")
HOLDOUT_START = datetime(2025, 1, 1, tzinfo=timezone.utc)

_REPOSITORY_ROOT = Path(__file__).parents[3]
DEFAULT_CSV_PATH = (
    _REPOSITORY_ROOT / "data" / "processed" / "phase1_development_hourly.csv"
)
DEFAULT_METADATA_PATH = (
    _REPOSITORY_ROOT
    / "data"
    / "processed"
    / "phase1_development_hourly.metadata.json"
)
DEFAULT_AUDIT_PATH = (
    _REPOSITORY_ROOT
    / "data"
    / "processed"
    / "phase1_development_hourly.audit.json"
)


class DatasetAuditError(ValueError):
    """Raised when an audit input cannot be read as the expected dataset format."""


def audit_phase_one_dataset(
    csv_path: Path | str,
    metadata_path: Path | str,
) -> dict[str, object]:
    """Audit a local Phase 1 CSV without modifying it or repairing any rows."""

    source_path = Path(csv_path)
    metadata = _read_metadata(Path(metadata_path))
    actual_checksum = _sha256(source_path)
    expected_checksum = metadata.get("csv_sha256")
    checksum_match = (
        isinstance(expected_checksum, str)
        and expected_checksum.lower() == actual_checksum
    )

    new_york = ZoneInfo(NEW_YORK_TIMEZONE)
    row_count = 0
    rows_by_symbol: Counter[str] = Counter()
    observed_symbols: set[str] = set()
    timestamps_by_symbol = {symbol: set() for symbol in EXPECTED_SYMBOLS}
    session_timestamps: list[datetime] = []
    seen_identities: set[tuple[str, datetime]] = set()
    invalid_rows: set[int] = set()

    missing_value_count = 0
    missing_symbol_count = 0
    symbol_violation_count = 0
    timestamp_violation_count = 0
    timezone_awareness_violation_count = 0
    holdout_violation_count = 0
    allowed_session_violation_count = 0
    duplicate_count = 0
    order_violation_count = 0
    unparseable_numeric_value_count = 0
    non_finite_value_count = 0
    non_positive_price_count = 0
    negative_volume_count = 0
    ohlc_relationship_violation_count = 0
    previous_sort_key: tuple[datetime, str] | None = None

    with source_path.open("r", encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source)
        if reader.fieldnames != list(CSV_FIELDS):
            raise DatasetAuditError(
                f"CSV header must be exactly {list(CSV_FIELDS)!r}; "
                f"received {reader.fieldnames!r}"
            )

        for row_number, row in enumerate(reader, start=2):
            row_count += 1
            row_is_invalid = False

            symbol_value = row.get("symbol")
            symbol: str | None = None
            if _is_missing(symbol_value):
                missing_value_count += 1
                missing_symbol_count += 1
                symbol_violation_count += 1
                row_is_invalid = True
            else:
                symbol = str(symbol_value)
                observed_symbols.add(symbol)
                rows_by_symbol[symbol] += 1
                if symbol not in EXPECTED_SYMBOLS:
                    symbol_violation_count += 1
                    row_is_invalid = True

            timestamp_value = row.get("timestamp")
            timestamp_utc: datetime | None = None
            if _is_missing(timestamp_value):
                missing_value_count += 1
                timestamp_violation_count += 1
                row_is_invalid = True
            else:
                try:
                    timestamp = datetime.fromisoformat(str(timestamp_value))
                except ValueError:
                    timestamp_violation_count += 1
                    row_is_invalid = True
                else:
                    if timestamp.tzinfo is None or timestamp.utcoffset() is None:
                        timestamp_violation_count += 1
                        timezone_awareness_violation_count += 1
                        row_is_invalid = True
                    else:
                        timestamp_utc = timestamp.astimezone(timezone.utc)

            if timestamp_utc is not None and timestamp_utc >= HOLDOUT_START:
                holdout_violation_count += 1
                if row_is_invalid:
                    invalid_rows.add(row_number)
                # Do not inspect any OHLCV values from a holdout-period row.
                continue

            if timestamp_utc is not None:
                session_timestamps.append(timestamp_utc)

                if symbol is not None:
                    identity = (symbol, timestamp_utc)
                    if identity in seen_identities:
                        duplicate_count += 1
                    else:
                        seen_identities.add(identity)

                    sort_key = (timestamp_utc, symbol)
                    if previous_sort_key is not None and sort_key < previous_sort_key:
                        order_violation_count += 1
                    previous_sort_key = sort_key

                    if symbol in timestamps_by_symbol:
                        timestamps_by_symbol[symbol].add(timestamp_utc)

            numeric_values: dict[str, float] = {}
            for field in NUMERIC_FIELDS:
                raw_value = row.get(field)
                if _is_missing(raw_value):
                    missing_value_count += 1
                    row_is_invalid = True
                    continue

                try:
                    number = float(str(raw_value))
                except ValueError:
                    unparseable_numeric_value_count += 1
                    row_is_invalid = True
                    continue

                if not isfinite(number):
                    non_finite_value_count += 1
                    row_is_invalid = True
                    continue

                numeric_values[field] = number
                if field in PRICE_FIELDS and number <= 0:
                    non_positive_price_count += 1
                    row_is_invalid = True
                elif field == "volume" and number < 0:
                    negative_volume_count += 1
                    row_is_invalid = True

            if all(field in numeric_values for field in PRICE_FIELDS):
                open_price = numeric_values["open"]
                high_price = numeric_values["high"]
                low_price = numeric_values["low"]
                close_price = numeric_values["close"]
                if (
                    high_price < open_price
                    or high_price < close_price
                    or high_price < low_price
                    or low_price > open_price
                    or low_price > close_price
                    or low_price > high_price
                ):
                    ohlc_relationship_violation_count += 1
                    row_is_invalid = True

            if row_is_invalid:
                invalid_rows.add(row_number)

    if session_timestamps:
        market_dates = [
            timestamp.astimezone(new_york).date()
            for timestamp in session_timestamps
        ]
        sessions = get_nyse_regular_sessions(min(market_dates), max(market_dates))
        allowed_session_violation_count = sum(
            not is_phase_one_session_start(timestamp, sessions)
            for timestamp in session_timestamps
        )
    else:
        sessions = {}

    rows_per_symbol = {
        symbol: rows_by_symbol[symbol] for symbol in EXPECTED_SYMBOLS
    }
    observed_symbol_list = sorted(observed_symbols)
    missing_expected_symbols = sorted(set(EXPECTED_SYMBOLS) - observed_symbols)
    unexpected_symbols = sorted(observed_symbols - set(EXPECTED_SYMBOLS))
    exact_symbols_match = not missing_expected_symbols and not unexpected_symbols

    coverage = _build_coverage_report(timestamps_by_symbol, new_york, sessions)
    metadata_total_rows_match = metadata.get("number_of_rows") == row_count
    metadata_rows_per_symbol_match = (
        metadata.get("rows_per_symbol") == rows_per_symbol
    )
    metadata_symbols = metadata.get("symbols")
    metadata_symbols_match = (
        isinstance(metadata_symbols, list)
        and len(metadata_symbols) == len(EXPECTED_SYMBOLS)
        and set(metadata_symbols) == set(EXPECTED_SYMBOLS)
    )

    deterministically_ordered = (
        order_violation_count == 0
        and timestamp_violation_count == 0
        and missing_symbol_count == 0
    )
    audit_passed = all(
        (
            checksum_match,
            exact_symbols_match,
            symbol_violation_count == 0,
            not invalid_rows,
            holdout_violation_count == 0,
            allowed_session_violation_count == 0,
            duplicate_count == 0,
            deterministically_ordered,
            metadata_total_rows_match,
            metadata_rows_per_symbol_match,
            metadata_symbols_match,
        )
    )

    return {
        "audit_passed": audit_passed,
        "total_rows": row_count,
        "rows_per_symbol": rows_per_symbol,
        "observed_symbols": observed_symbol_list,
        "exact_symbols_match": exact_symbols_match,
        "missing_expected_symbols": missing_expected_symbols,
        "unexpected_symbols": unexpected_symbols,
        "duplicate_count": duplicate_count,
        "invalid_value_count": len(invalid_rows),
        "missing_value_count": missing_value_count,
        "unparseable_numeric_value_count": unparseable_numeric_value_count,
        "non_finite_value_count": non_finite_value_count,
        "non_positive_price_count": non_positive_price_count,
        "negative_volume_count": negative_volume_count,
        "ohlc_relationship_violation_count": ohlc_relationship_violation_count,
        "timestamp_violation_count": timestamp_violation_count,
        "timezone_awareness_violation_count": timezone_awareness_violation_count,
        "holdout_violation_count": holdout_violation_count,
        "allowed_session_violation_count": allowed_session_violation_count,
        "deterministically_ordered": deterministically_ordered,
        "order_violation_count": order_violation_count,
        "checksum_match": checksum_match,
        "expected_csv_sha256": expected_checksum,
        "actual_csv_sha256": actual_checksum,
        "metadata_total_rows_match": metadata_total_rows_match,
        "metadata_rows_per_symbol_match": metadata_rows_per_symbol_match,
        "metadata_symbols_match": metadata_symbols_match,
        "exchange_calendar": NYSE_CALENDAR_NAME,
        "calendar_library": CALENDAR_LIBRARY,
        "calendar_library_version": CALENDAR_LIBRARY_VERSION,
        **coverage,
    }


def write_audit_report(report: dict[str, object], report_path: Path | str) -> None:
    """Write a deterministic JSON audit report."""

    destination = Path(report_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8", newline="\n") as output:
        json.dump(report, output, indent=2, sort_keys=True)
        output.write("\n")


def _build_coverage_report(
    timestamps_by_symbol: dict[str, set[datetime]],
    new_york: ZoneInfo,
    sessions: dict[date, RegularSession],
) -> dict[str, object]:
    all_timestamps = set().union(*timestamps_by_symbol.values())
    common_timestamps = set.intersection(*timestamps_by_symbol.values())
    partial_timestamps = all_timestamps - common_timestamps

    missing_by_symbol = {
        symbol: sorted(all_timestamps - timestamps)
        for symbol, timestamps in timestamps_by_symbol.items()
    }
    missing_timestamps_per_symbol = {
        symbol: [_iso_utc(timestamp) for timestamp in timestamps]
        for symbol, timestamps in missing_by_symbol.items()
    }
    missing_local_timestamps_per_symbol = {
        symbol: [timestamp.astimezone(new_york).isoformat() for timestamp in timestamps]
        for symbol, timestamps in missing_by_symbol.items()
    }
    missing_dates_per_symbol = {
        symbol: sorted(
            {
                timestamp.astimezone(new_york).date().isoformat()
                for timestamp in timestamps
            }
        )
        for symbol, timestamps in missing_by_symbol.items()
    }

    missing_combinations = []
    partial_coverage = []
    for timestamp in sorted(partial_timestamps):
        present = sorted(
            symbol
            for symbol, timestamps in timestamps_by_symbol.items()
            if timestamp in timestamps
        )
        missing = sorted(set(EXPECTED_SYMBOLS) - set(present))
        eastern_timestamp = timestamp.astimezone(new_york)
        partial_coverage.append(
            {
                "timestamp": _iso_utc(timestamp),
                "eastern_timestamp": eastern_timestamp.isoformat(),
                "present_symbols": present,
                "missing_symbols": missing,
            }
        )
        for symbol in missing:
            missing_combinations.append(
                {
                    "symbol": symbol,
                    "timestamp": _iso_utc(timestamp),
                    "eastern_timestamp": eastern_timestamp.isoformat(),
                    "eastern_date": eastern_timestamp.date().isoformat(),
                }
            )

    observed_dates = sorted(
        {timestamp.astimezone(new_york).date() for timestamp in all_timestamps}
    )
    shared_missing_starts: dict[str, list[str]] = {}
    official_early_close_dates: list[str] = []
    non_trading_dates_with_bars: list[str] = []
    for market_date in observed_dates:
        session = sessions.get(market_date)
        if session is None:
            non_trading_dates_with_bars.append(market_date.isoformat())
            continue
        if session.is_early_close:
            official_early_close_dates.append(market_date.isoformat())

        missing_starts = [
            start.strftime("%H:%M")
            for start in phase_one_bar_starts(session)
            if start not in all_timestamps
        ]
        if missing_starts:
            shared_missing_starts[market_date.isoformat()] = missing_starts

    return {
        "union_timestamp_count": len(all_timestamps),
        "common_timestamp_count": len(common_timestamps),
        "partial_coverage_timestamp_count": len(partial_timestamps),
        "complete_cross_symbol_coverage": not partial_timestamps,
        "missing_timestamp_count_per_symbol": {
            symbol: len(timestamps) for symbol, timestamps in missing_by_symbol.items()
        },
        "missing_timestamps_per_symbol": missing_timestamps_per_symbol,
        "missing_local_timestamps_per_symbol": missing_local_timestamps_per_symbol,
        "missing_dates_per_symbol": missing_dates_per_symbol,
        "missing_symbol_timestamp_combinations": missing_combinations,
        "partial_coverage_by_timestamp": partial_coverage,
        "observed_market_date_count": len(observed_dates),
        "market_wide_missing_session_starts_by_date": shared_missing_starts,
        "official_early_close_dates": official_early_close_dates,
        "non_trading_dates_with_bars": non_trading_dates_with_bars,
        "calendar_classification": (
            "Expected starts and early closes are classified with the official "
            "NYSE schedule from pandas_market_calendars."
        ),
    }


def _read_metadata(path: Path) -> dict[str, object]:
    try:
        with path.open("r", encoding="utf-8") as source:
            metadata = json.load(source)
    except json.JSONDecodeError as error:
        raise DatasetAuditError(f"metadata is not valid JSON: {error}") from error

    if not isinstance(metadata, dict):
        raise DatasetAuditError("metadata must contain a JSON object")
    return metadata


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _is_missing(value: object) -> bool:
    return value is None or (isinstance(value, str) and not value.strip())


def _iso_utc(timestamp: datetime) -> str:
    return timestamp.astimezone(timezone.utc).isoformat()
