"""Build fixed EMA-baseline target states from Phase 1 features."""

import csv
from collections.abc import Iterable
from datetime import datetime
from math import isfinite
from pathlib import Path

from trading_engine.data.alignment import validate_aligned_bars
from trading_engine.data.models import OHLCVBar
from trading_engine.features.ema import EMAFeatureRow
from trading_engine.strategies.ema_baseline import (
    EMABaselineSignalRow,
    generate_ema_baseline_signals,
)

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data" / "processed" / "phase1_features_hourly.csv"
OUTPUT = ROOT / "data" / "processed" / "phase1_signals_hourly.csv"
FEATURE_FIELDS = (
    "symbol", "timestamp", "open", "high", "low", "close", "volume",
    "ema_20", "ema_100",
)
OUTPUT_FIELDS = (*FEATURE_FIELDS, "signal")


def _optional_finite_float(value: str, field: str) -> float | None:
    if not value.strip():
        return None
    number = float(value)
    if not isfinite(number):
        raise ValueError(f"{field} must be finite when present")
    return number


def read_feature_rows(path: Path) -> list[EMAFeatureRow]:
    """Read the deterministic feature CSV without filling missing EMAs."""

    with path.open("r", encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source)
        if reader.fieldnames != list(FEATURE_FIELDS):
            raise ValueError(f"CSV header must be exactly {list(FEATURE_FIELDS)!r}")
        rows = [
            EMAFeatureRow(
                bar=OHLCVBar(
                    symbol=row["symbol"],
                    timestamp=datetime.fromisoformat(row["timestamp"]),
                    open=float(row["open"]),
                    high=float(row["high"]),
                    low=float(row["low"]),
                    close=float(row["close"]),
                    volume=float(row["volume"]),
                ),
                ema_20=_optional_finite_float(row["ema_20"], "ema_20"),
                ema_100=_optional_finite_float(row["ema_100"], "ema_100"),
            )
            for row in reader
        ]
    validate_aligned_bars(row.bar for row in rows)
    return rows


def write_signal_rows(path: Path, rows: Iterable[EMABaselineSignalRow]) -> None:
    with path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=OUTPUT_FIELDS, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            feature = row.feature
            bar = feature.bar
            writer.writerow(
                {
                    "symbol": bar.symbol,
                    "timestamp": bar.timestamp.isoformat(),
                    "open": bar.open,
                    "high": bar.high,
                    "low": bar.low,
                    "close": bar.close,
                    "volume": bar.volume,
                    "ema_20": "" if feature.ema_20 is None else feature.ema_20,
                    "ema_100": "" if feature.ema_100 is None else feature.ema_100,
                    "signal": "" if row.signal is None else row.signal.value,
                }
            )


def main() -> None:
    signals = generate_ema_baseline_signals(read_feature_rows(SOURCE))
    temporary = OUTPUT.with_name(f".{OUTPUT.name}.tmp")
    try:
        write_signal_rows(temporary, signals)
        temporary.replace(OUTPUT)
    finally:
        temporary.unlink(missing_ok=True)
    print(f"Wrote {len(signals):,} signal rows to {OUTPUT}")


if __name__ == "__main__":
    main()
