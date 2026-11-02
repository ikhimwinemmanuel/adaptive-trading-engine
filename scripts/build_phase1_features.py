"""Build deterministic EMA features from the aligned Phase 1 panel."""

import csv
from collections.abc import Iterable
from pathlib import Path

from trading_engine.data.alignment import read_bars, validate_aligned_bars
from trading_engine.features.ema import EMAFeatureRow, calculate_ema_features

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data" / "processed" / "phase1_aligned_hourly.csv"
OUTPUT = ROOT / "data" / "processed" / "phase1_features_hourly.csv"
OUTPUT_FIELDS = (
    "symbol",
    "timestamp",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "ema_20",
    "ema_100",
)


def write_feature_rows(path: Path, rows: Iterable[EMAFeatureRow]) -> None:
    """Write all source bars, using blank fields for EMA warm-up rows."""

    with path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=OUTPUT_FIELDS, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            bar = row.bar
            writer.writerow(
                {
                    "symbol": bar.symbol,
                    "timestamp": bar.timestamp.isoformat(),
                    "open": bar.open,
                    "high": bar.high,
                    "low": bar.low,
                    "close": bar.close,
                    "volume": bar.volume,
                    "ema_20": "" if row.ema_20 is None else row.ema_20,
                    "ema_100": "" if row.ema_100 is None else row.ema_100,
                }
            )


def main() -> None:
    bars = read_bars(SOURCE)
    validate_aligned_bars(bars)
    features = calculate_ema_features(bars)
    temporary = OUTPUT.with_name(f".{OUTPUT.name}.tmp")
    try:
        write_feature_rows(temporary, features)
        temporary.replace(OUTPUT)
    finally:
        temporary.unlink(missing_ok=True)
    print(f"Wrote {len(features):,} feature rows to {OUTPUT}")


if __name__ == "__main__":
    main()
