"""Build, but never backtest, the locked HOLDOUT-001 signal dataset."""

from pathlib import Path

from trading_engine.data.alpaca_client import AlpacaHistoricalDataClient
from trading_engine.data.holdout_dataset import build_locked_holdout_dataset

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    artifacts = build_locked_holdout_dataset(
        AlpacaHistoricalDataClient(), root=ROOT,
        config_path=ROOT / "config" / "frozen_system_v1_1.json",
        development_path=ROOT / "data" / "processed" / "phase1_aligned_hourly.csv",
        development_metadata_path=ROOT / "data" / "processed" / "phase1_aligned_hourly.metadata.json",
        output_path=ROOT / "data" / "holdout" / "holdout_signals_hourly.csv",
        warmup_path=ROOT / "data" / "holdout" / "holdout_warmup_hourly.csv",
        metadata_path=ROOT / "data" / "holdout" / "holdout_dataset.metadata.json")
    print(f"Wrote {artifacts.row_count:,} locked holdout signal rows to {artifacts.csv_path}")


if __name__ == "__main__": main()
