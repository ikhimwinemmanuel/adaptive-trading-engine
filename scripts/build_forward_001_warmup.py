"""Build canonical continuous FORWARD-001 warm-up history; never initialize it."""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path

from alpaca.data.enums import DataFeed

from trading_engine.data.alpaca_client import AlpacaHistoricalDataClient
from trading_engine.forward.data import build_forward_warmup

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--activation", required=True,
                        help="timezone-aware ISO activation timestamp")
    parser.add_argument("--feed", choices=("sip",), default="sip")
    args = parser.parse_args()
    artifacts = build_forward_warmup(
        AlpacaHistoricalDataClient(), root=ROOT,
        activation=datetime.fromisoformat(args.activation),
        development_path=ROOT / "data/processed/phase1_aligned_hourly.csv",
        development_metadata_path=ROOT / "data/processed/phase1_aligned_hourly.metadata.json",
        holdout_path=ROOT / "data/holdout/holdout_signals_hourly.csv",
        holdout_metadata_path=ROOT / "data/holdout/holdout_dataset.metadata.json",
        output_path=ROOT / "data/forward/warmup_forward_001.csv",
        metadata_path=ROOT / "data/forward/warmup_forward_001.metadata.json",
        feed=DataFeed.SIP,
    )
    print(f"Wrote {artifacts.row_count:,} canonical warm-up rows to {artifacts.csv_path}")


if __name__ == "__main__":
    main()
