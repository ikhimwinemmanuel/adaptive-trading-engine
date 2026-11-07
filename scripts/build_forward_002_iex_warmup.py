"""Build the canonical IEX-only FORWARD-002 warm-up without initializing it."""
import argparse
from datetime import datetime
from pathlib import Path
from alpaca.data.enums import DataFeed
from trading_engine.data.alpaca_client import AlpacaHistoricalDataClient
from trading_engine.forward.forward_002_iex import build_iex_warmup, experiment_root

ROOT = Path(__file__).resolve().parents[1]

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--activation", required=True)
    parser.add_argument("--feed", choices=("iex",), default="iex")
    args = parser.parse_args()
    base = experiment_root(ROOT) / "warmup"
    result = build_iex_warmup(
        AlpacaHistoricalDataClient(), root=ROOT,
        activation=datetime.fromisoformat(args.activation),
        output_path=base / "warmup_forward_002_iex.csv",
        metadata_path=base / "warmup_forward_002_iex.metadata.json",
        feed=DataFeed.IEX)
    print(f"Wrote {result.row_count:,} canonical IEX warm-up rows to {result.csv_path}")

if __name__ == "__main__": main()
