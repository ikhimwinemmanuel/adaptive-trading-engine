"""Fetch new completed IEX bars without processing them."""
import argparse
from datetime import datetime, timedelta, timezone
from pathlib import Path
from alpaca.data.enums import DataFeed
from trading_engine.data.alpaca_client import AlpacaHistoricalDataClient
from trading_engine.forward.engine import ForwardEngine
from trading_engine.forward.forward_002_iex import experiment_root, fetch_iex_completed_bars

ROOT = Path(__file__).resolve().parents[1]

def main():
    parser = argparse.ArgumentParser(); parser.add_argument("batch_name")
    parser.add_argument("--feed", choices=("iex",), default="iex")
    parser.add_argument("--observed-at")
    args = parser.parse_args(); base = experiment_root(ROOT)
    if Path(args.batch_name).name != args.batch_name or not args.batch_name.endswith(".csv"):
        raise SystemExit("batch_name must be a plain CSV filename")
    output = base / "bars" / args.batch_name
    engine = ForwardEngine.restore(base / "state" / "FORWARD-002-IEX.json")
    if engine.feed != "iex": raise SystemExit("FORWARD-002-IEX state feed is not IEX")
    last = engine.activation - timedelta(hours=1) if engine.last_processed_timestamp is None else engine.last_processed_timestamp
    now = datetime.now(timezone.utc) if args.observed_at is None else datetime.fromisoformat(args.observed_at)
    rows = fetch_iex_completed_bars(AlpacaHistoricalDataClient(),
        last_processed_timestamp=last, observed_at=now, output_path=output, feed=DataFeed.IEX)
    if not rows:
        print("No new completed bars available.")
        return
    print(f"Wrote {len(rows):,} completed IEX rows to {output}")

if __name__ == "__main__": main()
