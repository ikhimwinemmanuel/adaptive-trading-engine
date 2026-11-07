"""Fetch a read-only batch of new completed bars; never process or trade it."""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
from pathlib import Path

from alpaca.data.enums import DataFeed

from trading_engine.data.alpaca_client import AlpacaHistoricalDataClient
from trading_engine.forward.data import fetch_completed_forward_bars
from trading_engine.forward.engine import ForwardEngine

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--feed", choices=("sip",), default="sip")
    parser.add_argument("--observed-at", help="timezone-aware ISO timestamp; defaults to now")
    args = parser.parse_args()
    engine = ForwardEngine.restore(ROOT / "data/forward/state/FORWARD-001.json")
    if engine.feed != args.feed:
        raise SystemExit("configured forward feed does not match persisted experiment feed")
    last = (engine.activation - timedelta(hours=1) if engine.last_processed_timestamp is None
            else engine.last_processed_timestamp)
    observed = (datetime.now(timezone.utc) if args.observed_at is None
                else datetime.fromisoformat(args.observed_at))
    rows = fetch_completed_forward_bars(
        AlpacaHistoricalDataClient(), last_processed_timestamp=last,
        observed_at=observed, output_path=args.output, feed=DataFeed.SIP)
    print(f"Wrote {len(rows):,} completed aligned rows to {args.output}")


if __name__ == "__main__":
    main()
