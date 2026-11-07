"""Process one completed aligned bar batch into FORWARD-001 paper state."""

from __future__ import annotations

import argparse
import shutil
from datetime import datetime, timedelta, timezone
from pathlib import Path

from trading_engine.forward.engine import ForwardEngine
from trading_engine.forward.io import atomic_json, read_bars_csv, sha256_file

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("bars", type=Path)
    parser.add_argument("--observed-at", help="timezone-aware ISO timestamp; defaults to now")
    parser.add_argument("--max-staleness-hours", type=float, default=2.0)
    args = parser.parse_args()
    state_path = ROOT / "data/forward/state/FORWARD-001.json"
    engine = ForwardEngine.restore(state_path)
    observed = (datetime.now(timezone.utc) if args.observed_at is None
                else datetime.fromisoformat(args.observed_at))
    engine.process(read_bars_csv(args.bars), observed_at=observed,
                   max_staleness=timedelta(hours=args.max_staleness_hours))
    digest = sha256_file(args.bars)
    archive = ROOT / "data/forward/bars" / f"{digest}.csv"
    if not archive.exists():
        archive.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(args.bars, archive)
    engine.save(state_path)
    atomic_json(ROOT / "data/forward/trades/trades.json",
                {name: engine._broker_dict(broker)["fills"] for name, broker in engine.brokers.items()})
    atomic_json(ROOT / "data/forward/equity/equity.json", engine.equity)


if __name__ == "__main__":
    main()
