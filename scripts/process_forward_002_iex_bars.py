"""Process a completed batch into isolated FORWARD-002-IEX paper state."""
import argparse
from datetime import datetime, timedelta, timezone
from pathlib import Path
from trading_engine.forward.engine import ForwardEngine
from trading_engine.forward.forward_002_iex import experiment_root
from trading_engine.forward.io import atomic_json, read_bars_csv

ROOT = Path(__file__).resolve().parents[1]

def main():
    parser = argparse.ArgumentParser(); parser.add_argument("bars", type=Path)
    parser.add_argument("--observed-at"); parser.add_argument("--max-staleness-hours", type=float, default=2)
    args = parser.parse_args(); base = experiment_root(ROOT); state = base / "state" / "FORWARD-002-IEX.json"
    bars_root = (base / "bars").resolve()
    if not args.bars.resolve().is_relative_to(bars_root):
        raise SystemExit("FORWARD-002-IEX processes only batches from its isolated bars directory")
    engine = ForwardEngine.restore(state)
    if engine.feed != "iex": raise SystemExit("FORWARD-002-IEX state feed is not IEX")
    now = datetime.now(timezone.utc) if args.observed_at is None else datetime.fromisoformat(args.observed_at)
    engine.process(read_bars_csv(args.bars), observed_at=now,
                   max_staleness=timedelta(hours=args.max_staleness_hours)); engine.save(state)
    atomic_json(base / "trades" / "trades.json",
                {n: engine._broker_dict(b)["fills"] for n, b in engine.brokers.items()})
    atomic_json(base / "equity" / "equity.json", engine.equity)

if __name__ == "__main__": main()
