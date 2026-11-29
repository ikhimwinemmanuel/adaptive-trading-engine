"""Manually sequenced FORWARD-003 paper execution smoke test."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path

from trading_engine.broker.alpaca_paper import AlpacaPaperBroker
from trading_engine.broker.paper_execution import ExecutionPaths
from trading_engine.broker.paper_smoke import PaperSmokeController

ROOT = Path(__file__).resolve().parents[1]


def _arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("preflight", help="read-only paper-account cleanliness check")
    commands.add_parser("reconcile", help="read-only broker reconciliation")
    for name in ("buy", "sell"):
        command = commands.add_parser(name, help=f"explicitly authorized smoke {name.upper()}")
        command.add_argument("--authorize-paper-order", action="store_true", required=True)
    return parser.parse_args(argv)


def main():
    args = _arguments()
    authorized = bool(getattr(args, "authorize_paper_order", False))
    broker = AlpacaPaperBroker()
    controller = PaperSmokeController(
        broker, ExecutionPaths.for_smoke_test(ROOT), execution_authorized=authorized)
    now = datetime.now(timezone.utc)
    if args.command == "preflight":
        result = controller.preflight()
    elif args.command == "buy":
        result = controller.buy(now=now, authorize_execution=authorized)
    elif args.command == "sell":
        result = controller.sell(now=now, authorize_execution=authorized)
    else:
        result = controller.reconcile(now=now)
    print("FORWARD-003 PAPER SMOKE TEST")
    print(f"Command: {args.command.upper()}")
    if isinstance(result, dict) and "state" in result:
        print(f"Positions: {len(result['positions'])}")
        print(f"Open orders: {len(result['open_orders'])}")
        print(f"Realized PnL: {result['realized_pnl']}")
    else:
        print(f"Result: {result}")


if __name__ == "__main__":
    main()
