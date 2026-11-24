"""Locked transactional daily runner for FORWARD-002-IEX."""

from __future__ import annotations

import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv

from trading_engine.data.alpaca_client import AlpacaHistoricalDataClient
from trading_engine.forward.daily_automation import DailyPaths, run_daily
from trading_engine.forward.slack_notifier import SlackNotifier, test_message

ROOT = Path(__file__).resolve().parents[1]


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true",
                        help="check state and NYSE eligibility without fetching or mutating state")
    parser.add_argument("--test-slack", action="store_true",
                        help="send one labelled Slack test without reading trading state")
    parser.add_argument("--observed-at", help=argparse.SUPPRESS)
    return parser.parse_args()


def _print_result(result: dict[str, object]) -> None:
    print("FORWARD-002-IEX DAILY RUN")
    print(f"Status: {result['processing_status']}")
    if result["processing_status"] == "NO_DATA":
        print("No new completed bars available.")
    elif result["processing_status"] == "DRY_RUN":
        print(f"Eligible completed bars expected: {result['expected_bar_count']}")
        print("Dry run made no market-data request and did not mutate state.")
    else:
        if result.get("row_count") is not None:
            print(f"Bars: {result['row_count']}")
        if result.get("primary_equity") is not None:
            print(f"Primary equity: ${float(result['primary_equity']):,.2f}")
            print(f"Shadow equity: ${float(result['shadow_equity']):,.2f}")
        print(f"State: {result.get('new_last_processed_timestamp')}")
        if result.get("notification_status") == "FAILED":
            print("Trading processing succeeded, but Slack notification failed; see logs.")
    print("No strategy parameters changed.")


def main() -> int:
    args = _arguments()
    load_dotenv(ROOT / ".env")
    if args.test_slack:
        if args.dry_run:
            raise ValueError("--test-slack and --dry-run are mutually exclusive")
        SlackNotifier().send(test_message())
        print("Slack notification test sent. No trading state or market data was accessed.")
        return 0
    observed = (datetime.now(timezone.utc) if args.observed_at is None else
                datetime.fromisoformat(args.observed_at))
    client = None if args.dry_run else AlpacaHistoricalDataClient()
    result = run_daily(paths=DailyPaths.for_repo(ROOT), client=client,
                       observed_at=observed, dry_run=args.dry_run)
    _print_result(result)
    return 0 if result["processing_status"] in {"SUCCESS", "NO_DATA", "DRY_RUN"} else 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print(f"FORWARD-002-IEX daily run failed: {error}", file=sys.stderr)
        raise SystemExit(1)
