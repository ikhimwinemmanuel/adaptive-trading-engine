"""Minimal secret-safe Slack webhook notifications for forward operations."""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Callable


class SlackNotificationError(RuntimeError):
    """A Slack notification could not be delivered."""


@dataclass(frozen=True, slots=True)
class SlackNotifier:
    """Send plain-text messages without retaining or exposing the webhook."""

    timeout_seconds: float = 5.0
    opener: Callable[..., object] = urllib.request.urlopen

    def send(self, text: str) -> None:
        webhook = os.getenv("SLACK_WEBHOOK_URL")
        if not webhook or not webhook.strip():
            raise SlackNotificationError("SLACK_WEBHOOK_URL is not configured")
        request = urllib.request.Request(
            webhook.strip(),
            data=json.dumps({"text": text}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            response = self.opener(request, timeout=self.timeout_seconds)
            status = getattr(response, "status", None)
            if status is None and hasattr(response, "getcode"):
                status = response.getcode()
            if status is None or not 200 <= int(status) < 300:
                raise SlackNotificationError(f"Slack returned HTTP status {status}")
            close = getattr(response, "close", None)
            if close is not None:
                close()
        except SlackNotificationError:
            raise
        except (TimeoutError, urllib.error.URLError, OSError) as error:
            raise SlackNotificationError(
                f"Slack delivery failed: {type(error).__name__}"
            ) from error


def success_message(record: dict[str, object]) -> str:
    return "\n".join((
        "Adaptive Trading Engine",
        f"Experiment: {record['experiment_id']}",
        "Status: SUCCESS",
        f"Processed session: {record['processed_session']}",
        f"Primary equity: {float(record['primary_equity']):.2f}",
        f"Shadow equity: {float(record['shadow_equity']):.2f}",
        f"Primary cumulative return: {float(record['primary_cumulative_return']):.6%}",
        f"Shadow cumulative return: {float(record['shadow_cumulative_return']):.6%}",
        f"Primary completed trades: {record['primary_completed_trades']}",
        f"Shadow completed trades: {record['shadow_completed_trades']}",
        f"New fills this run: {record['new_fill_count']}",
        f"New completed trades this run: {record['new_completed_trade_count']}",
        f"Last processed: {record['new_last_processed_timestamp']}",
    ))


def trade_message(experiment_id: str, strategy: str, fill: dict[str, object]) -> str:
    lines = [
        "Adaptive Trading Engine",
        f"Experiment: {experiment_id}",
        "Notification: TRADE",
        f"Side: {fill['side']}",
        f"Symbol: {fill['symbol']}",
        f"Strategy: {strategy}",
        f"Execution timestamp: {fill['execution_timestamp']}",
        f"Quantity: {fill['quantity']}",
    ]
    if fill.get("execution_price") is not None:
        lines.append(f"Execution price: {fill['execution_price']}")
    lines.append(f"Transaction cost: {fill['transaction_cost']}")
    if fill.get("realized_pnl") is not None:
        lines.append(f"Realized PnL: {fill['realized_pnl']}")
    return "\n".join(lines)


def failure_message(experiment_id: str, error: str, timestamp: str,
                    *, state_advanced: bool) -> str:
    lines = [
        "Adaptive Trading Engine",
        f"Experiment: {experiment_id}",
        "Status: FAILURE",
        f"Timestamp: {timestamp}",
        f"Error: {error}",
    ]
    if not state_advanced:
        lines.append("Trading state was not intentionally advanced before this failure.")
    else:
        lines.append("Trading state was committed before the subsequent failure.")
    return "\n".join(lines)


def test_message() -> str:
    return "Adaptive Trading Engine\nSlack notification test\nStatus: OK"
