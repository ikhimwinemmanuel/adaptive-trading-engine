"""Transactional daily automation for the running FORWARD-002-IEX experiment."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import tempfile
import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

from alpaca.data.enums import DataFeed

from trading_engine.data.alpaca_client import AlpacaHistoricalDataClient
from trading_engine.forward.engine import ForwardEngine, newer_completed_eligible_bar_starts
from trading_engine.forward.forward_002_iex import (
    COMPARABILITY_WARNING, EXPERIMENT_ID, experiment_root,
    fetch_iex_completed_bars,
)
from trading_engine.forward.io import read_bars_csv, sha256_file
from trading_engine.forward.reporting import current_report
from trading_engine.forward.slack_notifier import (
    SlackNotifier, failure_message, success_message, trade_message,
)

RUNNER_VERSION = "FORWARD-002-IEX-daily-v1"
_NY = ZoneInfo("America/New_York")


class DailyAutomationError(RuntimeError):
    pass


class RunnerLockError(DailyAutomationError):
    pass


@dataclass(frozen=True, slots=True)
class DailyPaths:
    repo_root: Path
    base: Path
    state: Path
    bars: Path
    runs: Path
    logs: Path
    history: Path
    snapshots: Path
    lock: Path

    @classmethod
    def for_repo(cls, root: Path) -> "DailyPaths":
        base = experiment_root(root)
        return cls(root, base, base / "state/FORWARD-002-IEX.json",
                   base / "bars", base / "runs", base / "logs",
                   base / "state/history", root / "results/FORWARD-002-IEX/daily",
                   base / "FORWARD-002-IEX.daily.lock")


class RunnerLock:
    def __init__(self, path: Path, *, now: datetime, stale_after: timedelta = timedelta(hours=6)):
        self.path, self.now, self.stale_after = path, now.astimezone(timezone.utc), stale_after
        self.token = uuid.uuid4().hex

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"pid": os.getpid(), "created_at": self.now.isoformat(), "token": self.token}
        for attempt in range(2):
            try:
                descriptor = os.open(self.path, os.O_WRONLY | os.O_CREAT | os.O_EXCL)
                with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
                    json.dump(payload, handle, sort_keys=True); handle.flush(); os.fsync(handle.fileno())
                return self
            except FileExistsError:
                if attempt or not self._stale_abandoned():
                    raise RunnerLockError("another FORWARD-002-IEX daily runner owns the lock")
                self.path.unlink()
        raise RunnerLockError("could not acquire FORWARD-002-IEX daily lock")

    def _stale_abandoned(self) -> bool:
        try:
            existing = json.loads(self.path.read_text(encoding="utf-8"))
            created = datetime.fromisoformat(existing["created_at"]).astimezone(timezone.utc)
            pid = int(existing["pid"])
        except Exception:
            return False
        return self.now - created > self.stale_after and not _pid_alive(pid)

    def __exit__(self, *_):
        try:
            existing = json.loads(self.path.read_text(encoding="utf-8"))
            if existing.get("token") == self.token:
                self.path.unlink()
        except FileNotFoundError:
            pass


def run_daily(
    *, paths: DailyPaths, client: AlpacaHistoricalDataClient,
    observed_at: datetime, dry_run: bool = False, git_commit: str | None = None,
    report_fn=current_report, save_fn=None, notifier: SlackNotifier | None = None,
) -> dict[str, object]:
    """Run one locked fetch/validate/process/report transaction."""

    if observed_at.tzinfo is None or observed_at.utcoffset() is None:
        raise ValueError("observed_at must be timezone-aware")
    observed = observed_at.astimezone(timezone.utc)
    notifier = SlackNotifier() if notifier is None else notifier
    commit = git_commit or _git_commit(paths.repo_root)
    run_stamp = observed.strftime("%Y-%m-%dT%H%M%SZ")
    log_path = _unique_path(paths.logs, f"run_{run_stamp}", ".jsonl")
    record: dict[str, object] = {
        "experiment_id": EXPERIMENT_ID, "runner_version": RUNNER_VERSION,
        "git_commit": commit, "observed_at": observed.isoformat(), "feed": "iex",
        "processing_status": "STARTED", "errors": [],
    }
    with RunnerLock(paths.lock, now=observed):
        _log(log_path, "startup", git_commit=commit, feed="iex")
        old_bytes = paths.state.read_bytes()
        before_checksum = hashlib.sha256(old_bytes).hexdigest()
        engine = ForwardEngine.restore(paths.state)
        if engine.feed != "iex":
            raise DailyAutomationError("FORWARD-002-IEX state feed is not IEX")
        previous = engine.last_processed_timestamp
        last = engine.activation - timedelta(hours=1) if previous is None else previous
        record.update({"previous_last_processed_timestamp": _iso(previous),
                       "state_checksum_before": before_checksum})
        _log(log_path, "state_loaded", last_processed_timestamp=_iso(previous),
             state_checksum=before_checksum)
        expected = newer_completed_eligible_bar_starts(last, observed)
        _log(log_path, "calendar_checked", last_processed_timestamp=_iso(previous),
             expected_bar_count=len(expected), expected_first=_iso(expected[0] if expected else None),
             expected_last=_iso(expected[-1] if expected else None))
        if dry_run:
            record.update({"processing_status": "DRY_RUN", "expected_bar_count": len(expected),
                           "new_last_processed_timestamp": _iso(previous),
                           "state_checksum_after": before_checksum,
                           "notification_status": "NOT_SENT"})
            _finish_record(paths, run_stamp, record); return record
        if not expected:
            record.update({"processing_status": "NO_DATA",
                           "message": "no new completed session data",
                           "new_last_processed_timestamp": _iso(previous),
                           "state_checksum_after": before_checksum,
                           "notification_status": "NOT_SENT"})
            _log(log_path, "complete", status="NO_DATA")
            _finish_record(paths, run_stamp, record); return record
        try:
            result = _process_transaction(paths, client, engine, old_bytes, observed,
                                          before_checksum, record, log_path,
                                          report_fn, save_fn)
            _notify_result(notifier, result, log_path)
            _finish_record(paths, run_stamp, result)
            return result
        except Exception as error:
            record["processing_status"] = "FAILED"
            record["errors"] = [_safe_error(error)]
            record["state_checksum_after"] = hashlib.sha256(paths.state.read_bytes()).hexdigest()
            _log(log_path, "failure", error=_safe_error(error))
            _notify_failure(notifier, record, observed, error, log_path,
                            state_advanced=False)
            _finish_record(paths, run_stamp, record)
            raise


def _process_transaction(paths, client, engine, old_bytes, observed, before_checksum,
                         record, log_path, report_fn, save_fn):
    fill_offsets = {name: len(broker.fills) for name, broker in engine.brokers.items()}
    paths.bars.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=paths.base) as directory:
        temporary_batch = Path(directory) / "fetched.csv"
        rows = fetch_iex_completed_bars(client, last_processed_timestamp=(
            engine.activation - timedelta(hours=1) if engine.last_processed_timestamp is None
            else engine.last_processed_timestamp), observed_at=observed,
            output_path=temporary_batch, feed=DataFeed.IEX)
        _log(log_path, "fetch_complete", fetched_row_count=len(rows), feed="iex")
        if not rows:
            raise DailyAutomationError("calendar expected data but fetch returned no rows")
        checksum = sha256_file(temporary_batch)
        first, last = rows[0].timestamp.astimezone(timezone.utc), rows[-1].timestamp.astimezone(timezone.utc)
        start_day, end_day = first.astimezone(_NY).date(), last.astimezone(_NY).date()
        batch_name = f"batch_{start_day}_to_{end_day}_{checksum[:12]}.csv"
        batch_path = paths.bars / batch_name
        _publish_immutable(temporary_batch.read_bytes(), batch_path,
                           allow_identical=True)
    record.update({"batch_path": str(batch_path.relative_to(paths.repo_root)),
                   "batch_sha256": checksum, "row_count": len(rows),
                   "first_bar_timestamp": first.isoformat(), "last_bar_timestamp": last.isoformat()})
    _log(log_path, "batch_validated", batch_sha256=checksum, row_count=len(rows),
         first_timestamp=first.isoformat(), last_timestamp=last.isoformat())
    engine.process(read_bars_csv(batch_path), observed_at=observed,
                   max_staleness=timedelta(0))
    new_fills = []
    for strategy, broker in engine.brokers.items():
        for fill in broker.fills[fill_offsets[strategy]:]:
            new_fills.append({
                "strategy": strategy, "side": fill.side, "symbol": fill.symbol,
                "execution_timestamp": _iso(fill.execution_timestamp),
                "quantity": fill.shares, "execution_price": fill.execution_price,
                "transaction_cost": fill.transaction_cost,
                "realized_pnl": fill.realized_pnl,
            })
    backup = paths.history / f"state_{observed.strftime('%Y-%m-%dT%H%M%SZ')}_{before_checksum[:12]}.json"
    _publish_immutable(old_bytes, backup)
    try:
        (save_fn or (lambda item, path: item.save(path)))(engine, paths.state)
    except Exception:
        _replace_atomic(old_bytes, paths.state)
        raise
    after_checksum = sha256_file(paths.state)
    record.update({"processing_status": "SUCCESS",
                   "new_last_processed_timestamp": _iso(engine.last_processed_timestamp),
                   "state_checksum_after": after_checksum,
                   "state_backup_path": str(backup.relative_to(paths.repo_root)),
                   "processed_session": last.astimezone(_NY).date().isoformat(),
                   "new_fills": new_fills, "new_fill_count": len(new_fills),
                   "new_completed_trade_count": sum(
                       fill["side"] == "SELL" for fill in new_fills)})
    _log(log_path, "state_committed", state_checksum_before=before_checksum,
         state_checksum_after=after_checksum)
    try:
        report = report_fn(engine)
        report["experiment_id"] = EXPERIMENT_ID
        report["last_processed_timestamp"] = _iso(engine.last_processed_timestamp)
        report["batch_sha256"] = checksum
        report["comparability_warning"] = COMPARABILITY_WARNING
        snapshot = paths.snapshots / f"{last.astimezone(_NY).date()}.json"
        _publish_immutable((json.dumps(report, sort_keys=True, indent=2) + "\n").encode(), snapshot)
        primary, shadow = report["strategies"]["EXP-001-primary"], report["strategies"]["EXP-008-shadow"]
        record.update({"primary_equity": primary["current_equity"],
                       "shadow_equity": shadow["current_equity"],
                       "primary_cumulative_return": primary["cumulative_return"],
                       "shadow_cumulative_return": shadow["cumulative_return"],
                       "primary_completed_trades": primary["completed_trades"],
                       "shadow_completed_trades": shadow["completed_trades"],
                       "transaction_costs": {"primary": primary["transaction_costs"],
                                             "shadow": shadow["transaction_costs"]},
                       "report_snapshot": str(snapshot.relative_to(paths.repo_root))})
        _log(log_path, "complete", status="SUCCESS", primary_equity=primary["current_equity"],
             shadow_equity=shadow["current_equity"],
             primary_completed_trades=primary["completed_trades"],
             shadow_completed_trades=shadow["completed_trades"],
             primary_fill_count=len(engine.brokers["EXP-001-primary"].fills),
             shadow_fill_count=len(engine.brokers["EXP-008-shadow"].fills))
    except Exception as error:
        record["processing_status"] = "REPORTING_FAILED"
        record["errors"] = [_safe_error(error)]
        _log(log_path, "reporting_failure", error=_safe_error(error))
    return record


def _notify_result(notifier, record, log_path):
    if record["processing_status"] != "SUCCESS":
        _notify_failure(notifier, record,
                        datetime.fromisoformat(record["observed_at"]),
                        RuntimeError("; ".join(record.get("errors", [])) or
                                     str(record["processing_status"])),
                        log_path, state_advanced=True)
        return
    failures = []
    messages = [success_message(record)]
    messages.extend(trade_message(EXPERIMENT_ID, fill["strategy"], fill)
                    for fill in record["new_fills"])
    for message in messages:
        try:
            notifier.send(message)
        except Exception as error:
            failures.append(_safe_error(error))
    if failures:
        record["notification_status"] = "FAILED"
        record["notification_errors"] = failures
        _log(log_path, "slack_notification_failure", errors=failures,
             trading_status="SUCCESS")
    else:
        record["notification_status"] = "SENT"
        record["notification_count"] = len(messages)
        _log(log_path, "slack_notifications_sent", count=len(messages))


def _notify_failure(notifier, record, observed, error, log_path, *, state_advanced):
    safe = _safe_error(error)
    try:
        notifier.send(failure_message(EXPERIMENT_ID, safe, _iso(observed),
                                      state_advanced=state_advanced))
        record["notification_status"] = "SENT"
        _log(log_path, "slack_failure_notification_sent")
    except Exception as notification_error:
        notification_safe = _safe_error(notification_error)
        record["notification_status"] = "FAILED"
        record["notification_errors"] = [notification_safe]
        _log(log_path, "slack_notification_failure", error=notification_safe,
             trading_status=record.get("processing_status"))


def _publish_immutable(content: bytes, path: Path, *, allow_identical: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if allow_identical and path.read_bytes() == content:
            return
        raise FileExistsError(f"immutable artifact already exists: {path}")
    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(content); handle.flush(); os.fsync(handle.fileno())
        try:
            os.link(temporary, path)
        except FileExistsError:
            if path.read_bytes() != content:
                raise
    finally:
        temporary.unlink(missing_ok=True)


def _replace_atomic(content: bytes, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(content); handle.flush(); os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _finish_record(paths, stamp, record):
    path = _unique_path(paths.runs, f"run_{stamp}", ".json")
    _publish_immutable((json.dumps(record, sort_keys=True, indent=2) + "\n").encode(), path)


def _log(path, event, **fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as output:
        output.write(json.dumps({"event": event, **fields}, sort_keys=True) + "\n")


def _unique_path(directory, stem, suffix):
    directory.mkdir(parents=True, exist_ok=True)
    candidate = directory / f"{stem}{suffix}"
    number = 1
    while candidate.exists():
        candidate = directory / f"{stem}_{number:03d}{suffix}"; number += 1
    return candidate


def _safe_error(error):
    message = f"{type(error).__name__}: {error}"
    for name in ("ALPACA_API_KEY", "ALPACA_SECRET_KEY", "SLACK_WEBHOOK_URL"):
        secret = os.getenv(name)
        if secret: message = message.replace(secret, "[REDACTED]")
    return message


def _iso(value):
    return None if value is None else value.astimezone(timezone.utc).isoformat()


def _pid_alive(pid):
    if pid <= 0: return False
    try: os.kill(pid, 0); return True
    except (OSError, ProcessLookupError): return False


def _git_commit(root):
    return subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, check=True,
                          capture_output=True, text=True).stdout.strip()
