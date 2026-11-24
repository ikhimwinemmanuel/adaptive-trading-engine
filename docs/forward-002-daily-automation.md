# FORWARD-002-IEX daily automation

The daily runner is operational infrastructure around the frozen paper engine. It does not alter either strategy, submit orders, or reset/replay state. It acquires an experiment-specific lock, checks the official NYSE calendar, fetches IEX only when completed eligible bars should exist, publishes an immutable checksummed batch, processes it once, atomically saves state, and publishes an immutable report snapshot and run record.

## Manual use

From the repository root, inspect what the calendar expects without credentials, a fetch, or state mutation:

```powershell
.\.venv\Scripts\python.exe scripts\run_forward_002_daily.py --dry-run
```

Run the normal daily transaction:

```powershell
.\.venv\Scripts\python.exe scripts\run_forward_002_daily.py
```

## Slack notifications

Set `SLACK_WEBHOOK_URL` in the local `.env` file or process environment. The URL is read only from the environment and is never included in logs, run records, test fixtures, or terminal output.

After a state-changing success, the runner sends one summary followed by one message for every new BUY or SELL fill. Normal `NO_DATA` and dry runs send nothing. A runner failure sends a safe failure summary. Slack timeout, configuration, or HTTP failures never roll back or otherwise control trading state; they are recorded as notification failures while a successfully committed trading run remains successful.

Test delivery without loading state, fetching market data, processing bars, or creating trades:

```powershell
.\.venv\Scripts\python.exe scripts\run_forward_002_daily.py --test-slack
```

## Windows Task Scheduler

Create the task manually; this project deliberately does not install one. Use this action:

```text
Program: powershell.exe
Arguments: -NoProfile -ExecutionPolicy Bypass -File "C:\path\to\adaptive-trading-engine\scripts\run_forward_002_daily.ps1"
Start in: C:\path\to\adaptive-trading-engine
```

Schedule it on US trading days after 16:15 America/New_York, allowing a buffer after the regular close. A local Windows trigger cannot encode all NYSE holidays or timezone transitions reliably, so Python always applies the official NYSE calendar and timezone-aware full-hour eligibility rules. Weekend, holiday, early-close, and not-yet-complete runs safely become no-ops.

Use a service account whose environment provides `ALPACA_API_KEY` and `ALPACA_SECRET_KEY`; never place credentials in the task arguments or wrapper. Configure Task Scheduler not to start a second instance. The runner's own lock is the authoritative second line of defense.

Every state-changing run retains the prior checksummed state in `data/forward/FORWARD-002-IEX/state/history/`. Batches, backups, run records, and daily snapshots are immutable. Reporting failure after a valid state commit is recorded without rolling back processed state.
