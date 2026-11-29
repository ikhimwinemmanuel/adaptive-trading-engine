# FORWARD-003 controlled paper smoke test

Phase 3 is a manually sequenced broker plumbing test. It is not connected to
strategy signals, historical replay, FORWARD-002, or any scheduler. Its state,
audit, lock, kill switch, and reconciliation output live under dedicated
`FORWARD-003-PAPER-SMOKE` directories.

The only supported sequence is:

1. `preflight` verifies the paper environment and requires zero positions,
   zero open orders, and empty local smoke state.
2. `buy --authorize-paper-order` submits one USD 25 notional SPY DAY market
   order during regular market hours.
3. `reconcile` reads the broker order and position state. Repeat this read-only
   step until the BUY is fully filled or terminally rejected/cancelled.
4. `sell --authorize-paper-order` is permitted only after the BUY is confirmed
   fully filled and sells exactly the broker-confirmed available SPY quantity.
5. `reconcile` verifies final positions, open orders, and realized PnL.

Execution remains disabled unless both the command-line authorization flag and
the per-call service authorization are present. Alpaca's paper market clock is
checked immediately before either submission. Existing Phase 2 limits, cash
checks, duplicate IDs, durable intent-before-submit behavior, reconciliation,
locking, timeout handling, and kill switch remain in force. An uncertain order
is never retried automatically.

Run these commands manually, one step at a time:

```powershell
.\.venv\Scripts\python.exe scripts\test_alpaca_paper_execution.py preflight
.\.venv\Scripts\python.exe scripts\test_alpaca_paper_execution.py buy --authorize-paper-order
.\.venv\Scripts\python.exe scripts\test_alpaca_paper_execution.py reconcile
.\.venv\Scripts\python.exe scripts\test_alpaca_paper_execution.py sell --authorize-paper-order
.\.venv\Scripts\python.exe scripts\test_alpaca_paper_execution.py reconcile
```

The harness does not cancel orders. Partial fills and unknown submissions must
be resolved through read-only reconciliation; manual broker intervention may be
required before a terminal state can be reached.
For safety, any persisted SELL intent—including a rejected, cancelled, or
expired one—prevents this smoke harness from submitting another SELL.
