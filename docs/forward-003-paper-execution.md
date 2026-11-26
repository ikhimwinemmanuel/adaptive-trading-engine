# FORWARD-003 paper execution foundation

FORWARD-003-PAPER is isolated from every FORWARD-002 artifact. Phase 2 is an execution and reconciliation layer only: it is not connected to a strategy, historical replay, or the daily scheduler.

## Safety and authorization

The Alpaca SDK client is constructed with `paper=True` and no URL override. Execution is disabled by default. A caller must both construct `PaperExecutionService` with execution authorization and explicitly authorize each submission call. Only SPY, QQQ, IWM, and DIA DAY market orders are supported; extended hours are disabled.

BUY orders use dollar notional rounded down to cents. SELL orders use fractional quantity rounded down to nine decimal places and cannot exceed broker-confirmed available long holdings. A filesystem `KILL_SWITCH` under `data/forward/FORWARD-003-PAPER/` blocks submission.

## Risk controls

Every submission performs fresh account, position, and open-order reads. Entry cost basis plus outstanding BUY reservations cannot exceed USD 10,000, and entry allocation per symbol cannot exceed USD 2,500. Current market value is deliberately not used for those entry limits, so subsequent appreciation does not masquerade as additional deployed capital.

Cash, not leveraged buying power, must cover new notional, reservations, and a conservative two-basis-point transaction-cost allowance. Allowances round upward to cents; order amounts round downward. Outstanding SELL quantities reserve confirmed available holdings, preventing duplicate SELLs from creating shorts. Unknown external positions or orders fail closed, as do unavailable risk inputs.

## Lifecycle and durability

The local lifecycle is `PENDING_SUBMISSION`, `ACCEPTED`, `PARTIALLY_FILLED`, `FILLED`, `REJECTED`, `CANCELLED`, `EXPIRED`, or `UNKNOWN`. The deterministic client order ID and intent are checksummed and atomically persisted before the SDK submission call. Local duplicates return the persisted record only when all intent details agree. Before a new submission, Alpaca is queried by client order ID so an existing open or closed broker order fails closed instead of being retried. A process lock prevents concurrent submissions; only a lock older than six hours whose owning process is confirmed dead can be recovered. A timeout triggers lookup by client order ID and never a blind retry. An unresolved result or unknown broker lifecycle becomes `UNKNOWN` and blocks execution.

State is stored at `data/forward/FORWARD-003-PAPER/state/orders.json`; append-only audit events are stored separately under `audit/`. A credential-free atomic reconciliation summary is written under `results/FORWARD-003-PAPER/reconciliation/`. None contains credentials.

## Reconciliation and recovery

Reconciliation refreshes broker-confirmed status, cumulative filled quantity, and average fill price. Filled quantities may only advance, preventing partial-fill double counting. Local net fills must equal broker positions. Entry cost basis is reconstructed from actual cumulative fills; SELL fills reduce that basis proportionally.

If fills breach the USD 2,500 symbol entry limit or USD 10,000 total capital limit, execution is blocked and a dedicated `capital_limit_breach_after_fill` audit event is persisted. Market-value appreciation alone does not cause that breach. Any discrepancy blocks further execution until a later explicit reconciliation succeeds. Restart recovery loads the checksummed state and runs the same broker reconciliation.

Current limitation: Phase 2 does not generate intents, schedule execution, cancel orders, or connect to any strategy. A later phase must define the reviewed strategy-to-intent boundary before any paper-order verification is authorized.
