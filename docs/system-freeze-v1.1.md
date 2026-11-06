# System freeze v1.1

System freeze v1.1 corrects only the historical-context plumbing used to
initialize HOLDOUT-001. The frozen trading strategy, universe, EMA periods,
execution timing, costs, portfolio constraints, 20-session volatility
lookback, 15% volatility target, and all five holdout success criteria are
unchanged from system-freeze-v1.

The correction was made before any real 2025+ market data was downloaded or
observed and before HOLDOUT-001 was run. It does not respond to holdout
performance.

The immutable configuration identities are:

- original `config/frozen_system_v1.json` SHA256:
  `3b7fad5f23fbf2cfb6871e00899f276684964cf13c7590c6d40cb2e0953d9b6c`
- corrected `config/frozen_system_v1_1.json` SHA256:
  `cc76796eff5f31d2d934e30becf7395dc24fd9383dad6f0669272f3422944cd7`

HOLDOUT-001 uses only the v1.1 configuration. The original v1 artifact and
tag remain unchanged historical records.

The holdout data contract now includes a separate
`holdout_warmup_hourly.csv`. It contains the final 21 completed, aligned NYSE
sessions before 2025. These rows initialize the 20 close-to-close returns that
were already knowable at the holdout boundary. They cannot create positions,
trades, equity observations, P&L, or performance metrics. Evaluation still
begins from fresh USD 10,000 using only
`holdout_signals_hourly.csv`, whose timestamps are restricted to 2025-01-01
through 2026-09-30.

This change ensures faithful reproduction of EXP-008 rather than changing or
improving it. The original `system-freeze-v1` tag remains immutable; v1.1 must
receive its own commit and tag before the real dataset is built.
