# Frozen development system v1

The primary frozen candidate is the unchanged EMA20/EMA100 long-or-cash
strategy with EXP-008 causal volatility sizing. Every EMA trade remains
eligible. At each fresh entry, the system uses 20 completed-session daily
returns to estimate annualized volatility and invests at most the symbol's
original 25% sleeve. The size is fixed until exit.

EXP-008 was selected because it had the strongest development-period
risk-adjusted profile among the tested candidates, particularly Sharpe ratio
and maximum drawdown, while preserving every EMA regime. The original EXP-001
equal-sleeve EMA strategy remains the mandatory same-period benchmark. Raw
return superiority over EXP-001 is deliberately not a holdout requirement.

EXP-005, EXP-006, EXP-007, and EXP-009 did not pass their preregistered success
criteria. EXP-009 is not part of the frozen system. No further feature,
parameter, threshold, universe, execution, or risk-sizing development is
permitted before observing the locked holdout.

The holdout is 2025-01-01 through 2026-09-30. It must begin with fresh USD
10,000 cash and no inherited position or P&L. A regime already LONG at the
boundary is ignored until it first returns to CASH; only a later fresh
CASH-to-LONG transition can be traded. This applies identically to the primary
system and EXP-001 benchmark.

AI, LLM, Jev, and agent layers are deferred to forward or paper evaluation.
They will not be retrofitted to the historical development period.
