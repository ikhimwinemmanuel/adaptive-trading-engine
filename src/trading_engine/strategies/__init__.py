"""Deterministic strategy target-state generation."""

from trading_engine.strategies.ema_baseline import (
    EMABaselineSignalRow,
    SignalState,
    generate_ema_baseline_signals,
)

__all__ = [
    "EMABaselineSignalRow",
    "SignalState",
    "generate_ema_baseline_signals",
]
