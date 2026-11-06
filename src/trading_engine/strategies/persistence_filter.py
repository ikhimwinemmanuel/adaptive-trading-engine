"""Fixed six-bar causal confirmation for EMA LONG regimes."""

from __future__ import annotations

from dataclasses import dataclass

from trading_engine.backtest.engine import PreparedBacktest
from trading_engine.data.alignment import HOLDOUT_START, REQUIRED_SYMBOLS
from trading_engine.strategies.ema_baseline import SignalState

CONFIRMATION_BARS = 6


@dataclass(slots=True)
class _State:
    previous_ema: SignalState = SignalState.CASH
    consecutive_long: int = 0
    accepted: bool = False
    entry_due: bool = False
    exit_due: bool = False


def persistence_signal_overrides(
    prepared: PreparedBacktest, *, additional_execution_delay: bool = False,
) -> dict[tuple[str, int], SignalState]:
    """Emit confirmed LONG/CASH targets without inspecting future bars."""

    states = {symbol: _State() for symbol in REQUIRED_SYMBOLS}
    overrides: dict[tuple[str, int], SignalState] = {}
    for index, (timestamp, current) in enumerate(prepared.grouped):
        if timestamp >= HOLDOUT_START:
            raise ValueError("EXP-007 refuses to access observations from 2025 or later")
        for symbol in REQUIRED_SYMBOLS:
            machine = states[symbol]
            ema_state = current[symbol].signal

            if machine.exit_due:
                overrides[(symbol, index)] = SignalState.CASH
                machine.exit_due = False
                machine.accepted = False

            if machine.entry_due:
                machine.entry_due = False
                if ema_state is SignalState.LONG:
                    overrides[(symbol, index)] = SignalState.LONG
                    machine.accepted = True

            if ema_state is None:
                continue
            if ema_state is SignalState.LONG:
                if machine.previous_ema is not SignalState.LONG:
                    machine.consecutive_long = 1
                elif not machine.accepted:
                    machine.consecutive_long += 1
                machine.previous_ema = SignalState.LONG
                if (not machine.accepted and not machine.entry_due
                        and machine.consecutive_long == CONFIRMATION_BARS):
                    if additional_execution_delay:
                        machine.entry_due = True
                    else:
                        overrides[(symbol, index)] = SignalState.LONG
                        machine.accepted = True
            else:
                was_long = machine.previous_ema is SignalState.LONG
                machine.previous_ema = SignalState.CASH
                machine.consecutive_long = 0
                machine.entry_due = False
                if was_long and machine.accepted:
                    if additional_execution_delay:
                        machine.exit_due = True
                    else:
                        overrides[(symbol, index)] = SignalState.CASH
                        machine.accepted = False
    return overrides
