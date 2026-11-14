"""Restart-safe FORWARD-001 dual-strategy paper engine."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Iterable
from zoneinfo import ZoneInfo

from trading_engine.data.alignment import REQUIRED_SYMBOLS
from trading_engine.data.models import OHLCVBar
from trading_engine.data.session_filter import (
    BAR_DURATION, get_nyse_regular_sessions, is_phase_one_session_start,
    phase_one_bar_starts,
)
from trading_engine.data.validation import validate_bars
from trading_engine.execution.paper_broker import PaperBroker, PaperFill, Sleeve
from trading_engine.features.ema import EMA_20_PERIOD, EMA_100_PERIOD
from trading_engine.risk.volatility_sizing import position_fraction
from trading_engine.forward.state import load_state, save_state_atomic

_NY = ZoneInfo("America/New_York")
STRATEGIES = ("EXP-001-primary", "EXP-008-shadow")


class ForwardError(ValueError):
    pass


@dataclass(slots=True)
class EMAState:
    period: int
    seed: list[float]
    value: float | None = None

    def update(self, close: float) -> float | None:
        if self.value is None:
            self.seed.append(close)
            if len(self.seed) < self.period:
                return None
            self.value = sum(self.seed) / self.period
            self.seed.clear()
        else:
            alpha = 2.0 / (self.period + 1.0)
            self.value = alpha * close + (1.0 - alpha) * self.value
        return self.value


@dataclass(frozen=True, slots=True)
class QueuedExecution:
    target: str
    signal_timestamp: datetime
    fraction: float


class ForwardEngine:
    """Internal paper ledgers only; deliberately has no broker order API."""

    def __init__(self, activation: datetime, *, feed: str = "sip",
                 initial_capital: float = 10_000.0,
                 friction_bps_per_side: float = 2.0) -> None:
        if activation.tzinfo is None or activation.utcoffset() is None:
            raise ForwardError("activation timestamp must be timezone-aware")
        if feed.lower() not in {"sip", "iex"}:
            raise ForwardError("forward feed must be explicitly SIP or IEX")
        self.activation = activation.astimezone(timezone.utc)
        self.feed = feed.lower()
        self.brokers = {
            name: PaperBroker(REQUIRED_SYMBOLS, initial_capital, friction_bps_per_side)
            for name in STRATEGIES
        }
        self.ema = {
            symbol: {"fast": EMAState(EMA_20_PERIOD, []),
                     "slow": EMAState(EMA_100_PERIOD, [])}
            for symbol in REQUIRED_SYMBOLS
        }
        self.regime: dict[str, str | None] = {symbol: None for symbol in REQUIRED_SYMBOLS}
        self.suppress_inherited = {symbol: False for symbol in REQUIRED_SYMBOLS}
        self.queued = {name: {} for name in STRATEGIES}
        self.daily_returns = {symbol: [] for symbol in REQUIRED_SYMBOLS}
        self.previous_session_close: dict[str, float] = {}
        self.current_session: str | None = None
        self.current_session_close: dict[str, float] = {}
        self.last_processed_timestamp: datetime | None = None
        self.equity: dict[str, list[dict[str, object]]] = {name: [] for name in STRATEGIES}
        self.warmed_up = False

    def warm_up(self, bars: Iterable[OHLCVBar]) -> None:
        if self.last_processed_timestamp is not None or any(self.equity.values()):
            raise ForwardError("warm-up cannot occur after forward processing")
        grouped = self._validated_panel(bars, require_complete_at=None)
        for timestamp, current in grouped:
            if timestamp >= self.activation:
                raise ForwardError("warm-up bars must precede activation")
            self._roll_session(timestamp)
            self._update_indicators(current)
        self.warmed_up = True
        for symbol in REQUIRED_SYMBOLS:
            self.suppress_inherited[symbol] = self.regime[symbol] == "LONG"

    def process(self, bars: Iterable[OHLCVBar], *, observed_at: datetime,
                max_staleness: timedelta | None = None) -> None:
        if observed_at.tzinfo is None or observed_at.utcoffset() is None:
            raise ForwardError("observed_at must be timezone-aware")
        grouped = self._validated_panel(bars, require_complete_at=observed_at)
        if grouped and max_staleness is not None:
            if newer_completed_eligible_bar_starts(grouped[-1][0], observed_at):
                raise ForwardError("latest forward bar is stale")
        for timestamp, current in grouped:
            if timestamp < self.activation:
                raise ForwardError("forward input cannot contain pre-activation bars")
            if self.last_processed_timestamp is not None and timestamp <= self.last_processed_timestamp:
                raise ForwardError("duplicate or out-of-order forward bar")
            self._roll_session(timestamp)
            self._execute_queued(timestamp, current)
            self._mark(timestamp, current)
            previous = dict(self.regime)
            self._update_indicators(current)
            self._queue_transitions(timestamp, previous)
            self.last_processed_timestamp = timestamp

    def save(self, path: Path) -> None:
        save_state_atomic(path, self.to_dict())

    @classmethod
    def restore(cls, path: Path) -> "ForwardEngine":
        return cls.from_dict(load_state(path))

    def _roll_session(self, timestamp: datetime) -> None:
        session = timestamp.astimezone(_NY).date().isoformat()
        if self.current_session is not None and session != self.current_session:
            for symbol, close in self.current_session_close.items():
                previous = self.previous_session_close.get(symbol)
                if previous is not None:
                    self.daily_returns[symbol].append(close / previous - 1.0)
                self.previous_session_close[symbol] = close
            self.current_session_close = {}
        self.current_session = session

    def _update_indicators(self, current: dict[str, OHLCVBar]) -> None:
        for symbol in REQUIRED_SYMBOLS:
            close = float(current[symbol].close)
            fast = self.ema[symbol]["fast"].update(close)
            slow = self.ema[symbol]["slow"].update(close)
            self.current_session_close[symbol] = close
            self.regime[symbol] = None if fast is None or slow is None else (
                "LONG" if fast > slow else "CASH")

    def _queue_transitions(self, timestamp: datetime,
                           previous: dict[str, str | None]) -> None:
        for symbol in REQUIRED_SYMBOLS:
            current = self.regime[symbol]
            if current is None or current == previous[symbol]:
                continue
            if self.suppress_inherited[symbol]:
                if current == "CASH":
                    self.suppress_inherited[symbol] = False
                continue
            if previous[symbol] is None:
                # Activation inside an existing state is not a fresh transition.
                self.suppress_inherited[symbol] = current == "LONG"
                continue
            for name in STRATEGIES:
                fraction = 1.0
                if name == "EXP-008-shadow" and current == "LONG":
                    fraction, _ = position_fraction(self.daily_returns[symbol])
                self.queued[name][symbol] = QueuedExecution(current, timestamp, fraction)

    def _execute_queued(self, timestamp: datetime, current: dict[str, OHLCVBar]) -> None:
        for name in STRATEGIES:
            broker = self.brokers[name]
            for symbol, queued in tuple(self.queued[name].items()):
                sleeve = broker.sleeves[symbol]
                if queued.target == "LONG" and sleeve.shares == 0:
                    broker.buy(symbol, float(current[symbol].open), queued.fraction,
                               queued.signal_timestamp, timestamp)
                elif queued.target == "CASH" and sleeve.shares > 0:
                    broker.sell(symbol, float(current[symbol].open),
                                queued.signal_timestamp, timestamp)
                del self.queued[name][symbol]

    def _mark(self, timestamp: datetime, current: dict[str, OHLCVBar]) -> None:
        closes = {symbol: float(current[symbol].close) for symbol in REQUIRED_SYMBOLS}
        for name, broker in self.brokers.items():
            equity, cash, market_value = broker.mark(closes)
            self.equity[name].append({
                "timestamp": timestamp.isoformat(), "equity": equity, "cash": cash,
                "market_value": market_value,
                "exposure": 0.0 if equity == 0 else market_value / equity,
            })

    def _validated_panel(self, bars: Iterable[OHLCVBar],
                         require_complete_at: datetime | None) -> list[tuple[datetime, dict[str, OHLCVBar]]]:
        rows = tuple(bars)
        problems = {name: indexes for name, indexes in validate_bars(rows).items() if indexes}
        if problems:
            raise ForwardError(f"bars failed validation: {problems}")
        grouped: dict[datetime, dict[str, OHLCVBar]] = defaultdict(dict)
        for bar in rows:
            timestamp = bar.timestamp.astimezone(timezone.utc)
            grouped[timestamp][bar.symbol] = bar
        output = []
        for timestamp in sorted(grouped):
            current = grouped[timestamp]
            if set(current) != set(REQUIRED_SYMBOLS):
                raise ForwardError("bars must be cross-symbol aligned with no imputation")
            local_date = timestamp.astimezone(_NY).date()
            sessions = get_nyse_regular_sessions(local_date, local_date)
            if not is_phase_one_session_start(timestamp, sessions):
                raise ForwardError("bar violates the frozen NYSE session rule")
            if require_complete_at is not None and timestamp + BAR_DURATION > require_complete_at.astimezone(timezone.utc):
                raise ForwardError("incomplete hourly bar")
            output.append((timestamp, current))
        return output
    def to_dict(self) -> dict[str, object]:
        return {
            "version": "FORWARD-001-state-v1", "activation": self.activation.isoformat(),
            "feed": self.feed, "warmed_up": self.warmed_up,
            "last_processed_timestamp": (None if self.last_processed_timestamp is None
                                         else self.last_processed_timestamp.isoformat()),
            "ema": {s: {k: asdict(v) for k, v in states.items()} for s, states in self.ema.items()},
            "regime": self.regime, "suppress_inherited": self.suppress_inherited,
            "queued": {n: {s: {"target": q.target,
                                  "signal_timestamp": q.signal_timestamp.isoformat(),
                                  "fraction": q.fraction}
                            for s, q in values.items()} for n, values in self.queued.items()},
            "daily_returns": self.daily_returns,
            "previous_session_close": self.previous_session_close,
            "current_session": self.current_session,
            "current_session_close": self.current_session_close,
            "brokers": {name: self._broker_dict(broker) for name, broker in self.brokers.items()},
            "equity": self.equity,
        }

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> "ForwardEngine":
        if data.get("version") != "FORWARD-001-state-v1":
            raise ForwardError("unsupported forward state version")
        brokers = data["brokers"]
        first = brokers[STRATEGIES[0]]
        engine = cls(datetime.fromisoformat(data["activation"]), feed=data["feed"],
                     initial_capital=first["initial_capital"],
                     friction_bps_per_side=first["friction_bps_per_side"])
        engine.warmed_up = data["warmed_up"]
        last = data["last_processed_timestamp"]
        engine.last_processed_timestamp = None if last is None else datetime.fromisoformat(last)
        engine.ema = {s: {k: EMAState(**v) for k, v in states.items()}
                      for s, states in data["ema"].items()}
        engine.regime = dict(data["regime"])
        engine.suppress_inherited = dict(data["suppress_inherited"])
        engine.queued = {n: {s: QueuedExecution(q["target"], datetime.fromisoformat(q["signal_timestamp"]), q["fraction"])
                             for s, q in values.items()} for n, values in data["queued"].items()}
        engine.daily_returns = {s: list(v) for s, v in data["daily_returns"].items()}
        engine.previous_session_close = dict(data["previous_session_close"])
        engine.current_session = data["current_session"]
        engine.current_session_close = dict(data["current_session_close"])
        engine.brokers = {n: cls._broker_from_dict(v) for n, v in brokers.items()}
        engine.equity = {n: list(v) for n, v in data["equity"].items()}
        return engine

    @staticmethod
    def _broker_dict(broker: PaperBroker) -> dict[str, object]:
        return {"symbols": list(broker.symbols), "initial_capital": broker.initial_capital,
                "friction_bps_per_side": broker.friction_bps_per_side,
                "sleeves": {s: asdict(v) for s, v in broker.sleeves.items()},
                "fills": [{**asdict(f), "signal_timestamp": f.signal_timestamp.isoformat(),
                           "execution_timestamp": f.execution_timestamp.isoformat()} for f in broker.fills],
                "cumulative_transaction_costs": broker.cumulative_transaction_costs}

    @staticmethod
    def _broker_from_dict(data: dict[str, object]) -> PaperBroker:
        broker = PaperBroker(tuple(data["symbols"]), data["initial_capital"], data["friction_bps_per_side"])
        broker.sleeves = {s: Sleeve(**v) for s, v in data["sleeves"].items()}
        broker.fills = [PaperFill(**{**f,
                         "signal_timestamp": datetime.fromisoformat(f["signal_timestamp"]),
                         "execution_timestamp": datetime.fromisoformat(f["execution_timestamp"])})
                        for f in data["fills"]]
        broker.cumulative_transaction_costs = data["cumulative_transaction_costs"]
        return broker


def newer_completed_eligible_bar_starts(
    latest_bar_start: datetime, observed_at: datetime,
) -> tuple[datetime, ...]:
    """Return eligible NYSE bar starts missing after the latest batch bar.

    Wall-clock time outside an official session is irrelevant. A bar becomes
    expected only when its full one-hour interval has completed.
    """

    latest = latest_bar_start.astimezone(timezone.utc)
    observed = observed_at.astimezone(timezone.utc)
    if observed <= latest:
        return ()
    start_date = latest.astimezone(_NY).date()
    end_date = observed.astimezone(_NY).date()
    sessions = get_nyse_regular_sessions(start_date, end_date)
    return tuple(
        start.astimezone(timezone.utc)
        for session in sessions.values()
        for start in phase_one_bar_starts(session)
        if start.astimezone(timezone.utc) > latest
        and start.astimezone(timezone.utc) + BAR_DURATION <= observed
    )
