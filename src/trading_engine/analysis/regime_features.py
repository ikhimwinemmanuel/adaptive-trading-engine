"""Causal pre-entry features for the locked EMA baseline."""

from __future__ import annotations

import csv
import math
from collections import defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean, median, stdev

from trading_engine.data.alignment import HOLDOUT_START, REQUIRED_SYMBOLS
from trading_engine.strategies.ema_baseline import EMABaselineSignalRow, SignalState

SLOPE_LOOKBACK_BARS = 5
TRAILING_LOOKBACK_BARS = 20
CONTINUOUS_FEATURES = (
    "ema_separation", "ema20_slope", "ema100_slope", "trailing_return",
    "realized_volatility", "recent_range_to_price",
)


@dataclass(frozen=True, slots=True)
class CompletedEntry:
    entry_id: int
    symbol: str
    signal_timestamp: datetime
    execution_timestamp: datetime
    exit_timestamp: datetime
    entry_capital: float
    net_pnl: float


@dataclass(frozen=True, slots=True)
class EntryObservation:
    entry_id: int
    symbol: str
    signal_timestamp: str
    calendar_year: int
    ema_separation: float
    ema20_slope: float
    ema100_slope: float
    trailing_return: float
    realized_volatility: float
    recent_range_to_price: float
    cross_asset_breadth: float
    spy_regime_long: bool
    profitable: bool
    net_trade_return: float
    net_pnl: float
    holding_duration_hours: float
    lasted_at_least_20_days: bool


def _utc(value: str) -> datetime:
    timestamp = datetime.fromisoformat(value)
    if timestamp.tzinfo is None:
        raise ValueError("timestamps must be timezone-aware")
    timestamp = timestamp.astimezone(timezone.utc)
    if timestamp >= HOLDOUT_START:
        raise ValueError("EXP-004 refuses to access observations from 2025 or later")
    return timestamp


def read_completed_entries(path: Path) -> list[CompletedEntry]:
    """Pair EXP-001 orders and retain only completed CASH-to-LONG entries."""

    with path.open("r", encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source)
        required = {"symbol", "side", "signal_timestamp", "execution_timestamp",
                    "execution_price", "shares", "realized_pnl"}
        if reader.fieldnames is None or not required.issubset(reader.fieldnames):
            raise ValueError("EXP-001 trades.csv has an incompatible schema")
        open_entries: dict[str, tuple[datetime, datetime, float]] = {}
        completed = []
        for row in reader:
            symbol = row["symbol"]
            if symbol not in REQUIRED_SYMBOLS:
                raise ValueError(f"unsupported symbol: {symbol}")
            signal_time = _utc(row["signal_timestamp"])
            execution_time = _utc(row["execution_timestamp"])
            if execution_time <= signal_time:
                raise ValueError("execution must occur after its signal bar")
            if row["side"] == "BUY":
                if symbol in open_entries:
                    raise ValueError(f"overlapping entry for {symbol}")
                capital = float(row["execution_price"]) * float(row["shares"])
                open_entries[symbol] = (signal_time, execution_time, capital)
            elif row["side"] == "SELL":
                entry = open_entries.pop(symbol, None)
                if entry is None or not row["realized_pnl"].strip():
                    raise ValueError(f"unmatched completed exit for {symbol}")
                entry_signal, entry_execution, capital = entry
                completed.append(CompletedEntry(
                    len(completed) + 1, symbol, entry_signal, entry_execution,
                    execution_time, capital, float(row["realized_pnl"]),
                ))
            else:
                raise ValueError(f"unsupported trade side: {row['side']}")
    return completed


def build_entry_observations(
    rows: list[EMABaselineSignalRow] | tuple[EMABaselineSignalRow, ...],
    entries: list[CompletedEntry] | tuple[CompletedEntry, ...],
) -> list[EntryObservation]:
    """Build features at signal-bar close, then attach outcome labels."""

    histories: dict[str, list[EMABaselineSignalRow]] = defaultdict(list)
    panel: dict[tuple[str, datetime], tuple[int, EMABaselineSignalRow]] = {}
    by_time: dict[datetime, dict[str, EMABaselineSignalRow]] = defaultdict(dict)
    for row in rows:
        timestamp = row.feature.bar.timestamp.astimezone(timezone.utc)
        if timestamp >= HOLDOUT_START:
            raise ValueError("EXP-004 refuses to access observations from 2025 or later")
        index = len(histories[row.feature.bar.symbol])
        histories[row.feature.bar.symbol].append(row)
        panel[(row.feature.bar.symbol, timestamp)] = (index, row)
        by_time[timestamp][row.feature.bar.symbol] = row

    # Feature dictionaries are completed before any outcome field is read below.
    causal_features: list[dict[str, object]] = []
    for entry in entries:
        match = panel.get((entry.symbol, entry.signal_timestamp))
        if match is None:
            raise ValueError("entry signal timestamp is absent from locked signal panel")
        index, current = match
        if current.signal is not SignalState.LONG:
            raise ValueError("completed entry does not reference a LONG signal")
        if index < TRAILING_LOOKBACK_BARS:
            raise ValueError("insufficient causal history for fixed feature lookbacks")
        history = histories[entry.symbol]
        bar = current.feature.bar
        ema20 = current.feature.ema_20
        ema100 = current.feature.ema_100
        prior20 = history[index - SLOPE_LOOKBACK_BARS].feature.ema_20
        prior100 = history[index - SLOPE_LOOKBACK_BARS].feature.ema_100
        if None in (ema20, ema100, prior20, prior100):
            raise ValueError("EMA history is unavailable at a completed entry")
        closes = [item.feature.bar.close for item in history[index - TRAILING_LOOKBACK_BARS:index + 1]]
        returns = [current_close / prior_close - 1.0
                   for prior_close, current_close in zip(closes, closes[1:])]
        range_rows = history[index - TRAILING_LOOKBACK_BARS + 1:index + 1]
        contemporaneous = by_time[entry.signal_timestamp]
        if set(contemporaneous) != set(REQUIRED_SYMBOLS):
            raise ValueError("signal panel is not aligned at entry time")
        causal_features.append({
            "entry_id": entry.entry_id, "symbol": entry.symbol,
            "signal_timestamp": entry.signal_timestamp.isoformat(),
            "calendar_year": entry.signal_timestamp.year,
            "ema_separation": (float(ema20) - float(ema100)) / bar.close,
            "ema20_slope": (float(ema20) - float(prior20)) / (SLOPE_LOOKBACK_BARS * bar.close),
            "ema100_slope": (float(ema100) - float(prior100)) / (SLOPE_LOOKBACK_BARS * bar.close),
            "trailing_return": closes[-1] / closes[0] - 1.0,
            "realized_volatility": stdev(returns),
            "recent_range_to_price": (
                max(item.feature.bar.high for item in range_rows)
                - min(item.feature.bar.low for item in range_rows)
            ) / bar.close,
            "cross_asset_breadth": sum(
                item.signal is SignalState.LONG for item in contemporaneous.values()
            ) / len(REQUIRED_SYMBOLS),
            "spy_regime_long": contemporaneous["SPY"].signal is SignalState.LONG,
        })

    entry_by_id = {entry.entry_id: entry for entry in entries}
    observations = []
    for features in causal_features:
        entry = entry_by_id[int(features["entry_id"])]
        duration_hours = (entry.exit_timestamp - entry.execution_timestamp).total_seconds() / 3600.0
        observations.append(EntryObservation(
            **features,
            profitable=entry.net_pnl > 0,
            net_trade_return=entry.net_pnl / entry.entry_capital,
            net_pnl=entry.net_pnl,
            holding_duration_hours=duration_hours,
            lasted_at_least_20_days=duration_hours >= 20 * 24,
        ))
    return observations


def _group_metrics(rows: list[EntryObservation]) -> dict[str, object]:
    winners = [row.net_pnl for row in rows if row.net_pnl > 0]
    losers = [row.net_pnl for row in rows if row.net_pnl < 0]
    return {
        "trades": len(rows),
        "win_rate": None if not rows else len(winners) / len(rows),
        "average_net_return": None if not rows else mean(row.net_trade_return for row in rows),
        "expectancy": None if not rows else mean(row.net_pnl for row in rows),
        "profit_factor": None if not losers else sum(winners) / -sum(losers),
        "median_holding_duration_hours": None if not rows else median(row.holding_duration_hours for row in rows),
    }


def quintile_analysis(observations: list[EntryObservation]) -> list[dict[str, object]]:
    output = []
    count = len(observations)
    for feature in CONTINUOUS_FEATURES:
        ordered = sorted(observations, key=lambda row: (getattr(row, feature), row.entry_id))
        groups: dict[int, list[EntryObservation]] = defaultdict(list)
        for rank, row in enumerate(ordered):
            quintile = min(5, rank * 5 // count + 1)
            groups[quintile].append(row)
        for quintile in range(1, 6):
            selected = groups[quintile]
            output.append({
                "feature": feature, "quintile": quintile,
                "feature_min": min(getattr(row, feature) for row in selected),
                "feature_max": max(getattr(row, feature) for row in selected),
                **_group_metrics(selected),
            })
    return output


def grouped_analysis(observations: list[EntryObservation], field: str) -> list[dict[str, object]]:
    groups: dict[object, list[EntryObservation]] = defaultdict(list)
    for row in observations:
        groups[getattr(row, field)].append(row)
    return [{field: value, **_group_metrics(groups[value])}
            for value in sorted(groups)]


def feature_associations(observations: list[EntryObservation]) -> dict[str, object]:
    def correlation(xs: list[float], ys: list[float]) -> float | None:
        if len(xs) < 3 or len(set(xs)) < 2 or len(set(ys)) < 2:
            return None
        x_mean, y_mean = mean(xs), mean(ys)
        numerator = sum((x - x_mean) * (y - y_mean) for x, y in zip(xs, ys))
        denominator = math.sqrt(sum((x - x_mean) ** 2 for x in xs)
                                * sum((y - y_mean) ** 2 for y in ys))
        return None if denominator == 0 else numerator / denominator

    return {
        feature: {
            "pearson_net_trade_return": correlation(
                [getattr(row, feature) for row in observations],
                [row.net_trade_return for row in observations],
            ),
            "point_biserial_lasted_20_days": correlation(
                [getattr(row, feature) for row in observations],
                [float(row.lasted_at_least_20_days) for row in observations],
            ),
            "observations": len(observations),
        }
        for feature in CONTINUOUS_FEATURES
    }


def observation_rows(observations: list[EntryObservation]) -> list[dict[str, object]]:
    return [asdict(row) for row in observations]
