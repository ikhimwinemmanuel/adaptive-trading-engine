"""Leakage-controlled annual walk-forward logistic entry gating."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Iterable

from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, brier_score_loss, f1_score, precision_score,
    recall_score, roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from trading_engine.analysis.regime_features import (
    CompletedEntry, EntryObservation, build_entry_observations,
)
from trading_engine.backtest.engine import PreparedBacktest
from trading_engine.data.alignment import HOLDOUT_START, REQUIRED_SYMBOLS
from trading_engine.strategies.ema_baseline import SignalState
from trading_engine.strategies.ema_baseline import EMABaselineSignalRow

CONTINUOUS_FEATURES = (
    "ema_separation", "ema20_slope", "ema100_slope", "trailing_return",
    "realized_volatility", "recent_range_to_price", "cross_asset_breadth",
)
BINARY_FEATURES = ("spy_regime_long",)
CATEGORICAL_FEATURES = ("symbol",)
PREDICTIVE_FEATURES = CONTINUOUS_FEATURES + BINARY_FEATURES + CATEGORICAL_FEATURES
TEST_YEARS = (2020, 2021, 2022, 2023, 2024)
THRESHOLD = 0.50
RANDOM_STATE = 5_005


@dataclass(frozen=True, slots=True)
class FoldPrediction:
    entry_id: int
    symbol: str
    signal_timestamp: str
    test_year: int
    probability: float
    accepted: bool
    profitable_trade: bool


def feature_matrix(rows: Iterable[EntryObservation]) -> list[list[object]]:
    return [[*(getattr(row, name) for name in CONTINUOUS_FEATURES),
             float(row.spy_regime_long), row.symbol] for row in rows]


def make_pipeline() -> Pipeline:
    preprocessing = ColumnTransformer([
        ("continuous", StandardScaler(), list(range(7))),
        ("binary", "passthrough", [7]),
        ("symbol", OneHotEncoder(handle_unknown="ignore"), [8]),
    ])
    return Pipeline([
        ("preprocessing", preprocessing),
        ("model", LogisticRegression(
            C=1.0, max_iter=2_000,
            random_state=RANDOM_STATE, class_weight=None,
        )),
    ])


def _classification_metrics(labels: list[int], probabilities: list[float]) -> dict[str, float | None]:
    predicted = [int(value >= THRESHOLD) for value in probabilities]
    auc = None if len(set(labels)) < 2 else float(roc_auc_score(labels, probabilities))
    return {
        "roc_auc": auc,
        "accuracy": float(accuracy_score(labels, predicted)),
        "precision": float(precision_score(labels, predicted, zero_division=0)),
        "recall": float(recall_score(labels, predicted, zero_division=0)),
        "f1": float(f1_score(labels, predicted, zero_division=0)),
        "brier_score": float(brier_score_loss(labels, probabilities)),
    }


def walk_forward_fit(
    observations: list[EntryObservation], entries: list[CompletedEntry],
) -> tuple[list[dict[str, object]], list[FoldPrediction], dict[int, Pipeline]]:
    entry_by_id = {entry.entry_id: entry for entry in entries}
    folds, predictions, models = [], [], {}
    for year in TEST_YEARS:
        boundary = datetime(year, 1, 1, tzinfo=timezone.utc)
        train = [row for row in observations
                 if entry_by_id[row.entry_id].exit_timestamp < boundary]
        test = [row for row in observations if row.calendar_year == year]
        if not train or not test or len({row.profitable for row in train}) < 2:
            raise ValueError(f"fold {year} lacks train/test observations or both training classes")
        pipeline = make_pipeline()
        pipeline.fit(feature_matrix(train), [int(row.profitable) for row in train])
        probabilities = pipeline.predict_proba(feature_matrix(test))[:, 1].tolist()
        labels = [int(row.profitable) for row in test]
        models[year] = pipeline
        fold_predictions = [FoldPrediction(
            row.entry_id, row.symbol, row.signal_timestamp, year, probability,
            probability >= THRESHOLD, row.profitable,
        ) for row, probability in zip(test, probabilities)]
        predictions.extend(fold_predictions)
        folds.append({
            "test_year": year,
            "training_cutoff": boundary.isoformat(),
            "train_observations": len(train), "test_entries": len(test),
            "accepted_entries": sum(row.accepted for row in fold_predictions),
            "rejected_entries": sum(not row.accepted for row in fold_predictions),
            **_classification_metrics(labels, probabilities),
        })
    return folds, predictions, models


def pooled_metrics(predictions: list[FoldPrediction]) -> dict[str, object]:
    labels = [int(row.profitable_trade) for row in predictions]
    probabilities = [row.probability for row in predictions]
    return {"test_entries": len(predictions),
            "accepted_entries": sum(row.accepted for row in predictions),
            "rejected_entries": sum(not row.accepted for row in predictions),
            **_classification_metrics(labels, probabilities)}


def predict_candidates(candidates: list[EntryObservation], models: dict[int, Pipeline]) -> dict[tuple[str, datetime], bool]:
    decisions = {}
    for candidate in candidates:
        if candidate.calendar_year not in models:
            raise ValueError(f"no pre-fitted fold model for {candidate.calendar_year}")
        timestamp = datetime.fromisoformat(candidate.signal_timestamp).astimezone(timezone.utc)
        probability = float(models[candidate.calendar_year].predict_proba(
            feature_matrix([candidate]))[0, 1])
        decisions[(candidate.symbol, timestamp)] = probability >= THRESHOLD
    return decisions


def build_oos_candidates(
    all_rows: list[EMABaselineSignalRow], *, start: datetime,
) -> list[EntryObservation]:
    """Construct unlabeled features for every baseline entry considered in OOS."""

    grouped: dict[datetime, dict[str, EMABaselineSignalRow]] = {}
    for row in all_rows:
        timestamp = row.feature.bar.timestamp.astimezone(timezone.utc)
        grouped.setdefault(timestamp, {})[row.feature.bar.symbol] = row
    times = sorted(timestamp for timestamp in grouped if timestamp >= start)
    if not times:
        return []
    previous = {symbol: grouped[times[0]][symbol].signal or SignalState.CASH
                for symbol in REQUIRED_SYMBOLS}
    dummy_entries = []
    for offset, timestamp in enumerate(times[1:], start=1):
        for symbol in REQUIRED_SYMBOLS:
            state = grouped[timestamp][symbol].signal
            if state is None or state is previous[symbol]:
                continue
            previous[symbol] = state
            if state is SignalState.LONG:
                execution = times[min(offset + 1, len(times) - 1)]
                if execution <= timestamp:
                    continue
                dummy_entries.append(CompletedEntry(
                    len(dummy_entries) + 1, symbol, timestamp, execution,
                    execution.replace(microsecond=1), 1.0, 0.0,
                ))
    return build_entry_observations(all_rows, dummy_entries)


def gated_signal_overrides(
    prepared: PreparedBacktest,
    decisions: dict[tuple[str, datetime], bool],
) -> dict[tuple[str, int], SignalState]:
    """Emit at most one decision per baseline LONG regime."""

    if not prepared.grouped:
        return {}
    previous = {symbol: prepared.grouped[0][1][symbol].signal or SignalState.CASH
                for symbol in REQUIRED_SYMBOLS}
    overrides = {}
    for index, (timestamp, current) in enumerate(prepared.grouped):
        if timestamp >= HOLDOUT_START:
            raise ValueError("EXP-005 refuses to access observations from 2025 or later")
        for symbol in REQUIRED_SYMBOLS:
            state = current[symbol].signal
            if state is None or state is previous[symbol]:
                continue
            previous[symbol] = state
            if state is SignalState.LONG:
                key = (symbol, timestamp)
                if key not in decisions:
                    if index == len(prepared.grouped) - 1:
                        continue  # No next bar exists, so no order can execute.
                    raise ValueError(f"missing frozen entry decision for {symbol} at {timestamp}")
                if decisions[key]:
                    overrides[(symbol, index)] = SignalState.LONG
            else:
                overrides[(symbol, index)] = SignalState.CASH
    return overrides


def baseline_oos_signal_overrides(prepared: PreparedBacktest) -> dict[tuple[str, int], SignalState]:
    """Start fresh in cash and follow only transitions after the OOS boundary."""

    if not prepared.grouped:
        return {}
    previous = {symbol: prepared.grouped[0][1][symbol].signal or SignalState.CASH
                for symbol in REQUIRED_SYMBOLS}
    overrides = {}
    for index, (timestamp, current) in enumerate(prepared.grouped):
        if timestamp >= HOLDOUT_START:
            raise ValueError("EXP-005 refuses to access observations from 2025 or later")
        for symbol in REQUIRED_SYMBOLS:
            state = current[symbol].signal
            if state is None or state is previous[symbol]:
                continue
            previous[symbol] = state
            overrides[(symbol, index)] = state
    return overrides


def prediction_rows(rows: list[FoldPrediction]) -> list[dict[str, object]]:
    return [asdict(row) for row in rows]
