"""Fixed Ridge walk-forward prediction of completed-trade net returns."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone

from scipy.stats import pearsonr, spearmanr
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from trading_engine.analysis.regime_features import CompletedEntry, EntryObservation
from trading_engine.ml.walk_forward import TEST_YEARS, feature_matrix

RIDGE_ALPHA = 1.0
ENTRY_THRESHOLD = 0.0
MAX_DRAWDOWN_TOLERANCE = 0.02


@dataclass(frozen=True, slots=True)
class QualityPrediction:
    entry_id: int
    symbol: str
    signal_timestamp: str
    test_year: int
    predicted_net_trade_return: float
    actual_net_trade_return: float
    accepted: bool


def make_ridge_pipeline() -> Pipeline:
    return Pipeline([
        ("preprocessing", ColumnTransformer([
            ("continuous", StandardScaler(), list(range(7))),
            ("binary", "passthrough", [7]),
            ("symbol", OneHotEncoder(handle_unknown="ignore"), [8]),
        ])),
        ("model", Ridge(alpha=RIDGE_ALPHA, fit_intercept=True)),
    ])


def regression_metrics(actual: list[float], predicted: list[float]) -> dict[str, float | None]:
    if not actual:
        raise ValueError("regression metrics require observations")
    pearson = None if len(actual) < 2 or len(set(actual)) < 2 or len(set(predicted)) < 2 else float(pearsonr(actual, predicted).statistic)
    spearman = None if len(actual) < 2 or len(set(actual)) < 2 or len(set(predicted)) < 2 else float(spearmanr(actual, predicted).statistic)
    return {
        "pearson_correlation": pearson,
        "spearman_correlation": spearman,
        "mae": float(mean_absolute_error(actual, predicted)),
        "rmse": float(mean_squared_error(actual, predicted) ** 0.5),
        "r2": (None if len(actual) < 2 or len(set(actual)) < 2
               else float(r2_score(actual, predicted))),
    }


def ridge_walk_forward_fit(
    observations: list[EntryObservation], entries: list[CompletedEntry],
) -> tuple[list[dict[str, object]], list[QualityPrediction], dict[int, Pipeline]]:
    entry_by_id = {entry.entry_id: entry for entry in entries}
    folds, predictions, models = [], [], {}
    for year in TEST_YEARS:
        boundary = datetime(year, 1, 1, tzinfo=timezone.utc)
        train = [row for row in observations
                 if entry_by_id[row.entry_id].exit_timestamp < boundary]
        test = [row for row in observations if row.calendar_year == year]
        if not train or not test:
            raise ValueError(f"Ridge fold {year} lacks train or test observations")
        pipeline = make_ridge_pipeline()
        pipeline.fit(feature_matrix(train), [row.net_trade_return for row in train])
        estimates = pipeline.predict(feature_matrix(test)).tolist()
        models[year] = pipeline
        fold_predictions = [QualityPrediction(
            row.entry_id, row.symbol, row.signal_timestamp, year, estimate,
            row.net_trade_return, estimate > ENTRY_THRESHOLD,
        ) for row, estimate in zip(test, estimates)]
        predictions.extend(fold_predictions)
        actual = [row.net_trade_return for row in test]
        folds.append({
            "test_year": year, "training_cutoff": boundary.isoformat(),
            "train_observations": len(train), "test_entries": len(test),
            "accepted_entries": sum(row.accepted for row in fold_predictions),
            "rejected_entries": sum(not row.accepted for row in fold_predictions),
            **regression_metrics(actual, estimates),
        })
    return folds, predictions, models


def pooled_regression_metrics(predictions: list[QualityPrediction]) -> dict[str, object]:
    return {
        "test_entries": len(predictions),
        "accepted_entries": sum(row.accepted for row in predictions),
        "rejected_entries": sum(not row.accepted for row in predictions),
        **regression_metrics(
            [row.actual_net_trade_return for row in predictions],
            [row.predicted_net_trade_return for row in predictions],
        ),
    }


def ridge_candidate_decisions(candidates: list[EntryObservation], models: dict[int, Pipeline]):
    decisions = {}
    for candidate in candidates:
        if candidate.calendar_year not in models:
            raise ValueError(f"no Ridge fold model for {candidate.calendar_year}")
        timestamp = datetime.fromisoformat(candidate.signal_timestamp).astimezone(timezone.utc)
        estimate = float(models[candidate.calendar_year].predict(feature_matrix([candidate]))[0])
        decisions[(candidate.symbol, timestamp)] = estimate > ENTRY_THRESHOLD
    return decisions


def quality_prediction_rows(rows: list[QualityPrediction]) -> list[dict[str, object]]:
    return [asdict(row) for row in rows]


def return_per_unit_exposure(total_return: float, exposure: float) -> float | None:
    """Return the preregistered efficiency measure without implicit scaling."""

    return None if exposure == 0 else total_return / exposure


def evaluate_success(
    ridge_metrics: dict[str, float],
    ema_metrics: dict[str, float],
    pooled_regression: dict[str, float | None],
    ridge_yearly_sharpe: dict[int, float | None],
    ema_yearly_sharpe: dict[int, float | None],
) -> dict[str, object]:
    """Evaluate the five frozen EXP-006 success criteria."""

    ridge_efficiency = return_per_unit_exposure(
        ridge_metrics["total_return"], ridge_metrics["exposure"])
    ema_efficiency = return_per_unit_exposure(
        ema_metrics["total_return"], ema_metrics["exposure"])
    yearly_wins = sum(
        ridge_yearly_sharpe.get(year) is not None
        and ema_yearly_sharpe.get(year) is not None
        and float(ridge_yearly_sharpe[year]) > float(ema_yearly_sharpe[year])
        for year in TEST_YEARS
    )
    criteria = {
        "A_sharpe_exceeds_ema": ridge_metrics["sharpe"] > ema_metrics["sharpe"],
        "B_max_drawdown_within_2_percentage_points": (
            ridge_metrics["max_drawdown"]
            >= ema_metrics["max_drawdown"] - MAX_DRAWDOWN_TOLERANCE - 1e-12
        ),
        "C_total_return_or_return_per_exposure_improves": (
            ridge_metrics["total_return"] > ema_metrics["total_return"]
            or (ridge_efficiency is not None and ema_efficiency is not None
                and ridge_efficiency > ema_efficiency)
        ),
        "D_pooled_spearman_positive": (
            pooled_regression["spearman_correlation"] is not None
            and float(pooled_regression["spearman_correlation"]) > 0
        ),
        "E_sharpe_exceeds_ema_in_at_least_2_years": yearly_wins >= 2,
    }
    return {
        "criteria": criteria,
        "exp006_success": all(criteria.values()),
        "ridge_return_per_unit_exposure": ridge_efficiency,
        "ema_return_per_unit_exposure": ema_efficiency,
        "ridge_yearly_sharpe_wins": yearly_wins,
        "required_yearly_sharpe_wins": 2,
        "max_drawdown_tolerance": MAX_DRAWDOWN_TOLERANCE,
    }
