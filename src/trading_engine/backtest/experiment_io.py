"""Shared input and provenance helpers for reproducible backtest experiments."""

from __future__ import annotations

import csv
import hashlib
import re
import subprocess
from datetime import datetime
from pathlib import Path

from trading_engine.data.alignment import validate_aligned_bars
from trading_engine.data.models import OHLCVBar
from trading_engine.features.ema import EMAFeatureRow
from trading_engine.strategies.ema_baseline import EMABaselineSignalRow, SignalState

SIGNAL_FIELDS = (
    "symbol", "timestamp", "open", "high", "low", "close", "volume",
    "ema_20", "ema_100", "signal",
)


def git_provenance(root: Path, experiment_id: str) -> str:
    """Return HEAD or reject any uncommitted tracked-file change."""

    try:
        commit_result = subprocess.run(
            ["git", "rev-parse", "--verify", "HEAD"], cwd=root,
            capture_output=True, text=True, check=False, timeout=5,
        )
        status_result = subprocess.run(
            ["git", "status", "--porcelain=v1", "--untracked-files=no"],
            cwd=root, capture_output=True, text=True, check=False, timeout=5,
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        raise RuntimeError("could not determine Git provenance") from error
    commit = commit_result.stdout.strip().lower()
    if (
        commit_result.returncode != 0
        or status_result.returncode != 0
        or re.fullmatch(r"[0-9a-f]{40,64}", commit) is None
    ):
        raise RuntimeError("could not determine Git provenance")
    changes = [line for line in status_result.stdout.splitlines() if line]
    if changes:
        raise RuntimeError(
            f"{experiment_id} requires a clean Git worktree; "
            f"uncommitted tracked-file changes: {changes}"
        )
    return commit


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _optional_float(value: str) -> float | None:
    return None if not value.strip() else float(value)


def read_signal_rows(path: Path) -> list[EMABaselineSignalRow]:
    """Read and validate the locked aligned EMA signal panel."""

    with path.open("r", encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source)
        if reader.fieldnames != list(SIGNAL_FIELDS):
            raise ValueError(f"CSV header must be exactly {list(SIGNAL_FIELDS)!r}")
        rows = []
        for raw in reader:
            signal = None if not raw["signal"].strip() else SignalState(raw["signal"])
            rows.append(EMABaselineSignalRow(
                feature=EMAFeatureRow(
                    bar=OHLCVBar(
                        raw["symbol"], datetime.fromisoformat(raw["timestamp"]),
                        float(raw["open"]), float(raw["high"]), float(raw["low"]),
                        float(raw["close"]), float(raw["volume"]),
                    ),
                    ema_20=_optional_float(raw["ema_20"]),
                    ema_100=_optional_float(raw["ema_100"]),
                ),
                signal=signal,
            ))
    validate_aligned_bars(row.feature.bar for row in rows)
    return rows
