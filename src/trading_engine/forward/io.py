"""Strict CSV and atomic-output helpers for FORWARD-001."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import tempfile
from datetime import datetime
from pathlib import Path

from trading_engine.data.models import OHLCVBar


def read_bars_csv(path: Path) -> tuple[OHLCVBar, ...]:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = tuple(OHLCVBar(
            raw["symbol"], datetime.fromisoformat(raw["timestamp"].replace("Z", "+00:00")),
            float(raw["open"]), float(raw["high"]), float(raw["low"]),
            float(raw["close"]), float(raw["volume"]),
        ) for raw in csv.DictReader(handle))
    return rows


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            json.dump(value, handle, sort_keys=True, indent=2, allow_nan=False)
            handle.write("\n")
            handle.flush(); os.fsync(handle.fileno())
        os.replace(temporary, path)
    except BaseException:
        try: os.unlink(temporary)
        except FileNotFoundError: pass
        raise
