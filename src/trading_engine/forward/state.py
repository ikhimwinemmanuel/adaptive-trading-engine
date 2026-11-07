"""Checksummed atomic persistence for FORWARD-001."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path


class StateIntegrityError(ValueError):
    pass


def canonical_json(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def save_state_atomic(path: Path, state: dict[str, object]) -> None:
    payload = canonical_json(state)
    envelope = {"checksum": hashlib.sha256(payload.encode()).hexdigest(), "state": state}
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(canonical_json(envelope) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except BaseException:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise


def load_state(path: Path) -> dict[str, object]:
    try:
        envelope = json.loads(path.read_text(encoding="utf-8"))
        state = envelope["state"]
        expected = hashlib.sha256(canonical_json(state).encode()).hexdigest()
        if envelope.get("checksum") != expected:
            raise StateIntegrityError("forward state checksum mismatch")
        if not isinstance(state, dict):
            raise StateIntegrityError("forward state payload is not an object")
        return state
    except StateIntegrityError:
        raise
    except Exception as error:
        raise StateIntegrityError("forward state is unreadable or corrupted") from error
