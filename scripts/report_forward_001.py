"""Print current FORWARD-001 performance without mutating state."""

from __future__ import annotations

import json
from pathlib import Path

from trading_engine.forward.engine import ForwardEngine
from trading_engine.forward.reporting import current_report

ROOT = Path(__file__).resolve().parents[1]

if __name__ == "__main__":
    engine = ForwardEngine.restore(ROOT / "data/forward/state/FORWARD-001.json")
    print(json.dumps(current_report(engine), indent=2, sort_keys=True))
