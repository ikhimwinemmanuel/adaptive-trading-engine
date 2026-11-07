"""Read-only reporting for FORWARD-002-IEX."""
import json
from pathlib import Path
from trading_engine.forward.engine import ForwardEngine
from trading_engine.forward.forward_002_iex import COMPARABILITY_WARNING, EXPERIMENT_ID, experiment_root
from trading_engine.forward.reporting import current_report

ROOT = Path(__file__).resolve().parents[1]

def report(engine):
    result = current_report(engine); result["experiment_id"] = EXPERIMENT_ID
    result["comparability_warning"] = COMPARABILITY_WARNING; return result

if __name__ == "__main__":
    engine = ForwardEngine.restore(experiment_root(ROOT) / "state" / "FORWARD-002-IEX.json")
    if engine.feed != "iex": raise SystemExit("FORWARD-002-IEX state feed is not IEX")
    print(json.dumps(report(engine), indent=2, sort_keys=True))
