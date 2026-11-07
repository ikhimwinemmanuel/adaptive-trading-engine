"""Initialize isolated FORWARD-002-IEX paper state."""
import argparse
import json
import subprocess
from datetime import datetime
from pathlib import Path
from trading_engine.forward.engine import ForwardEngine
from trading_engine.forward.forward_002_iex import COMPARABILITY_WARNING, EXPERIMENT_ID, experiment_root
from trading_engine.forward.io import atomic_json, read_bars_csv, sha256_file

ROOT = Path(__file__).resolve().parents[1]

def main():
    base = experiment_root(ROOT); warm = base / "warmup"
    parser = argparse.ArgumentParser()
    parser.add_argument("--warmup", type=Path, default=warm / "warmup_forward_002_iex.csv")
    parser.add_argument("--metadata", type=Path, default=warm / "warmup_forward_002_iex.metadata.json")
    parser.add_argument("--activation")
    parser.add_argument("--feed", choices=("iex",), default="iex")
    args = parser.parse_args()
    state = base / "state" / "FORWARD-002-IEX.json"
    manifest = ROOT / "results" / EXPERIMENT_ID / "manifest.json"
    if state.exists() or manifest.exists(): raise SystemExit("refusing to overwrite FORWARD-002-IEX")
    metadata = json.loads(args.metadata.read_text(encoding="utf-8"))
    if metadata.get("experiment_id") != EXPERIMENT_ID or metadata.get("feed") != "iex":
        raise SystemExit("warm-up metadata is not canonical FORWARD-002-IEX/IEX")
    activation = datetime.fromisoformat(metadata["activation_timestamp"])
    if args.activation and datetime.fromisoformat(args.activation).astimezone(activation.tzinfo) != activation:
        raise SystemExit("activation differs from canonical IEX warm-up")
    if metadata.get("warmup_sha256") != sha256_file(args.warmup):
        raise SystemExit("IEX warm-up checksum mismatch")
    engine = ForwardEngine(activation, feed="iex"); engine.warm_up(read_bars_csv(args.warmup)); engine.save(state)
    config = ROOT / "config" / "forward_002_iex.json"
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, check=True,
                            capture_output=True, text=True).stdout.strip()
    atomic_json(manifest, {"experiment_id": EXPERIMENT_ID, "paper_only": True,
        "activation_timestamp": engine.activation.isoformat(), "feed": "iex",
        "symbols": list(engine.brokers["EXP-001-primary"].symbols), "timeframe": "1 hour",
        "adjustment": "all", "warmup_start": metadata["warmup_start"],
        "warmup_sha256": sha256_file(args.warmup), "git_commit": commit,
        "configuration_sha256": sha256_file(config),
        "initial_capital_per_strategy": 10_000,
        "costs": {"spread_bps_per_side": 1, "slippage_bps_per_side": 1, "commission": 0, "fx": 0},
        "strategies": {"primary": "EXP-001", "shadow": "EXP-008"},
        "session_rule": metadata["session_calendar_rule"],
        "comparability_warning": COMPARABILITY_WARNING, "order_submission_capability": False})
    for name in ("bars", "trades", "equity"): (base / name).mkdir(parents=True, exist_ok=True)

if __name__ == "__main__": main()
