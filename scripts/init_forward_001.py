"""Initialize FORWARD-001 state without submitting any orders."""

from __future__ import annotations

import argparse
import subprocess
from datetime import datetime
from pathlib import Path

from trading_engine.forward.engine import ForwardEngine
from trading_engine.forward.io import atomic_json, read_bars_csv, sha256_file

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--activation", required=True, help="timezone-aware ISO timestamp")
    parser.add_argument("--warmup", required=True, type=Path)
    parser.add_argument("--feed", required=True, choices=("sip", "iex"))
    args = parser.parse_args()
    state_path = ROOT / "data/forward/state/FORWARD-001.json"
    manifest_path = ROOT / "results/FORWARD-001/manifest.json"
    if state_path.exists() or manifest_path.exists():
        raise SystemExit("refusing to overwrite an initialized forward experiment")
    engine = ForwardEngine(datetime.fromisoformat(args.activation), feed=args.feed)
    engine.warm_up(read_bars_csv(args.warmup))
    engine.save(state_path)
    config_path = ROOT / "config/frozen_system_v1_1.json"
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, check=True,
                            capture_output=True, text=True).stdout.strip()
    atomic_json(manifest_path, {
        "experiment_id": "FORWARD-001", "mode": "PAPER_SHADOW_ONLY",
        "activation_timestamp": engine.activation.isoformat(), "git_commit": commit,
        "strategies": {"primary": "EXP-001", "shadow": "EXP-008"},
        "feed": engine.feed, "symbols": list(engine.brokers["EXP-001-primary"].symbols),
        "initial_capital_per_strategy": 10_000.0,
        "costs": {"spread_bps_per_side": 1, "slippage_bps_per_side": 1,
                  "commission": 0, "fx": 0},
        "configuration_sha256": sha256_file(config_path),
        "warmup_sha256": sha256_file(args.warmup),
        "order_submission_capability": False,
    })
    for directory in ("bars", "trades", "equity"):
        (ROOT / "data/forward" / directory).mkdir(parents=True, exist_ok=True)


if __name__ == "__main__":
    main()
