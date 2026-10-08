"""Explicit entry point for building the Phase 1 development dataset."""

from trading_engine.data.alpaca_client import AlpacaHistoricalDataClient
from trading_engine.data.dataset import build_phase_one_dataset, require_clean_worktree


def main() -> None:
    require_clean_worktree()
    artifacts = build_phase_one_dataset(AlpacaHistoricalDataClient())
    print(f"CSV: {artifacts.csv_path}")
    print(f"Metadata: {artifacts.metadata_path}")
    print(f"Rows: {artifacts.row_count}")
    print(f"SHA-256: {artifacts.csv_sha256}")


if __name__ == "__main__":
    main()
