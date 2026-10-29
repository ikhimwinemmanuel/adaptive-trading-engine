"""Build the local, no-imputation Phase 1 aligned research panel."""

import json
import re
import subprocess
from pathlib import Path

from trading_engine.data.alignment import (
    align_phase_one_bars, build_alignment_metadata, read_bars, sha256_file,
    validate_aligned_bars, write_bars, write_metadata,
)

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data" / "processed" / "phase1_development_hourly.csv"
SOURCE_METADATA = ROOT / "data" / "processed" / "phase1_development_hourly.metadata.json"
OUTPUT = ROOT / "data" / "processed" / "phase1_aligned_hourly.csv"
OUTPUT_METADATA = ROOT / "data" / "processed" / "phase1_aligned_hourly.metadata.json"
EXPECTED_RESULT = {
    "common_timestamp_count": 13_518,
    "aligned_row_count": 54_072,
    "incomplete_timestamps_removed": 12,
    "rows_removed": 36,
}


def _git_provenance() -> tuple[str, bool]:
    try:
        commit_result = subprocess.run(
            ["git", "rev-parse", "--verify", "HEAD"], cwd=ROOT,
            capture_output=True, text=True, check=False, timeout=5,
        )
        status_result = subprocess.run(
            ["git", "status", "--porcelain=v1", "--untracked-files=no"],
            cwd=ROOT, capture_output=True, text=True, check=False, timeout=5,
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
    tracked_changes = [line for line in status_result.stdout.splitlines() if line]
    if tracked_changes:
        raise RuntimeError(
            "Phase 1 aligned dataset build requires a clean Git worktree; "
            f"uncommitted tracked-file changes: {tracked_changes}"
        )
    return commit, True


def build_aligned_dataset(
    *,
    source_path: Path = SOURCE,
    source_metadata_path: Path = SOURCE_METADATA,
    output_path: Path = OUTPUT,
    output_metadata_path: Path = OUTPUT_METADATA,
    expected_result: dict[str, int] | None = EXPECTED_RESULT,
) -> dict[str, object]:
    """Build the aligned panel after enforcing local provenance and integrity."""

    # This must be the first operation: a dirty tracked worktree must not read
    # source data or create/replace any output.
    commit, worktree_clean = _git_provenance()
    if not worktree_clean:  # Defensive: _git_provenance currently rejects it.
        raise RuntimeError("Phase 1 aligned dataset build requires a clean worktree")
    if not source_metadata_path.is_file():
        raise RuntimeError(f"source metadata does not exist: {source_metadata_path}")
    with source_metadata_path.open("r", encoding="utf-8") as source:
        source_metadata = json.load(source)
    source_checksum = sha256_file(source_path)
    if source_metadata.get("csv_sha256") != source_checksum:
        raise RuntimeError("source CSV does not match its development metadata checksum")
    result = align_phase_one_bars(read_bars(source_path))
    actual_result = {
        "common_timestamp_count": result.common_timestamp_count,
        "aligned_row_count": len(result.bars),
        "incomplete_timestamps_removed": result.incomplete_timestamps_removed,
        "rows_removed": result.rows_removed,
    }
    if expected_result is not None and actual_result != expected_result:
        raise RuntimeError(
            f"calculated alignment counts differ from the audited dataset: {actual_result}"
        )
    temporary = output_path.with_name(f".{output_path.name}.tmp")
    temporary_metadata = output_metadata_path.with_name(
        f".{output_metadata_path.name}.tmp"
    )
    try:
        write_bars(temporary, result.bars)
        validate_aligned_bars(read_bars(temporary))
        temporary.replace(output_path)
        aligned_checksum = sha256_file(output_path)
        metadata = build_alignment_metadata(
            result,
            source_sha256=source_checksum,
            aligned_sha256=aligned_checksum,
            git_commit=commit,
        )
        write_metadata(temporary_metadata, metadata)
        temporary_metadata.replace(output_metadata_path)
        if sha256_file(output_path) != aligned_checksum:
            raise RuntimeError("final aligned CSV checksum changed after publication")
    finally:
        temporary.unlink(missing_ok=True)
        temporary_metadata.unlink(missing_ok=True)
    return metadata


def main() -> None:
    metadata = build_aligned_dataset()
    print(f"Wrote {metadata['aligned_row_count']:,} rows to {OUTPUT}")
    print(
        "Removed "
        f"{metadata['incomplete_timestamps_removed']:,} incomplete timestamps"
    )


if __name__ == "__main__":
    main()
