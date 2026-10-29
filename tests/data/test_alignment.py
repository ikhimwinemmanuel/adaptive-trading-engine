import hashlib
import importlib
import json
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import scripts.build_phase1_aligned_dataset as build_script
import trading_engine.data.alignment as alignment_module
from trading_engine.data.alignment import (
    AlignmentError, REQUIRED_SYMBOLS, align_phase_one_bars,
    build_alignment_metadata, sha256_file, write_bars,
)
from trading_engine.data.models import OHLCVBar


class AlignmentTests(unittest.TestCase):
    @staticmethod
    def bar(symbol, timestamp, value=100.0):
        return OHLCVBar(symbol, timestamp, value, value + 2, value - 1, value + 1, 1000.0)

    def rows(self, timestamps):
        return [self.bar(symbol, timestamp) for timestamp in timestamps for symbol in REQUIRED_SYMBOLS]

    def test_complete_timestamp_retained_and_values_unchanged(self):
        timestamp = datetime(2024, 1, 2, 15, tzinfo=timezone.utc)
        rows = [self.bar(symbol, timestamp, 100.123 + index) for index, symbol in enumerate(REQUIRED_SYMBOLS)]
        result = align_phase_one_bars(rows)
        self.assertCountEqual(result.bars, rows)
        self.assertEqual(result.rows_removed, 0)

    def test_timestamp_missing_one_etf_removed_entirely(self):
        first = datetime(2024, 1, 2, 15, tzinfo=timezone.utc)
        second = first + timedelta(hours=1)
        rows = self.rows([first, second])
        rows.remove(next(bar for bar in rows if bar.timestamp == second and bar.symbol == "QQQ"))
        result = align_phase_one_bars(rows)
        self.assertEqual({bar.timestamp for bar in result.bars}, {first})
        self.assertEqual(result.rows_removed, 3)

    def test_timestamp_missing_multiple_etfs_removed_entirely(self):
        first = datetime(2024, 1, 2, 15, tzinfo=timezone.utc)
        second = first + timedelta(hours=1)
        rows = self.rows([first]) + [self.bar("SPY", second), self.bar("DIA", second)]
        result = align_phase_one_bars(rows)
        self.assertEqual(len(result.bars), 4)
        self.assertEqual(result.rows_removed, 2)

    def test_input_is_not_mutated_and_output_is_deterministic(self):
        timestamp = datetime(2024, 1, 2, 15, tzinfo=timezone.utc)
        rows = list(reversed(self.rows([timestamp])))
        original = rows.copy()
        result = align_phase_one_bars(rows)
        self.assertEqual(rows, original)
        self.assertEqual(list(result.bars), sorted(rows, key=lambda bar: (bar.timestamp, bar.symbol)))

    def test_exact_required_universe(self):
        timestamp = datetime(2024, 1, 2, 15, tzinfo=timezone.utc)
        rows = [self.bar(symbol, timestamp) for symbol in ("SPY", "QQQ", "IWM", "AAPL")]
        with self.assertRaisesRegex(AlignmentError, "universe mismatch"):
            align_phase_one_bars(rows)

    def test_no_imputation_and_metadata_generation(self):
        first = datetime(2024, 1, 2, 15, tzinfo=timezone.utc)
        second = first + timedelta(hours=1)
        rows = self.rows([first, second])
        rows = [bar for bar in rows if not (bar.timestamp == second and bar.symbol == "QQQ")]
        result = align_phase_one_bars(rows)
        metadata = build_alignment_metadata(
            result, source_sha256="a", aligned_sha256="b", git_commit="c"
        )
        self.assertTrue(metadata["no_imputation"])
        self.assertIs(metadata["worktree_clean"], True)
        self.assertEqual(metadata["missing_observations_per_symbol_before_alignment"]["QQQ"], 1)
        self.assertEqual(metadata["incomplete_timestamps_removed"], 1)

    def test_sha256_generation(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "sample"
            path.write_bytes(b"phase-one")
            self.assertEqual(sha256_file(path), hashlib.sha256(b"phase-one").hexdigest())


class ReproducibleBuildTests(unittest.TestCase):
    def setUp(self):
        temporary_directory = TemporaryDirectory()
        self.addCleanup(temporary_directory.cleanup)
        root = Path(temporary_directory.name)
        self.source = root / "source.csv"
        self.source_metadata = root / "source.metadata.json"
        self.output = root / "aligned.csv"
        self.output_metadata = root / "aligned.metadata.json"
        timestamp = datetime(2024, 1, 2, 15, tzinfo=timezone.utc)
        bars = [AlignmentTests.bar(symbol, timestamp) for symbol in REQUIRED_SYMBOLS]
        write_bars(self.source, bars)
        self.source_metadata.write_text(
            json.dumps({"csv_sha256": sha256_file(self.source)}), encoding="utf-8"
        )

    def build(self):
        return build_script.build_aligned_dataset(
            source_path=self.source,
            source_metadata_path=self.source_metadata,
            output_path=self.output,
            output_metadata_path=self.output_metadata,
            expected_result=None,
        )

    def test_dirty_tracked_worktree_is_rejected_before_source_or_output_access(self):
        with (
            patch.object(
                build_script,
                "_git_provenance",
                side_effect=RuntimeError("uncommitted tracked-file changes"),
            ),
            patch.object(build_script, "read_bars") as read_bars,
        ):
            with self.assertRaisesRegex(RuntimeError, "tracked-file changes"):
                self.build()
        read_bars.assert_not_called()
        self.assertFalse(self.output.exists())
        self.assertFalse(self.output_metadata.exists())

    def test_ignored_and_untracked_files_do_not_make_worktree_dirty(self):
        commit = Mock(returncode=0, stdout="a" * 40 + "\n")
        status = Mock(returncode=0, stdout="")
        with patch.object(build_script.subprocess, "run", side_effect=[commit, status]) as run:
            self.assertEqual(build_script._git_provenance(), ("a" * 40, True))
        self.assertEqual(
            run.call_args_list[1].args[0],
            ["git", "status", "--porcelain=v1", "--untracked-files=no"],
        )

    def test_source_checksum_mismatch_is_rejected_without_output(self):
        self.source_metadata.write_text(
            json.dumps({"csv_sha256": "0" * 64}), encoding="utf-8"
        )
        with patch.object(build_script, "_git_provenance", return_value=("a" * 40, True)):
            with self.assertRaisesRegex(RuntimeError, "does not match"):
                self.build()
        self.assertFalse(self.output.exists())

    def test_clean_build_records_true_and_final_checksum(self):
        with patch.object(build_script, "_git_provenance", return_value=("a" * 40, True)):
            metadata = self.build()
        written_metadata = json.loads(self.output_metadata.read_text(encoding="utf-8"))
        self.assertIs(metadata["worktree_clean"], True)
        self.assertIs(written_metadata["worktree_clean"], True)
        self.assertEqual(metadata["git_commit"], "a" * 40)
        self.assertEqual(
            written_metadata["aligned_dataset_sha256"], sha256_file(self.output)
        )


class ZAlignmentImportTests(unittest.TestCase):
    def test_imports_have_no_file_or_process_side_effects(self):
        with (
            patch("pathlib.Path.open", side_effect=AssertionError("unexpected file access")),
            patch("subprocess.run", side_effect=AssertionError("unexpected process")),
        ):
            importlib.reload(alignment_module)
            importlib.reload(build_script)


if __name__ == "__main__":
    unittest.main()
