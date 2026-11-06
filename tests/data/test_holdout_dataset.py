import json
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import scripts.run_locked_holdout as holdout
from alpaca.data.enums import DataFeed

from trading_engine.data.alignment import (
    REQUIRED_SYMBOLS, align_phase_one_bars, read_bars, sha256_file, write_bars,
)
from trading_engine.data.holdout_dataset import (
    HOLDOUT_END_EXCLUSIVE, _validate_raw, build_locked_holdout_dataset,
)
from trading_engine.data.models import OHLCVBar
from trading_engine.features.ema import calculate_ema_features
from trading_engine.strategies.ema_baseline import generate_ema_baseline_signals

import trading_engine.data.holdout_dataset as holdout_module

UTC = timezone.utc
ROOT = Path(__file__).resolve().parents[2]


def aligned_panel(start, timestamps, close_offset=0):
    bars = []
    for index, timestamp in enumerate(timestamps):
        for offset, symbol in enumerate(sorted(REQUIRED_SYMBOLS)):
            price = 100 + close_offset + index + offset
            bars.append(OHLCVBar(symbol, timestamp, price, price, price, price, 1_000))
    return bars


def history_and_holdout():
    historical_times = [datetime(2024, 11, 1, 15, tzinfo=UTC)
                        + timedelta(days=day, hours=hour)
                        for day in range(30) for hour in range(4)]
    holdout_times = [datetime(2025, 1, 2, 15, tzinfo=UTC),
                     datetime(2025, 1, 3, 15, tzinfo=UTC)]
    return (aligned_panel(None, historical_times),
            aligned_panel(None, holdout_times, close_offset=50))


class HoldoutContinuityTests(unittest.TestCase):
    def test_ema_is_continuous_across_2024_to_2025(self):
        history, holdout = history_and_holdout()
        continuous = calculate_ema_features([*history, *holdout])
        first = next(row for row in continuous
                     if row.bar.timestamp.year == 2025 and row.bar.symbol == "SPY")
        restarted = calculate_ema_features(holdout)
        restarted_first = next(row for row in restarted if row.bar.symbol == "SPY")
        self.assertIsNotNone(first.ema_20); self.assertIsNotNone(first.ema_100)
        self.assertIsNone(restarted_first.ema_20); self.assertIsNone(restarted_first.ema_100)

    def test_pre_2025_history_affects_early_2025_ema(self):
        history, holdout = history_and_holdout()
        changed = [OHLCVBar(b.symbol, b.timestamp, b.open + 20, b.high + 20,
                            b.low + 20, b.close + 20, b.volume) for b in history]
        first = calculate_ema_features([*history, *holdout])[-8]
        second = calculate_ema_features([*changed, *holdout])[-8]
        self.assertNotEqual(first.ema_20, second.ema_20)
        self.assertNotEqual(first.ema_100, second.ema_100)

    def test_future_observations_cannot_change_earlier_features_or_signal(self):
        history, holdout = history_and_holdout()
        prefix = generate_ema_baseline_signals(calculate_ema_features([*history, *holdout[:4]]))
        full = generate_ema_baseline_signals(calculate_ema_features([*history, *holdout]))
        self.assertEqual(prefix, full[:len(prefix)])


class HoldoutValidationTests(unittest.TestCase):
    def test_incomplete_cross_symbol_timestamp_is_removed_without_imputation(self):
        _, holdout = history_and_holdout()
        incomplete = [b for b in holdout
                      if not (b.timestamp == holdout[0].timestamp and b.symbol == "QQQ")]
        result = align_phase_one_bars(incomplete, observation_end=HOLDOUT_END_EXCLUSIVE)
        self.assertEqual(result.incomplete_timestamps_removed, 1)
        self.assertEqual(result.rows_removed, 3)
        self.assertEqual(len(result.bars), 4)

    def test_after_locked_end_is_rejected(self):
        bars = aligned_panel(None, [datetime(2026, 10, 1, 15, tzinfo=UTC)])
        with self.assertRaisesRegex(ValueError, "outside"):
            _validate_raw(bars)

    def test_existing_nyse_session_filter_is_reused(self):
        history, holdout_bars = history_and_holdout()
        with TemporaryDirectory() as directory:
            paths, client = self._fixture(Path(directory), history, holdout_bars)
            with patch.object(holdout_module, "git_provenance", return_value="a" * 40), \
                 patch.object(holdout_module, "_freeze_commit", return_value="b" * 40), \
                 patch.object(holdout_module, "DEVELOPMENT_ALIGNED_SHA256",
                              sha256_file(paths["development_path"])), \
                 patch.object(holdout_module, "filter_phase_one_session_bars",
                              wraps=holdout_module.filter_phase_one_session_bars) as session_filter:
                build_locked_holdout_dataset(client, **paths)
            session_filter.assert_called_once()
            request = client.fetch_bars.call_args
            self.assertEqual(request.args[0], list(REQUIRED_SYMBOLS))
            self.assertEqual(request.kwargs["feed"], DataFeed.SIP)
            self.assertEqual(request.args[1].astimezone(holdout_module._NEW_YORK).date(),
                             holdout_module.HOLDOUT_START_DATE)
            self.assertEqual(request.args[2].astimezone(holdout_module._NEW_YORK).date(),
                             holdout_module.HOLDOUT_END_DATE)

    def test_output_is_holdout_only_and_deterministic(self):
        history, holdout_bars = history_and_holdout()
        checksums = []
        for _ in range(2):
            with TemporaryDirectory() as directory:
                paths, client = self._fixture(Path(directory), history, holdout_bars)
                with patch.object(holdout_module, "git_provenance", return_value="a" * 40), \
                     patch.object(holdout_module, "_freeze_commit", return_value="b" * 40), \
                     patch.object(holdout_module, "DEVELOPMENT_ALIGNED_SHA256",
                                  sha256_file(paths["development_path"])):
                    artifacts = build_locked_holdout_dataset(client, **paths)
                output = holdout._read_holdout_rows(paths["output_path"])
                warmup = holdout._read_warmup_rows(paths["warmup_path"])
                self.assertTrue(all(2025 <= row.feature.bar.timestamp.year <= 2026
                                    for _, current in output.grouped for row in current.values()))
                self.assertTrue(all(row.feature.bar.timestamp < HOLDOUT_END_EXCLUSIVE
                                    for _, current in output.grouped for row in current.values()))
                self.assertTrue(all(row.feature.bar.timestamp.year < 2025
                                    for _, current in warmup.grouped
                                    for row in current.values()))
                self.assertEqual(len({timestamp.date()
                                      for timestamp, _ in warmup.grouped}), 21)
                metadata = json.loads(paths["metadata_path"].read_text(encoding="utf-8"))
                self.assertEqual(metadata["feed"], "sip")
                self.assertEqual(metadata["adjustment"], "all")
                self.assertTrue(metadata["no_imputation"])
                self.assertIn("historical causal context", metadata["warmup_statement"])
                checksums.append(artifacts.csv_sha256)
        self.assertEqual(checksums[0], checksums[1])

    def test_dirty_worktree_refuses_before_inputs_or_download(self):
        client = Mock()
        with patch.object(holdout_module, "git_provenance", side_effect=RuntimeError("dirty")):
            with self.assertRaisesRegex(RuntimeError, "dirty"):
                build_locked_holdout_dataset(client, root=Path("missing"),
                    config_path=Path("missing"), development_path=Path("missing"),
                    development_metadata_path=Path("missing"), output_path=Path("missing"),
                    warmup_path=Path("missing"), metadata_path=Path("missing"))
        client.fetch_bars.assert_not_called()

    def test_overwrite_is_refused_before_download(self):
        client = Mock()
        with TemporaryDirectory() as directory:
            root = Path(directory); output = root / "output.csv"; output.touch()
            with patch.object(holdout_module, "git_provenance", return_value="a" * 40), \
                 patch.object(holdout_module, "_freeze_commit", return_value="b" * 40), \
                 patch.object(holdout_module, "_canonical_text_sha256",
                              return_value=holdout_module.FROZEN_CONFIG_SHA256):
                with self.assertRaisesRegex(FileExistsError, "refusing overwrite"):
                    build_locked_holdout_dataset(client, root=root, config_path=root / "config",
                        development_path=root / "dev", development_metadata_path=root / "meta",
                        output_path=output, warmup_path=root / "warmup.csv",
                        metadata_path=root / "output.json")
            client.fetch_bars.assert_not_called()

    @staticmethod
    def _fixture(root, history, holdout_bars):
        development = root / "development.csv"; write_bars(development, history)
        development_metadata = root / "development.json"
        development_metadata.write_text(json.dumps({
            "aligned_dataset_sha256": sha256_file(development)}), encoding="utf-8")
        client = Mock(); client.fetch_bars.return_value = holdout_bars
        return ({"root": ROOT, "config_path": ROOT / "config" / "frozen_system_v1_1.json",
                 "development_path": development,
                 "development_metadata_path": development_metadata,
                 "output_path": root / "holdout_signals.csv",
                 "warmup_path": root / "holdout_warmup.csv",
                 "metadata_path": root / "holdout_metadata.json"}, client)


if __name__ == "__main__": unittest.main()
