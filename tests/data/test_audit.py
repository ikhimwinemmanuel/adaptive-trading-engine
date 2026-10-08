import csv
import hashlib
import importlib
import json
import unittest
from collections import Counter
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import scripts.audit_phase1_dataset as audit_script
import trading_engine.data.audit as audit_module
from trading_engine.data.audit import (
    CSV_FIELDS,
    EXPECTED_SYMBOLS,
    audit_phase_one_dataset,
    write_audit_report,
)


class PhaseOneAuditTests(unittest.TestCase):
    def setUp(self) -> None:
        temporary_directory = TemporaryDirectory()
        self.addCleanup(temporary_directory.cleanup)
        self.root = Path(temporary_directory.name)
        self.csv_path = self.root / "development.csv"
        self.metadata_path = self.root / "development.metadata.json"
        self.report_path = self.root / "development.audit.json"

    @staticmethod
    def make_row(
        symbol: str,
        timestamp: datetime | str,
        **changes: object,
    ) -> dict[str, object]:
        row: dict[str, object] = {
            "symbol": symbol,
            "timestamp": (
                timestamp.isoformat() if isinstance(timestamp, datetime) else timestamp
            ),
            "open": 100.0,
            "high": 102.0,
            "low": 99.0,
            "close": 101.0,
            "volume": 1_000.0,
        }
        row.update(changes)
        return row

    def complete_rows(self, timestamps: list[datetime]) -> list[dict[str, object]]:
        return [
            self.make_row(symbol, timestamp)
            for timestamp in sorted(timestamps)
            for symbol in sorted(EXPECTED_SYMBOLS)
        ]

    def full_session_rows(self) -> list[dict[str, object]]:
        est_starts = [
            datetime(2024, 1, 2, 15, 0, tzinfo=timezone.utc) + timedelta(hours=hour)
            for hour in range(6)
        ]
        edt_starts = [
            datetime(2024, 7, 1, 14, 0, tzinfo=timezone.utc) + timedelta(hours=hour)
            for hour in range(6)
        ]
        return self.complete_rows(est_starts + edt_starts)

    def write_inputs(
        self,
        rows: list[dict[str, object]],
        *,
        metadata_changes: dict[str, object] | None = None,
    ) -> None:
        with self.csv_path.open("w", encoding="utf-8", newline="") as output:
            writer = csv.DictWriter(output, fieldnames=CSV_FIELDS, lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)

        checksum = hashlib.sha256(self.csv_path.read_bytes()).hexdigest()
        counts = Counter(str(row.get("symbol", "")) for row in rows)
        metadata: dict[str, object] = {
            "csv_sha256": checksum,
            "number_of_rows": len(rows),
            "rows_per_symbol": {
                symbol: counts[symbol] for symbol in EXPECTED_SYMBOLS
            },
            "symbols": list(EXPECTED_SYMBOLS),
        }
        if metadata_changes:
            metadata.update(metadata_changes)
        self.metadata_path.write_text(
            json.dumps(metadata),
            encoding="utf-8",
        )

    def test_valid_est_and_edt_data_passes(self) -> None:
        self.write_inputs(self.full_session_rows())

        report = audit_phase_one_dataset(self.csv_path, self.metadata_path)

        self.assertIs(report["audit_passed"], True)
        self.assertEqual(report["total_rows"], 48)
        self.assertEqual(
            report["rows_per_symbol"],
            {symbol: 12 for symbol in EXPECTED_SYMBOLS},
        )
        self.assertEqual(report["common_timestamp_count"], 12)
        self.assertEqual(report["partial_coverage_timestamp_count"], 0)
        self.assertEqual(report["holdout_violation_count"], 0)
        self.assertEqual(report["allowed_session_violation_count"], 0)
        self.assertIs(report["checksum_match"], True)

    def test_checksum_mismatch_fails_audit(self) -> None:
        self.write_inputs(
            self.full_session_rows(),
            metadata_changes={"csv_sha256": "0" * 64},
        )

        report = audit_phase_one_dataset(self.csv_path, self.metadata_path)

        self.assertIs(report["checksum_match"], False)
        self.assertIs(report["audit_passed"], False)

    def test_duplicate_identity_uses_symbol_and_equivalent_instant(self) -> None:
        timestamp = datetime(2024, 1, 2, 15, 0, tzinfo=timezone.utc)
        rows = self.complete_rows([timestamp])
        rows.append(
            self.make_row(
                "SPY",
                datetime.fromisoformat("2024-01-02T10:00:00-05:00"),
            )
        )
        self.write_inputs(rows)

        report = audit_phase_one_dataset(self.csv_path, self.metadata_path)

        self.assertEqual(report["duplicate_count"], 1)
        self.assertIs(report["audit_passed"], False)

    def test_invalid_ohlcv_values_are_counted_by_row_and_reason(self) -> None:
        first = datetime(2024, 1, 2, 15, 0, tzinfo=timezone.utc)
        second = first + timedelta(hours=1)
        rows = self.complete_rows([first, second])
        by_identity = {
            (str(row["symbol"]), str(row["timestamp"])): row for row in rows
        }
        by_identity[("SPY", first.isoformat())]["open"] = ""
        by_identity[("QQQ", first.isoformat())]["high"] = "nan"
        for field in ("open", "high", "low", "close"):
            by_identity[("IWM", first.isoformat())][field] = 0
        by_identity[("DIA", first.isoformat())]["volume"] = -1
        by_identity[("SPY", second.isoformat())]["high"] = 98
        self.write_inputs(rows)

        report = audit_phase_one_dataset(self.csv_path, self.metadata_path)

        self.assertEqual(report["invalid_value_count"], 5)
        self.assertEqual(report["missing_value_count"], 1)
        self.assertEqual(report["non_finite_value_count"], 1)
        self.assertEqual(report["non_positive_price_count"], 4)
        self.assertEqual(report["negative_volume_count"], 1)
        self.assertEqual(report["ohlc_relationship_violation_count"], 1)
        self.assertIs(report["audit_passed"], False)

    def test_timestamp_holdout_and_session_violations_are_separate(self) -> None:
        rows = [
            self.make_row("DIA", "2025-01-02T15:00:00+00:00", open="not-read"),
            self.make_row("IWM", "2024-01-02T09:00:00"),
            self.make_row("QQQ", "not-a-timestamp"),
            self.make_row("SPY", "2024-01-02T14:00:00+00:00"),
        ]
        self.write_inputs(rows)

        with patch(
            "trading_engine.data.audit.get_nyse_regular_sessions",
            wraps=audit_module.get_nyse_regular_sessions,
        ) as get_sessions:
            report = audit_phase_one_dataset(self.csv_path, self.metadata_path)

        self.assertEqual(report["holdout_violation_count"], 1)
        self.assertEqual(report["timestamp_violation_count"], 2)
        self.assertEqual(report["timezone_awareness_violation_count"], 1)
        self.assertEqual(report["allowed_session_violation_count"], 1)
        self.assertEqual(report["unparseable_numeric_value_count"], 0)
        self.assertLess(get_sessions.call_args.args[1], date(2025, 1, 1))
        self.assertIs(report["audit_passed"], False)

    def test_global_timestamp_then_symbol_order_is_required(self) -> None:
        timestamp = datetime(2024, 1, 2, 15, 0, tzinfo=timezone.utc)
        rows = [self.make_row(symbol, timestamp) for symbol in EXPECTED_SYMBOLS]
        self.write_inputs(rows)

        report = audit_phase_one_dataset(self.csv_path, self.metadata_path)

        self.assertGreater(report["order_violation_count"], 0)
        self.assertIs(report["deterministically_ordered"], False)
        self.assertIs(report["audit_passed"], False)

    def test_exact_symbol_universe_is_required(self) -> None:
        timestamp = datetime(2024, 1, 2, 15, 0, tzinfo=timezone.utc)
        rows = [
            self.make_row(symbol, timestamp)
            for symbol in ("AAPL", "IWM", "QQQ", "SPY")
        ]
        self.write_inputs(rows)

        report = audit_phase_one_dataset(self.csv_path, self.metadata_path)

        self.assertIs(report["exact_symbols_match"], False)
        self.assertEqual(report["missing_expected_symbols"], ["DIA"])
        self.assertEqual(report["unexpected_symbols"], ["AAPL"])
        self.assertIs(report["audit_passed"], False)

    def test_symbol_specific_coverage_gaps_are_reported_exactly(self) -> None:
        starts = [
            datetime(2024, 1, 2, 15, 0, tzinfo=timezone.utc) + timedelta(hours=hour)
            for hour in range(6)
        ]
        rows = self.complete_rows(starts)
        rows = [
            row
            for row in rows
            if not (
                (row["symbol"] == "QQQ" and row["timestamp"] == starts[1].isoformat())
                or (
                    row["symbol"] == "DIA"
                    and row["timestamp"] == starts[5].isoformat()
                )
            )
        ]
        self.write_inputs(rows)

        report = audit_phase_one_dataset(self.csv_path, self.metadata_path)

        self.assertIs(report["audit_passed"], True)
        self.assertEqual(report["common_timestamp_count"], 4)
        self.assertEqual(report["partial_coverage_timestamp_count"], 2)
        self.assertEqual(
            report["missing_timestamp_count_per_symbol"],
            {"SPY": 0, "QQQ": 1, "IWM": 0, "DIA": 1},
        )
        self.assertEqual(report["missing_dates_per_symbol"]["QQQ"], ["2024-01-02"])
        self.assertEqual(report["missing_dates_per_symbol"]["DIA"], ["2024-01-02"])
        self.assertEqual(len(report["missing_symbol_timestamp_combinations"]), 2)

    def test_normal_session_shared_gaps_are_reported_as_missing_data(self) -> None:
        starts = [
            datetime(2024, 1, 2, 15, 0, tzinfo=timezone.utc) + timedelta(hours=hour)
            for hour in range(3)
        ]
        self.write_inputs(self.complete_rows(starts))

        report = audit_phase_one_dataset(self.csv_path, self.metadata_path)

        self.assertIs(report["audit_passed"], True)
        self.assertEqual(
            report["market_wide_missing_session_starts_by_date"],
            {"2024-01-02": ["13:00", "14:00", "15:00"]},
        )
        self.assertEqual(report["official_early_close_dates"], [])
        self.assertIn("official NYSE schedule", report["calendar_classification"])

    def test_official_early_close_expects_only_full_pre_close_hours(self) -> None:
        starts = [
            datetime(2024, 7, 3, 14, 0, tzinfo=timezone.utc)
            + timedelta(hours=hour)
            for hour in range(3)
        ]
        self.write_inputs(self.complete_rows(starts))

        report = audit_phase_one_dataset(self.csv_path, self.metadata_path)

        self.assertIs(report["audit_passed"], True)
        self.assertEqual(report["allowed_session_violation_count"], 0)
        self.assertEqual(report["market_wide_missing_session_starts_by_date"], {})
        self.assertEqual(report["official_early_close_dates"], ["2024-07-03"])

    def test_holiday_bars_fail_session_validation(self) -> None:
        timestamp = datetime(2024, 12, 25, 15, 0, tzinfo=timezone.utc)
        self.write_inputs(self.complete_rows([timestamp]))

        report = audit_phase_one_dataset(self.csv_path, self.metadata_path)

        self.assertEqual(report["allowed_session_violation_count"], 4)
        self.assertEqual(report["non_trading_dates_with_bars"], ["2024-12-25"])
        self.assertIs(report["audit_passed"], False)

    def test_metadata_counts_must_match_csv(self) -> None:
        rows = self.full_session_rows()
        self.write_inputs(rows, metadata_changes={"number_of_rows": len(rows) + 1})

        report = audit_phase_one_dataset(self.csv_path, self.metadata_path)

        self.assertIs(report["metadata_total_rows_match"], False)
        self.assertIs(report["audit_passed"], False)

    def test_report_writer_outputs_deterministic_json(self) -> None:
        report = {"checksum_match": True, "audit_passed": True}

        write_audit_report(report, self.report_path)

        self.assertEqual(json.loads(self.report_path.read_text(encoding="utf-8")), report)
        self.assertTrue(self.report_path.read_bytes().endswith(b"\n"))


class AuditImportTests(unittest.TestCase):
    def test_imports_do_not_read_dataset_files(self) -> None:
        with patch("pathlib.Path.open", side_effect=AssertionError("unexpected read")):
            importlib.reload(audit_module)
            importlib.reload(audit_script)


if __name__ == "__main__":
    unittest.main()
