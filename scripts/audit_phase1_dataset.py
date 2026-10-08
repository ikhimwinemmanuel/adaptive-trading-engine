"""Explicit command-line entry point for the Phase 1 dataset audit."""

from trading_engine.data.audit import (
    DEFAULT_AUDIT_PATH,
    DEFAULT_CSV_PATH,
    DEFAULT_METADATA_PATH,
    DatasetAuditError,
    audit_phase_one_dataset,
    write_audit_report,
)


def main() -> None:
    try:
        report = audit_phase_one_dataset(DEFAULT_CSV_PATH, DEFAULT_METADATA_PATH)
        write_audit_report(report, DEFAULT_AUDIT_PATH)
    except (DatasetAuditError, OSError) as error:
        raise SystemExit(f"Phase 1 dataset audit could not run: {error}") from error

    print(f"audit passed: {report['audit_passed']}")
    print(f"total rows: {report['total_rows']}")
    print(f"checksum match: {report['checksum_match']}")
    print(f"common timestamps: {report['common_timestamp_count']}")
    print(
        "missing timestamps per symbol: "
        f"{report['missing_timestamp_count_per_symbol']}"
    )
    print(f"audit report: {DEFAULT_AUDIT_PATH}")

    if not report["checksum_match"]:
        raise SystemExit("Phase 1 dataset audit failed: CSV checksum mismatch")
    if not report["audit_passed"]:
        raise SystemExit("Phase 1 dataset audit failed; inspect the audit report")


if __name__ == "__main__":
    main()
