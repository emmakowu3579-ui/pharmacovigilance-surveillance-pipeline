"""Offline unit tests for Bronze-to-Silver openFDA FAERS data contract validation."""

from __future__ import annotations  # Evaluate modern union type hints lazily

from datetime import date, datetime, timezone  # Fixed dates and timestamps for assertions
from pathlib import Path  # Type hint for pytest's temporary directory fixture

import polars as pl  # Construct sample Bronze DataFrames and verify Silver schemas
import pytest  # Test runner and parametrized rule checks

from src.ingestion import (
    openfda_faers,  # Bronze snapshot writer for offline Bronze-to-Silver roundtrip
)
from src.transforms import validate_faers  # Silver validator, quarantine router, and deduplicator


def _make_bronze_df(rows: list[dict[str, object]] | None = None) -> pl.DataFrame:
    """Build a minimal Bronze-shaped Polars frame with valid defaults."""
    default_rows: list[dict[str, object]] = [
        {"series": "all_events", "time": "20250102", "count": "4464"},
        {"series": "serious_events", "time": "20250102", "count": "2484"},
        {"series": "all_events", "time": "20250101", "count": "1675"},
        {"series": "serious_events", "time": "20250101", "count": "990"},
    ]
    return pl.from_dicts(rows if rows is not None else default_rows, infer_schema_length=None)


def test_validate_faers_batch_pivots_types_and_sorts_by_event_date() -> None:
    silver = validate_faers.validate_faers_batch(
        _make_bronze_df(),
        window_start="2025-01-01",
        window_end="2025-04-01",
    )

    assert silver.columns == list(validate_faers.SILVER_COLUMNS)
    assert silver.schema == {
        "event_date": pl.Date,
        "total_reports": pl.Int64,
        "serious_reports": pl.Int64,
    }
    assert silver["event_date"].to_list() == [date(2025, 1, 1), date(2025, 1, 2)]
    assert silver["total_reports"].to_list() == [1675, 4464]
    assert silver["serious_reports"].to_list() == [990, 2484]


def test_validate_faers_batch_fills_zero_serious_when_all_events_exist() -> None:
    bronze = _make_bronze_df([{"series": "all_events", "time": "20250105", "count": "120"}])
    silver = validate_faers.validate_faers_batch(bronze)
    assert silver.row(0, named=True) == {
        "event_date": date(2025, 1, 5),
        "total_reports": 120,
        "serious_reports": 0,
    }


def test_validate_faers_batch_rejects_missing_column_and_empty_batch() -> None:
    with pytest.raises(ValueError, match="Missing required Bronze columns: count"):
        validate_faers.validate_faers_batch(_make_bronze_df().drop("count"))

    empty = openfda_faers.build_bronze_frame([], window_start="2025-01-01", window_end="2025-04-01")
    with pytest.raises(ValueError, match="Empty Bronze batch"):
        validate_faers.validate_faers_batch(empty)


@pytest.mark.parametrize(
    ("bad_rows", "expected_message"),
    [
        (
            [{"series": "invalid_series", "time": "20250101", "count": "10"}],
            "missing or unsupported series",
        ),
        (
            [{"series": "all_events", "time": "not-a-date", "count": "10"}],
            "invalid or missing event_date",
        ),
        (
            [{"series": "all_events", "time": "20250101", "count": "Suppressed"}],
            "unparseable or missing count",
        ),
        ([{"series": "all_events", "time": "20250101", "count": "-5"}], "negative report count"),
        (
            [{"series": "all_events", "time": "20250101", "count": "12.5"}],
            "non-integer report count",
        ),
        (
            [{"series": "all_events", "time": "20250405", "count": "10"}],
            r"outside requested \[start, end\) window",
        ),
        (
            [
                {"series": "all_events", "time": "20250101", "count": "10"},
                {"series": "all_events", "time": "20250101", "count": "12"},
            ],
            r"duplicate \(series, event_date\) key",
        ),
        (
            [
                {"series": "all_events", "time": "20250101", "count": "100"},
                {"series": "serious_events", "time": "20250101", "count": "150"},
            ],
            "serious_reports exceeds total_reports",
        ),
        (
            [{"series": "serious_events", "time": "20250101", "count": "50"}],
            "missing total_reports for date with serious_reports",
        ),
    ],
)
def test_validate_faers_batch_fails_fast_on_contract_violations(
    bad_rows: list[dict[str, object]],
    expected_message: str,
) -> None:
    with pytest.raises(ValueError, match=expected_message):
        validate_faers.validate_faers_batch(
            _make_bronze_df(bad_rows),
            window_start="2025-01-01",
            window_end="2025-04-01",
        )


def test_partition_valid_and_quarantine_isolates_bad_rows_and_inconsistent_dates() -> None:
    rows = [
        {"series": "all_events", "time": "20250101", "count": "1675"},
        {"series": "serious_events", "time": "20250101", "count": "990"},
        {"series": "all_events", "time": "20250102", "count": "Suppressed"},
        {"series": "all_events", "time": "20250103", "count": "100"},
        {"series": "serious_events", "time": "20250103", "count": "250"},
    ]

    silver, quarantine = validate_faers.partition_valid_and_quarantine(
        _make_bronze_df(rows),
        window_start="2025-01-01",
        window_end="2025-04-01",
    )

    assert silver.height == 1
    assert silver["event_date"].to_list() == [date(2025, 1, 1)]
    assert quarantine.height == 3
    reasons = " | ".join(quarantine["_quarantine_reason"].to_list())
    assert "unparseable or missing count" in reasons
    assert "serious_reports exceeds total_reports" in reasons


def test_resolve_latest_revisions_keeps_newest_snapshot() -> None:
    t1 = datetime(2025, 2, 1, 12, 0, tzinfo=timezone.utc)
    t2 = datetime(2025, 2, 8, 12, 0, tzinfo=timezone.utc)

    snap1 = openfda_faers.build_bronze_frame(
        [
            {"series": "all_events", "time": "20250131", "count": 3000},
            {"series": "serious_events", "time": "20250131", "count": 1500},
        ],
        window_start="2025-01-01",
        window_end="2025-04-01",
        ingested_at=t1,
    )
    snap2 = openfda_faers.build_bronze_frame(
        [
            {"series": "all_events", "time": "20250131", "count": 3250},
            {"series": "serious_events", "time": "20250131", "count": 1625},
        ],
        window_start="2025-01-01",
        window_end="2025-04-01",
        ingested_at=t2,
    )

    deduped = validate_faers.resolve_latest_revisions(pl.concat([snap1, snap2]))
    silver = validate_faers.validate_faers_batch(
        deduped, window_start="2025-01-01", window_end="2025-04-01"
    )
    assert silver.row(0, named=True) == {
        "event_date": date(2025, 1, 31),
        "total_reports": 3250,
        "serious_reports": 1625,
    }


def test_bronze_parquet_snapshot_replays_cleanly_into_silver(tmp_path: Path) -> None:
    raw_rows = [
        {"series": "all_events", "time": "20250331", "count": 3693},
        {"series": "serious_events", "time": "20250331", "count": 2007},
    ]
    path = openfda_faers.save_bronze_snapshot(
        raw_rows,
        window_start="2025-01-01",
        window_end="2025-04-01",
        api_last_updated="2026-10-28",
        bronze_dir=tmp_path,
    )
    assert path is not None

    bronze = pl.read_parquet(path)
    silver = validate_faers.validate_faers_batch(
        bronze,
        window_start=bronze["_window_start"][0],
        window_end=bronze["_window_end"][0],
    )
    assert silver.row(0, named=True) == {
        "event_date": date(2025, 3, 31),
        "total_reports": 3693,
        "serious_reports": 2007,
    }
