"""Offline unit tests for atomic, idempotent SQLite Silver and Gold persistence."""

from __future__ import annotations  # Evaluate modern union type hints lazily

from datetime import date, timedelta  # Build deterministic daily Silver batches
from pathlib import Path  # Type hint for pytest's temporary directory fixture

import polars as pl  # Build Silver frames and assert stored Gold values
import pytest  # Test runner, monkeypatch, and approx assertions

from src.storage import sqlite_store  # SQLite loader, watermark, and table readers under test


def _make_silver_slice(start: date, counts: list[tuple[int, int]]) -> pl.DataFrame:
    """Create a Silver DataFrame from `(total_reports, serious_reports)` pairs."""
    return pl.DataFrame(
        {
            "event_date": [start + timedelta(days=i) for i in range(len(counts))],
            "total_reports": [total for total, _ in counts],
            "serious_reports": [serious for _, serious in counts],
        }
    )


def test_loading_same_batch_twice_is_idempotent(tmp_path: Path) -> None:
    db = tmp_path / "test.sqlite3"
    silver = _make_silver_slice(date(2025, 1, 1), [(1000, 500), (2000, 1000), (1500, 750)])

    sqlite_store.load_faers_data(silver, db_path=db)
    sqlite_store.load_faers_data(silver, db_path=db)

    assert sqlite_store.row_counts(db) == {
        sqlite_store.SILVER_TABLE: (3, 3),
        sqlite_store.GOLD_TABLE: (3, 3),
    }
    assert sqlite_store.latest_event_date(db) == date(2025, 1, 3)


def test_overlapping_revision_updates_silver_and_recomputes_gold(tmp_path: Path) -> None:
    db = tmp_path / "test.sqlite3"
    initial = _make_silver_slice(date(2025, 1, 1), [(1000, 500), (2000, 1000)])
    revised = _make_silver_slice(date(2025, 1, 2), [(2500, 1500)])

    sqlite_store.load_faers_data(initial, db_path=db)
    sqlite_store.load_faers_data(revised, db_path=db)

    stored_silver = sqlite_store.read_table(sqlite_store.SILVER_TABLE, db_path=db)
    stored_gold = sqlite_store.read_table(sqlite_store.GOLD_TABLE, db_path=db)

    assert stored_silver.height == 2
    assert stored_silver["total_reports"].to_list() == [1000, 2500]
    assert stored_silver["serious_reports"].to_list() == [500, 1500]
    assert stored_gold["serious_event_rate"][1] == pytest.approx(0.6)


def test_incremental_load_rebuilds_gold_using_stored_silver_warmup(tmp_path: Path) -> None:
    db = tmp_path / "test.sqlite3"
    first_week = _make_silver_slice(date(2025, 1, 1), [(100, 50)] * 7)
    day_eight = _make_silver_slice(date(2025, 1, 8), [(170, 85)])

    sqlite_store.load_faers_data(first_week, db_path=db)
    sqlite_store.load_faers_data(day_eight, db_path=db)

    stored_gold = sqlite_store.read_table(sqlite_store.GOLD_TABLE, db_path=db)
    assert stored_gold.height == 8
    # Day 8 7-day average uses Days 2..8: (6 * 100 + 170) / 7 = 110.0
    assert stored_gold["reports_7d_avg"][7] == pytest.approx(110.0)
    assert stored_gold["reports_lag_7d"][7] == 100


def test_failure_during_gold_computation_rolls_back_silver_too(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db = tmp_path / "test.sqlite3"
    silver = _make_silver_slice(date(2025, 1, 1), [(1000, 500), (1200, 600)])

    def boom(_: pl.DataFrame) -> pl.DataFrame:
        raise RuntimeError("simulated gold failure")

    monkeypatch.setattr(sqlite_store, "build_faers_features", boom)

    with pytest.raises(RuntimeError, match="simulated gold failure"):
        sqlite_store.load_faers_data(silver, db_path=db)

    # Transaction rollback leaves both Silver and Gold empty
    assert sqlite_store.row_counts(db) == {
        sqlite_store.SILVER_TABLE: (0, 0),
        sqlite_store.GOLD_TABLE: (0, 0),
    }
    assert sqlite_store.latest_event_date(db) is None
