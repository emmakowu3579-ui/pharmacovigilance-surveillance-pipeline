"""Offline unit tests for the lean Prefect flow and CLI commands."""

from __future__ import annotations  # Evaluate modern union type hints lazily

import os  # Keep Prefect test home inside the workspace
from datetime import date, timedelta  # Build deterministic daily mock payloads
from pathlib import Path  # Type hint for pytest temporary directories
from typing import Any  # Type hint for mock payload dictionaries

# Isolate Prefect local state inside the gitignored workspace `.prefect` directory
os.environ.setdefault("PREFECT_HOME", str(Path(".prefect").resolve()))

import pytest  # Test runner, monkeypatch, and capsys fixtures
from prefect.testing.utilities import prefect_test_harness  # Isolated ephemeral Prefect backend

from flows import faers_ingestion  # Prefect flow and tasks under test
from src import cli, config  # CLI entrypoint and configuration helpers
from src.ingestion import openfda_faers  # Module monkeypatched to avoid live network calls
from src.storage import sqlite_store  # SQLite verification helpers


@pytest.fixture(scope="module")
def prefect_harness():
    """Run Prefect flow tests against an isolated temporary local Prefect server."""
    with prefect_test_harness(server_startup_timeout=60):
        yield


def _fake_payload(start: date, end: date) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Build deterministic valid openFDA FAERS raw rows for [start, end)."""
    rows: list[dict[str, Any]] = []
    days = (end - start).days
    for offset in range(days):
        day_str = (start + timedelta(days=offset)).strftime("%Y%m%d")
        rows.append({"series": "all_events", "time": day_str, "count": 1000 + offset})
        rows.append({"series": "serious_events", "time": day_str, "count": 500 + offset})
    meta = {
        "endpoint": config.OPENFDA_FAERS_URL,
        "status_code": 200,
        "series": list(config.DEFAULT_SERIES),
        "series_counts": {"all_events": days, "serious_events": days},
        "window_start": start.isoformat(),
        "window_end": end.isoformat(),
        "requests_made": 2,
        "api_last_updated": "2026-10-28",
        "row_count": len(rows),
    }
    return rows, meta


def test_flow_runs_end_to_end_offline_and_persists_bronze_silver_gold(
    prefect_harness: None,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db = tmp_path / "faers.sqlite3"
    bronze_dir = tmp_path / "bronze"
    monkeypatch.setattr(
        openfda_faers,
        "fetch_faers_window",
        lambda start_date, end_date, **_: _fake_payload(start_date, end_date),
    )

    result = faers_ingestion.ingest_faers(
        start_date=date(2025, 1, 1),
        end_date=date(2025, 1, 8),
        bronze_dir=bronze_dir,
        db_path=db,
    )

    assert result["raw_rows"] == 14
    assert result["silver_rows"] == 7
    assert result["loaded"] == (7, 7)
    assert len(list(bronze_dir.rglob("*.parquet"))) == 1
    assert sqlite_store.row_counts(db) == {
        sqlite_store.SILVER_TABLE: (7, 7),
        sqlite_store.GOLD_TABLE: (7, 7),
    }


def test_flow_retries_temporary_source_error_and_succeeds(
    prefect_harness: None,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[int] = []

    def flaky_fetch(
        start_date: date, end_date: date, **_: Any
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        calls.append(1)
        if len(calls) == 1:
            raise openfda_faers.TemporarySourceError("simulated 503 outage")
        return _fake_payload(start_date, end_date)

    monkeypatch.setattr(openfda_faers, "fetch_faers_window", flaky_fetch)
    monkeypatch.setattr(
        faers_ingestion,
        "fetch_faers",
        faers_ingestion.fetch_faers.with_options(retry_delay_seconds=0),
    )

    result = faers_ingestion.ingest_faers(
        start_date=date(2025, 1, 1),
        end_date=date(2025, 1, 4),
        write_bronze=False,
        db_path=tmp_path / "retry.sqlite3",
    )

    assert len(calls) == 2
    assert result["silver_rows"] == 3


def test_flow_catch_up_uses_watermark_and_overlap_window(
    prefect_harness: None,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db = tmp_path / "catchup.sqlite3"
    seen_windows: list[tuple[date, date]] = []

    def tracking_fetch(
        start_date: date, end_date: date, **_: Any
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        seen_windows.append((start_date, end_date))
        return _fake_payload(start_date, end_date)

    monkeypatch.setattr(openfda_faers, "fetch_faers_window", tracking_fetch)

    # First bounded load populates 2025-01-01 .. 2025-01-20 (watermark = 2025-01-20)
    faers_ingestion.ingest_faers(
        start_date=date(2025, 1, 1),
        end_date=date(2025, 1, 21),
        write_bronze=False,
        db_path=db,
    )
    # Catch-up through 2025-01-26 should step back OVERLAP_DAYS - 1 = 13 days -> 2025-01-07
    faers_ingestion.ingest_faers(
        end_date=date(2025, 1, 26),
        incremental=True,
        write_bronze=False,
        db_path=db,
    )

    assert seen_windows[1] == (date(2025, 1, 7), date(2025, 1, 26))
    assert sqlite_store.row_counts(db) == {
        sqlite_store.SILVER_TABLE: (25, 25),
        sqlite_store.GOLD_TABLE: (25, 25),
    }


def test_cli_counts_runs_without_prefect(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    db = tmp_path / "cli.sqlite3"
    monkeypatch.setenv("SQLITE_DB_PATH", str(db))

    exit_code = cli.main(["counts"])
    captured = capsys.readouterr()

    assert exit_code == 0
    assert "faers_daily_reports" in captured.out
    assert "faers_daily_features" in captured.out
    assert "none (empty)" in captured.out
