"""Offline unit tests for openFDA FAERS configuration, extraction, and Bronze snapshots."""

from __future__ import annotations  # Evaluate modern union type hints lazily

from datetime import date, datetime, timezone  # Fixed timestamps and date bounds for assertions
from pathlib import Path  # Type hint for pytest's temporary directory fixture

import httpx  # Construct mock HTTP responses and transport exceptions
import polars as pl  # Read back Parquet snapshots and assert schemas/values
import pytest  # Test runner, parametrization, and monkeypatch fixtures

from src import config  # Input validation and FAERS defaults under test
from src.ingestion import openfda_faers  # Extractor and Bronze snapshot writer under test


def test_resolve_window_parses_iso_strings_and_rejects_reversed_bounds() -> None:
    start, end = config.resolve_window("2025-01-01", "2025-04-01")
    assert start == date(2025, 1, 1)
    assert end == date(2025, 4, 1)

    with pytest.raises(ValueError, match="strictly before"):
        config.resolve_window("2025-04-01", "2025-04-01")

    with pytest.raises(ValueError, match="strictly before"):
        config.resolve_window("2025-04-02", "2025-04-01")


def test_resolve_series_normalizes_and_rejects_unknown_series() -> None:
    assert config.resolve_series(["SERIOUS_EVENTS", "all_events", "all_events"]) == (
        "serious_events",
        "all_events",
    )
    with pytest.raises(ValueError, match="Unsupported FAERS series"):
        config.resolve_series(["unknown_series"])


def test_build_faers_params_converts_half_open_window_to_inclusive_range() -> None:
    params = openfda_faers.build_faers_params("2025-01-01", "2025-04-01", series="serious_events")
    assert params["search"] == "receivedate:[20250101 TO 20250331] AND serious:1"
    assert params["count"] == "receivedate"


def test_fetch_faers_window_chunks_multi_year_ranges_and_tags_series(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen_searches: list[str] = []

    def fake_get(url: str, params: dict[str, str], timeout: float) -> httpx.Response:
        seen_searches.append(params["search"])
        return httpx.Response(
            200,
            json={
                "meta": {"last_updated": "2026-10-28"},
                "results": [{"time": "20240101", "count": 1200}],
            },
            request=httpx.Request("GET", url, params=params),
        )

    monkeypatch.setattr(httpx, "get", fake_get)

    # 400 days splits into 2 chunks per series (365 days + 35 days)
    rows, meta = openfda_faers.fetch_faers_window(
        start_date="2024-01-01",
        end_date="2025-02-04",
        series_list=("all_events", "serious_events"),
    )

    assert meta["requests_made"] == 4
    assert len(seen_searches) == 4
    assert meta["api_last_updated"] == "2026-10-28"
    assert meta["series_counts"] == {"all_events": 2, "serious_events": 2}
    assert len(rows) == 4


def test_fetch_faers_window_treats_openfda_not_found_as_empty_chunk(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fake_get(url: str, params: dict[str, str], timeout: float) -> httpx.Response:
        return httpx.Response(
            404,
            json={"error": {"code": "NOT_FOUND", "message": "No matches found!"}},
            request=httpx.Request("GET", url, params=params),
        )

    monkeypatch.setattr(httpx, "get", fake_get)

    rows, meta = openfda_faers.fetch_faers_window(
        start_date="2025-01-01",
        end_date="2025-01-05",
        series_list=("all_events",),
    )
    assert rows == []
    assert meta["row_count"] == 0


@pytest.mark.parametrize("failure_mode", [429, 503, "timeout"])
def test_fetch_faers_window_raises_temporary_error_for_retryable_failures(
    monkeypatch: pytest.MonkeyPatch,
    failure_mode: int | str,
) -> None:
    def fake_get(url: str, params: dict[str, str], timeout: float) -> httpx.Response:
        if failure_mode == "timeout":
            raise httpx.ConnectTimeout("simulated timeout")
        return httpx.Response(
            int(failure_mode),
            json={"error": {"message": "temporary upstream error"}},
            request=httpx.Request("GET", url, params=params),
        )

    monkeypatch.setattr(httpx, "get", fake_get)

    with pytest.raises(openfda_faers.TemporarySourceError):
        openfda_faers.fetch_faers_window(
            start_date="2025-01-01",
            end_date="2025-01-10",
            series_list=("all_events",),
        )


def test_fetch_faers_window_raises_permanent_http_error_on_400(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fake_get(url: str, params: dict[str, str], timeout: float) -> httpx.Response:
        return httpx.Response(
            400,
            json={"error": {"code": "BAD_REQUEST", "message": "Invalid search syntax"}},
            request=httpx.Request("GET", url, params=params),
        )

    monkeypatch.setattr(httpx, "get", fake_get)

    with pytest.raises(httpx.HTTPStatusError):
        openfda_faers.fetch_faers_window(
            start_date="2025-01-01",
            end_date="2025-01-10",
            series_list=("all_events",),
        )


def test_save_bronze_snapshot_preserves_raw_strings_and_lineage(tmp_path: Path) -> None:
    sample_rows = [
        {"series": "all_events", "time": "20250101", "count": 1675},
        {"series": "serious_events", "time": "20250101", "count": 990},
    ]
    fixed_ts = datetime(2026, 12, 1, 9, 45, 0, tzinfo=timezone.utc)

    saved_path = openfda_faers.save_bronze_snapshot(
        sample_rows,
        window_start="2025-01-01",
        window_end="2025-04-01",
        api_last_updated="2026-10-28",
        bronze_dir=tmp_path,
        ingested_at=fixed_ts,
    )

    assert saved_path is not None
    assert saved_path.exists()
    assert saved_path.parent.name == "ingest_date=2026-12-01"
    assert not list(tmp_path.rglob("*.tmp"))

    df = pl.read_parquet(saved_path)
    assert df.height == 2
    for col in config.BRONZE_RAW_COLUMNS:
        assert df.schema[col] == pl.String

    assert df.schema["_ingested_at"] == pl.Datetime("us", "UTC")
    assert df.schema["_source"] == pl.String
    assert df.schema["_api_last_updated"] == pl.String
    assert df.schema["_window_start"] == pl.Date
    assert df.schema["_window_end"] == pl.Date
    assert df["_api_last_updated"].to_list() == ["2026-10-28", "2026-10-28"]


def test_save_bronze_snapshot_is_append_only_and_skips_empty(tmp_path: Path) -> None:
    rows = [{"series": "all_events", "time": "20250101", "count": 1675}]
    fixed_ts = datetime(2026, 12, 1, 9, 45, 0, tzinfo=timezone.utc)

    first = openfda_faers.save_bronze_snapshot(
        rows,
        window_start="2025-01-01",
        window_end="2025-04-01",
        bronze_dir=tmp_path,
        ingested_at=fixed_ts,
    )
    second = openfda_faers.save_bronze_snapshot(
        rows,
        window_start="2025-01-01",
        window_end="2025-04-01",
        bronze_dir=tmp_path,
        ingested_at=fixed_ts,
    )
    empty = openfda_faers.save_bronze_snapshot(
        [],
        window_start="2025-01-01",
        window_end="2025-04-01",
        bronze_dir=tmp_path,
        ingested_at=fixed_ts,
    )

    assert first is not None and second is not None and first != second
    assert empty is None
    assert len(list(tmp_path.rglob("*.parquet"))) == 2
