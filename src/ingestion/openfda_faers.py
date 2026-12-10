"""openFDA FAERS (`drug/event.json`) daily extraction and immutable Bronze Parquet storage.

Pure Python + Polars functions with no orchestrator dependencies. Daily adverse
event counts are fetched over half-open `[start_date, end_date)` windows,
preserved untouched as strings alongside lineage metadata, and written
atomically into Hive-partitioned Parquet snapshots.
"""

from __future__ import annotations  # Evaluate modern union type hints lazily

from collections.abc import Sequence  # Type hint for ordered series collections
from datetime import date, datetime, timedelta, timezone  # Window math and UTC timestamps
from pathlib import Path  # Cross-platform filesystem path handling
from typing import Any  # Type hint for raw JSON payload dictionaries
from uuid import uuid4  # Generate collision-free filenames for append-only snapshots

import httpx  # HTTP client for openFDA REST API requests
import polars as pl  # Fast DataFrame construction and Parquet serialization

from src.config import (  # Shared settings, series filters, and input validators
    BRONZE_RAW_COLUMNS,
    DEFAULT_END_DATE,
    DEFAULT_SERIES,
    DEFAULT_START_DATE,
    FAERS_SOURCE_NAME,
    OPENFDA_FAERS_URL,
    SERIES_FILTERS,
    bronze_directory,
    openfda_api_key,
    resolve_series,
    resolve_window,
)

# openFDA `count=` returns up to 1,000 daily buckets per call; chunking by 365 days prevents truncation
_MAX_DAYS_PER_REQUEST = 365


class TemporarySourceError(RuntimeError):
    """Transient network, rate-limit (429), or upstream server (5xx) error safe to retry."""


def _date_chunks(
    start: date, end: date, max_days: int = _MAX_DAYS_PER_REQUEST
) -> list[tuple[date, date]]:
    """Split a half-open [start, end) window into bounded sub-windows."""
    chunks: list[tuple[date, date]] = []
    cursor = start
    while cursor < end:
        chunk_end = min(cursor + timedelta(days=max_days), end)
        chunks.append((cursor, chunk_end))
        cursor = chunk_end
    return chunks


def build_faers_params(
    start_date: str | date,
    end_date: str | date,
    series: str = "all_events",
) -> dict[str, str]:
    """Build openFDA query parameters for one daily series over [start_date, end_date)."""
    start, end = resolve_window(start_date, end_date)
    (series_name,) = resolve_series([series])

    # openFDA date ranges are inclusive on both ends; subtract 1 day from exclusive end_date
    inclusive_end = end - timedelta(days=1)
    search_clause = (
        f"receivedate:[{start.strftime('%Y%m%d')} TO {inclusive_end.strftime('%Y%m%d')}]"
    )
    extra_filter = SERIES_FILTERS[series_name]
    if extra_filter:
        search_clause = f"{search_clause} AND {extra_filter}"

    params: dict[str, str] = {
        "search": search_clause,
        "count": "receivedate",
    }
    api_key = openfda_api_key()
    if api_key:
        params["api_key"] = api_key
    return params


def _is_openfda_not_found(response: httpx.Response) -> bool:
    """Return True when openFDA answers HTTP 404 solely because a window has zero matching events."""
    if response.status_code != 404:
        return False
    try:
        body = response.json()
    except ValueError:
        return False
    return isinstance(body, dict) and body.get("error", {}).get("code") == "NOT_FOUND"


def fetch_faers_window(
    start_date: str | date = DEFAULT_START_DATE,
    end_date: str | date = DEFAULT_END_DATE,
    series_list: Sequence[str] | None = DEFAULT_SERIES,
    timeout: float = 30.0,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Fetch raw daily FAERS count rows for one or more series over [start_date, end_date).

    Raises:
        TemporarySourceError: Network/transport error, HTTP 429, or HTTP 5xx response.
        httpx.HTTPStatusError: Permanent HTTP 4xx client error (e.g., 400, 403).
        ValueError: Invalid date window, series name, or unexpected JSON structure.
    """
    start, end = resolve_window(start_date, end_date)
    resolved_series = resolve_series(series_list)
    chunks = _date_chunks(start, end)

    all_rows: list[dict[str, Any]] = []
    series_counts: dict[str, int] = {name: 0 for name in resolved_series}
    api_last_updated: str | None = None
    requests_made = 0
    last_status = 200

    for series_name in resolved_series:
        for chunk_start, chunk_end in chunks:
            params = build_faers_params(chunk_start, chunk_end, series=series_name)
            try:
                response = httpx.get(OPENFDA_FAERS_URL, params=params, timeout=timeout)
            except httpx.TransportError as exc:
                raise TemporarySourceError(
                    f"Could not reach openFDA FAERS endpoint ({OPENFDA_FAERS_URL}): {exc}"
                ) from exc

            requests_made += 1
            if response.status_code == 429 or response.status_code >= 500:
                raise TemporarySourceError(
                    f"openFDA FAERS endpoint returned temporary HTTP {response.status_code}."
                )
            if _is_openfda_not_found(response):
                last_status = response.status_code
                continue

            response.raise_for_status()
            last_status = response.status_code
            payload = response.json()
            if not isinstance(payload, dict) or not isinstance(payload.get("results"), list):
                raise ValueError(
                    "Unexpected openFDA FAERS response shape; expected dict with 'results' list."
                )

            meta_updated = payload.get("meta", {}).get("last_updated")
            if isinstance(meta_updated, str):
                api_last_updated = meta_updated

            for item in payload["results"]:
                all_rows.append({"series": series_name, **item})
                series_counts[series_name] += 1

    request_meta = {
        "endpoint": OPENFDA_FAERS_URL,
        "status_code": last_status,
        "series": list(resolved_series),
        "series_counts": series_counts,
        "window_start": start.isoformat(),
        "window_end": end.isoformat(),
        "requests_made": requests_made,
        "api_last_updated": api_last_updated,
        "row_count": len(all_rows),
    }
    return all_rows, request_meta


def build_bronze_frame(
    rows: list[dict[str, Any]],
    *,
    window_start: str | date,
    window_end: str | date,
    api_last_updated: str | None = None,
    ingested_at: datetime | None = None,
    source: str = FAERS_SOURCE_NAME,
    expected_columns: tuple[str, ...] = BRONZE_RAW_COLUMNS,
) -> pl.DataFrame:
    """Convert raw openFDA FAERS count rows into a Bronze Polars DataFrame with lineage metadata.

    All source fields are preserved untouched as `pl.String` alongside five
    typed lineage columns (`_ingested_at`, `_source`, `_api_last_updated`,
    `_window_start`, `_window_end`).
    """
    start, end = resolve_window(window_start, window_end)
    timestamp = (ingested_at or datetime.now(timezone.utc)).astimezone(timezone.utc)

    lineage_schema: dict[str, pl.DataType] = {
        "_ingested_at": pl.Datetime("us", "UTC"),
        "_source": pl.String,
        "_api_last_updated": pl.String,
        "_window_start": pl.Date,
        "_window_end": pl.Date,
    }

    if not rows:
        empty_schema: dict[str, pl.DataType] = {
            **{col: pl.String for col in expected_columns},
            **lineage_schema,
        }
        return pl.DataFrame(schema=empty_schema)

    raw_df = pl.from_dicts(rows, infer_schema_length=None)
    source_cols = list(raw_df.columns)
    missing_expected = [
        pl.lit(None, dtype=pl.String).alias(col)
        for col in expected_columns
        if col not in raw_df.columns
    ]

    return (
        raw_df.cast({col: pl.String for col in source_cols})
        .with_columns(missing_expected)
        .with_columns(
            pl.lit(timestamp).cast(pl.Datetime("us", "UTC")).alias("_ingested_at"),
            pl.lit(source).alias("_source"),
            pl.lit(api_last_updated, dtype=pl.String).alias("_api_last_updated"),
            pl.lit(start).cast(pl.Date).alias("_window_start"),
            pl.lit(end).cast(pl.Date).alias("_window_end"),
        )
    )


def save_bronze_snapshot(
    rows: list[dict[str, Any]],
    *,
    window_start: str | date,
    window_end: str | date,
    api_last_updated: str | None = None,
    bronze_dir: Path | str | None = None,
    source: str = FAERS_SOURCE_NAME,
    ingested_at: datetime | None = None,
) -> Path | None:
    """Atomically write an append-only Bronze Parquet snapshot partitioned by ingest_date.

    Returns:
        Path to the written Parquet snapshot, or None when `rows` is empty.
    """
    start, end = resolve_window(window_start, window_end)
    if not rows:
        return None

    timestamp = (ingested_at or datetime.now(timezone.utc)).astimezone(timezone.utc)
    bronze_df = build_bronze_frame(
        rows,
        window_start=start,
        window_end=end,
        api_last_updated=api_last_updated,
        ingested_at=timestamp,
        source=source,
    )

    root = Path(bronze_dir) if bronze_dir is not None else bronze_directory()
    partition = root / f"ingest_date={timestamp.date().isoformat()}"
    partition.mkdir(parents=True, exist_ok=True)
    target_path = partition / f"{source}-{uuid4().hex}.parquet"
    temporary_path = target_path.with_suffix(".tmp")

    try:
        bronze_df.write_parquet(temporary_path, compression="zstd")
        temporary_path.replace(target_path)
    finally:
        temporary_path.unlink(missing_ok=True)

    return target_path


if __name__ == "__main__":
    raw_rows, meta = fetch_faers_window()
    written_path = save_bronze_snapshot(
        raw_rows,
        window_start=meta["window_start"],
        window_end=meta["window_end"],
        api_last_updated=meta["api_last_updated"],
    )
    print(f"Fetched rows     : {meta['row_count']} {meta['series_counts']}")
    print(f"Window           : [{meta['window_start']}, {meta['window_end']})")
    print(f"API last_updated : {meta['api_last_updated']}")
    if written_path is None:
        print("Bronze snapshot  : skipped (empty payload)")
    else:
        saved = pl.read_parquet(written_path)
        print(f"Bronze snapshot  : {written_path}")
        print(f"Snapshot shape   : {saved.height} rows x {saved.width} columns")
        print(
            "Lineage columns  :",
            {
                col: str(saved.schema[col])
                for col in (
                    "_ingested_at",
                    "_source",
                    "_api_last_updated",
                    "_window_start",
                    "_window_end",
                )
            },
        )
