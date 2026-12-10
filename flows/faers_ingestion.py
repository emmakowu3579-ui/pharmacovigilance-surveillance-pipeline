"""Lean Prefect orchestration flow for openFDA FAERS daily pharmacovigilance ingestion.

Designed for minimal Prefect overhead (at most four coarse-grained tasks per
flow run, `persist_result=False`, `cache_policy=NO_CACHE`, and selective
retries on `TemporarySourceError` only). All business logic remains in pure
Python/Polars modules under `src/`.
"""

from __future__ import annotations  # Evaluate modern union type hints lazily

from datetime import date, datetime, timedelta, timezone  # Watermark window math and UTC dates
from pathlib import Path  # Type hint for optional Bronze and SQLite path overrides
from typing import Any  # Type hint for raw API payload dicts and request metadata

import polars as pl  # Type hint for validated Silver DataFrames
from prefect import flow, get_run_logger, task  # Prefect workflow and task decorators
from prefect.cache_policies import NO_CACHE  # Disable per-task result caching overhead

from src import config  # Shared window defaults, overlap days, and local paths
from src.ingestion import openfda_faers  # Pure extractor, Bronze writer, and TemporarySourceError
from src.storage import sqlite_store  # Atomic SQLite Silver + Gold loader and watermark reader
from src.transforms import validate_faers  # Pure Silver contract validator


def retry_transient(_task: Any, _task_run: Any, state: Any) -> bool:
    """Retry only transient network/429/5xx failures; fail permanent errors immediately."""
    result = state.result(raise_on_failure=False)
    return isinstance(result, openfda_faers.TemporarySourceError)


@task(
    retries=2,
    retry_delay_seconds=[2, 5],
    retry_condition_fn=retry_transient,
    cache_policy=NO_CACHE,
)
def fetch_faers(
    start_date: date,
    end_date: date,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Fetch raw openFDA FAERS count rows for all configured series in [start_date, end_date)."""
    logger = get_run_logger()
    rows, meta = openfda_faers.fetch_faers_window(
        start_date=start_date,
        end_date=end_date,
        series_list=config.DEFAULT_SERIES,
    )
    logger.info(
        "Fetched %d FAERS rows %s for [%s, %s) (api_last_updated=%s).",
        meta["row_count"],
        meta["series_counts"],
        meta["window_start"],
        meta["window_end"],
        meta["api_last_updated"],
    )
    return rows, meta


@task(cache_policy=NO_CACHE)
def save_bronze(
    rows: list[dict[str, Any]],
    meta: dict[str, Any],
    bronze_dir: Path | None = None,
) -> Path | None:
    """Persist an append-only Bronze Parquet snapshot with lineage metadata."""
    path = openfda_faers.save_bronze_snapshot(
        rows,
        window_start=meta["window_start"],
        window_end=meta["window_end"],
        api_last_updated=meta["api_last_updated"],
        bronze_dir=bronze_dir,
    )
    if path is not None:
        get_run_logger().info("Saved Bronze snapshot: %s", path)
    return path


@task(cache_policy=NO_CACHE)
def validate_silver(
    rows: list[dict[str, Any]],
    meta: dict[str, Any],
) -> pl.DataFrame:
    """Convert raw rows into a Bronze-shaped frame and enforce the fail-fast Silver contract."""
    bronze_df = openfda_faers.build_bronze_frame(
        rows,
        window_start=meta["window_start"],
        window_end=meta["window_end"],
        api_last_updated=meta["api_last_updated"],
    )
    silver = validate_faers.validate_faers_batch(
        bronze_df,
        window_start=meta["window_start"],
        window_end=meta["window_end"],
    )
    get_run_logger().info(
        "Validated %d Silver daily rows (%s -> %s).",
        silver.height,
        silver["event_date"].min(),
        silver["event_date"].max(),
    )
    return silver


@task(cache_policy=NO_CACHE)
def store_silver_and_gold(
    silver: pl.DataFrame,
    db_path: Path | None = None,
) -> tuple[int, int]:
    """Atomically upsert Silver and rebuild Gold from full stored Silver history in SQLite."""
    target_db = db_path or config.sqlite_db_path()
    silver_count, gold_count = sqlite_store.load_faers_data(silver, db_path=target_db)
    get_run_logger().info(
        "Committed %d Silver and %d Gold upserts to SQLite (%s).",
        silver_count,
        gold_count,
        target_db,
    )
    return silver_count, gold_count


def resolve_flow_window(
    *,
    start_date: date | None,
    end_date: date | None,
    incremental: bool,
    db_path: Path | None,
) -> tuple[date, date]:
    """Compute the [start_date, end_date) window for bounded, backfill, or incremental catch-up runs."""
    if not incremental:
        return config.resolve_window(start_date, end_date)

    if start_date is not None:
        raise ValueError("Do not pass start_date with incremental catch-up; use backfill instead.")

    end = end_date or datetime.now(timezone.utc).date()
    latest = sqlite_store.latest_event_date(db_path=db_path)
    if latest is None:
        start = end - timedelta(days=config.INITIAL_DAYS)
    else:
        if latest >= end:
            raise ValueError(
                f"Watermark {latest.isoformat()} already reaches exclusive end_date {end.isoformat()}."
            )
        start = latest - timedelta(days=config.OVERLAP_DAYS - 1)
    return config.resolve_window(start, end)


@flow(name="faers-daily-ingestion", persist_result=False)
def ingest_faers(
    start_date: date | None = None,
    end_date: date | None = None,
    incremental: bool = False,
    write_bronze: bool = True,
    skip_db: bool = False,
    bronze_dir: Path | None = None,
    db_path: Path | None = None,
) -> dict[str, Any]:
    """Orchestrate openFDA FAERS extraction, Bronze archival, Silver validation, and SQLite load.

    Args:
        start_date: Inclusive start date for bounded/backfill runs.
        end_date: Exclusive end date (defaults to today UTC when `incremental=True`).
        incremental: Compute `start_date` from the SQLite watermark minus `OVERLAP_DAYS`.
        write_bronze: Save an append-only Parquet snapshot under `data/bronze/`.
        skip_db: Validate without writing to SQLite.
        bronze_dir: Optional override for Bronze root directory (useful in tests).
        db_path: Optional override for SQLite database path (useful in tests).

    Returns:
        Summary dictionary with window bounds, row counts, Bronze path, and DB upsert counts.
    """
    if skip_db and incremental:
        raise ValueError("Incremental catch-up requires SQLite persistence (cannot use --skip-db).")

    logger = get_run_logger()
    start, end = resolve_flow_window(
        start_date=start_date,
        end_date=end_date,
        incremental=incremental,
        db_path=db_path,
    )
    logger.info(
        "Starting FAERS ingestion (%s) for [%s, %s).",
        "incremental catch-up" if incremental else "bounded/backfill",
        start.isoformat(),
        end.isoformat(),
    )

    rows, meta = fetch_faers(start, end)
    if not rows:
        logger.warning(
            "No FAERS records returned for [%s, %s); skipping Bronze/Silver/Gold.", start, end
        )
        return {
            "window_start": start.isoformat(),
            "window_end": end.isoformat(),
            "raw_rows": 0,
            "bronze_path": None,
            "silver_rows": 0,
            "loaded": None,
        }

    bronze_path = save_bronze(rows, meta, bronze_dir=bronze_dir) if write_bronze else None
    silver = validate_silver(rows, meta)
    loaded = None if skip_db else store_silver_and_gold(silver, db_path=db_path)

    return {
        "window_start": start.isoformat(),
        "window_end": end.isoformat(),
        "raw_rows": len(rows),
        "bronze_path": str(bronze_path) if bronze_path is not None else None,
        "silver_rows": silver.height,
        "loaded": loaded,
    }
