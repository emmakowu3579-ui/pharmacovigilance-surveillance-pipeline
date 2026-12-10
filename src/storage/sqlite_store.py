"""Atomic, idempotent SQLite persistence for openFDA FAERS Silver and Gold tables.

Uses Python's built-in `sqlite3` library (no external database server required)
with explicit primary keys, parameterized `ON CONFLICT DO UPDATE` upserts, and
single-transaction commits that keep Silver (`faers_daily_reports`) and Gold
(`faers_daily_features`) strictly synchronized.
"""

from __future__ import annotations  # Evaluate modern union type hints lazily

import sqlite3  # Python standard-library embedded SQL database engine
from collections.abc import Iterator  # Type hint for the database context manager
from contextlib import closing, contextmanager  # Deterministic connection and transaction cleanup
from datetime import date  # Convert between SQLite ISO strings and Python date objects
from pathlib import Path  # Resolve local SQLite database file paths

import polars as pl  # Construct typed DataFrames from SQLite query results

from src.config import sqlite_db_path  # Default local SQLite path from config / .env
from src.features.faers_features import (  # Gold feature builder and canonical column schema
    GOLD_COLUMNS,
    GOLD_SCHEMA,
    build_faers_features,
)
from src.transforms.validate_faers import (  # Silver column order and Bronze replay helpers
    SILVER_COLUMNS,
    latest_bronze_snapshot,
    validate_faers_batch,
)

# Serialize Python `date` objects cleanly as ISO YYYY-MM-DD text in SQLite
sqlite3.register_adapter(date, date.isoformat)

SILVER_TABLE = "faers_daily_reports"
GOLD_TABLE = "faers_daily_features"
ALLOWED_TABLES = (SILVER_TABLE, GOLD_TABLE)

SCHEMA_SQL = f"""
CREATE TABLE IF NOT EXISTS {SILVER_TABLE} (
    event_date DATE PRIMARY KEY,
    total_reports INTEGER NOT NULL CHECK (total_reports >= 0),
    serious_reports INTEGER NOT NULL CHECK (
        serious_reports >= 0 AND serious_reports <= total_reports
    ),
    loaded_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS {GOLD_TABLE} (
    event_date DATE PRIMARY KEY REFERENCES {SILVER_TABLE} (event_date),
    serious_event_rate DOUBLE PRECISION,
    reports_7d_avg DOUBLE PRECISION,
    reports_28d_avg DOUBLE PRECISION,
    ratio_to_7d_avg DOUBLE PRECISION,
    reports_lag_1d INTEGER,
    reports_lag_7d INTEGER,
    weekday_sin DOUBLE PRECISION NOT NULL,
    weekday_cos DOUBLE PRECISION NOT NULL,
    computed_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
);
"""

UPSERT_SILVER_SQL = f"""
INSERT INTO {SILVER_TABLE} (event_date, total_reports, serious_reports)
VALUES (?, ?, ?)
ON CONFLICT (event_date) DO UPDATE SET
    total_reports = excluded.total_reports,
    serious_reports = excluded.serious_reports,
    loaded_at = CURRENT_TIMESTAMP
"""

UPSERT_GOLD_SQL = f"""
INSERT INTO {GOLD_TABLE} (
    event_date,
    serious_event_rate,
    reports_7d_avg,
    reports_28d_avg,
    ratio_to_7d_avg,
    reports_lag_1d,
    reports_lag_7d,
    weekday_sin,
    weekday_cos
)
VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
ON CONFLICT (event_date) DO UPDATE SET
    serious_event_rate = excluded.serious_event_rate,
    reports_7d_avg = excluded.reports_7d_avg,
    reports_28d_avg = excluded.reports_28d_avg,
    ratio_to_7d_avg = excluded.ratio_to_7d_avg,
    reports_lag_1d = excluded.reports_lag_1d,
    reports_lag_7d = excluded.reports_lag_7d,
    weekday_sin = excluded.weekday_sin,
    weekday_cos = excluded.weekday_cos,
    computed_at = CURRENT_TIMESTAMP
"""


def _resolve_db_path(db_path: Path | str | None) -> Path:
    return Path(db_path) if db_path is not None else sqlite_db_path()


@contextmanager
def open_database(db_path: Path | str | None = None) -> Iterator[sqlite3.Cursor]:
    """Open SQLite, ensure schema exists, and wrap work in one atomic transaction."""
    path = _resolve_db_path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path, timeout=10.0)) as conn:
        conn.execute("PRAGMA foreign_keys = ON")
        conn.executescript(SCHEMA_SQL)
        # `with conn:` commits on normal exit and rolls back automatically on any exception
        with conn:
            yield conn.cursor()


def load_faers_data(
    silver: pl.DataFrame,
    db_path: Path | str | None = None,
) -> tuple[int, int]:
    """Upsert Silver rows, rebuild Gold from full stored Silver history, and commit together.

    Returns:
        Tuple of `(silver_rows_upserted, gold_rows_upserted)`.
    """
    if silver.is_empty():
        return 0, 0

    silver_rows = silver.select(*SILVER_COLUMNS).rows()

    with open_database(db_path) as cursor:
        cursor.executemany(UPSERT_SILVER_SQL, silver_rows)

        # Read full Silver history so rolling windows and lags have warm-up context
        cursor.execute(
            f"SELECT event_date, total_reports, serious_reports "
            f"FROM {SILVER_TABLE} ORDER BY event_date ASC"
        )
        history_rows = cursor.fetchall()
        full_silver = pl.DataFrame(
            history_rows,
            schema={
                "event_date": pl.String,
                "total_reports": pl.Int64,
                "serious_reports": pl.Int64,
            },
            orient="row",
        ).with_columns(pl.col("event_date").str.to_date("%Y-%m-%d"))

        gold = build_faers_features(full_silver)
        cursor.executemany(UPSERT_GOLD_SQL, gold.select(*GOLD_COLUMNS).rows())

    return len(silver_rows), gold.height


def latest_event_date(db_path: Path | str | None = None) -> date | None:
    """Return the newest committed `event_date` in Silver (the pipeline watermark)."""
    with open_database(db_path) as cursor:
        cursor.execute(f"SELECT MAX(event_date) FROM {SILVER_TABLE}")
        (latest,) = cursor.fetchone()
    return date.fromisoformat(str(latest)) if latest is not None else None


def row_counts(db_path: Path | str | None = None) -> dict[str, tuple[int, int]]:
    """Return `{table_name: (total_rows, distinct_event_dates)}` for Silver and Gold."""
    counts: dict[str, tuple[int, int]] = {}
    with open_database(db_path) as cursor:
        for table in ALLOWED_TABLES:
            cursor.execute(f"SELECT COUNT(*), COUNT(DISTINCT event_date) FROM {table}")
            total, distinct = cursor.fetchone()
            counts[table] = (int(total), int(distinct))
    return counts


def read_table(table_name: str, db_path: Path | str | None = None) -> pl.DataFrame:
    """Read an allowlisted Silver or Gold table from SQLite into a typed Polars DataFrame."""
    if table_name not in ALLOWED_TABLES:
        raise ValueError(f"Unsupported table '{table_name}'. Expected one of: {ALLOWED_TABLES}.")

    columns = SILVER_COLUMNS if table_name == SILVER_TABLE else GOLD_COLUMNS
    with open_database(db_path) as cursor:
        cursor.execute(f"SELECT {', '.join(columns)} FROM {table_name} ORDER BY event_date ASC")
        rows = cursor.fetchall()

    if table_name == SILVER_TABLE:
        schema = {"event_date": pl.Date, "total_reports": pl.Int64, "serious_reports": pl.Int64}
    else:
        schema = GOLD_SCHEMA

    if not rows:
        return pl.DataFrame(schema=schema)

    raw_schema = {**schema, "event_date": pl.String}
    return pl.DataFrame(rows, schema=raw_schema, orient="row").with_columns(
        pl.col("event_date").str.to_date("%Y-%m-%d")
    )


if __name__ == "__main__":
    snapshot_path = latest_bronze_snapshot()
    bronze = pl.read_parquet(snapshot_path)
    win_start = bronze["_window_start"][0] if "_window_start" in bronze.columns else None
    win_end = bronze["_window_end"][0] if "_window_end" in bronze.columns else None
    silver = validate_faers_batch(bronze, window_start=win_start, window_end=win_end)

    db = sqlite_db_path()
    first_load = load_faers_data(silver, db_path=db)
    second_load = load_faers_data(silver, db_path=db)

    print(f"SQLite database : {db}")
    print(f"First load      : {first_load[0]} Silver upserts, {first_load[1]} Gold upserts")
    print(f"Second load     : {second_load[0]} Silver upserts, {second_load[1]} Gold upserts")
    print(f"Row counts      : {row_counts(db)}")
    print(f"Watermark       : {latest_event_date(db)}")
    print()
    gold_df = read_table(GOLD_TABLE, db_path=db)
    with pl.Config(tbl_rows=10, tbl_cols=10, tbl_width_chars=140):
        print(gold_df.tail(5))
