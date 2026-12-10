"""Bronze-to-Silver data contract validation for openFDA FAERS daily reports.

Pure Python + Polars functions (zero orchestrator dependencies) that validate
long-format Bronze count records (`series`, `time`, `count`), pivot them into
a clean wide daily Silver table (`event_date`, `total_reports`,
`serious_reports`), enforce biostatistical consistency (`serious_reports <=
total_reports`), and support optional row-level quarantine routing.
"""

from __future__ import annotations  # Evaluate modern union type hints lazily

from datetime import date  # Represent optional half-open [start, end) window bounds
from pathlib import Path  # Locate persisted Bronze Parquet snapshots for replay

import polars as pl  # Fast vectorized validation, pivoting, and deduplication

from src.config import (  # Shared Bronze schema, series names, and window validator
    BRONZE_RAW_COLUMNS,
    SERIES_FILTERS,
    bronze_directory,
    resolve_window,
)

PRIMARY_KEY: tuple[str, ...] = ("event_date",)
SILVER_COLUMNS: tuple[str, ...] = ("event_date", "total_reports", "serious_reports")


def _check_required_columns(raw: pl.DataFrame) -> None:
    """Fail fast when required Bronze columns are missing."""
    missing = sorted(set(BRONZE_RAW_COLUMNS) - set(raw.columns))
    if missing:
        raise ValueError(f"Missing required Bronze columns: {', '.join(missing)}.")


def _parse_event_date(raw: pl.DataFrame) -> pl.Expr:
    """Parse openFDA `time` (`YYYYMMDD` or `YYYY-MM-DD`) into `pl.Date`."""
    dtype = raw.schema["time"]
    col = pl.col("time")
    if dtype == pl.Date:
        return col.alias("event_date")
    if isinstance(dtype, pl.Datetime):
        return col.dt.date().alias("event_date")
    if dtype == pl.String:
        trimmed = col.str.strip_chars()
        return pl.coalesce(
            trimmed.str.to_date("%Y%m%d", strict=False),
            trimmed.str.to_date("%Y-%m-%d", strict=False),
        ).alias("event_date")
    return pl.lit(None, dtype=pl.Date).alias("event_date")


def _build_row_rules(start: date | None, end: date | None) -> dict[str, pl.Expr]:
    """Build row-level validation rules for long-format Bronze records."""
    float_count = pl.col("_float_count")
    int_count = float_count.cast(pl.Int64, strict=False)

    rules: dict[str, pl.Expr] = {
        "missing or unsupported series": (
            pl.col("series").is_null() | ~pl.col("series").is_in(list(SERIES_FILTERS))
        ),
        "invalid or missing event_date": pl.col("event_date").is_null(),
        "unparseable or missing count": (
            pl.col("_raw_count").is_null()
            | float_count.is_null()
            | ~float_count.is_finite()
            | int_count.is_null()
        ),
        "negative report count": (
            float_count.is_not_null() & float_count.is_finite() & (float_count < 0)
        ),
        "non-integer report count": (
            float_count.is_not_null()
            & float_count.is_finite()
            & (float_count >= 0)
            & (float_count != float_count.floor())
        ),
        "duplicate (series, event_date) key": (
            pl.col("series").is_not_null()
            & pl.col("event_date").is_not_null()
            & pl.struct(["series", "event_date"]).is_duplicated()
        ),
    }

    if start is not None and end is not None:
        rules["event_date outside requested [start, end) window"] = pl.col(
            "event_date"
        ).is_not_null() & ~pl.col("event_date").is_between(start, end, closed="left")
    return rules


def _prepare_staged_frame(
    raw: pl.DataFrame,
    *,
    window_start: str | date | None,
    window_end: str | date | None,
) -> tuple[pl.DataFrame, dict[str, pl.Expr]]:
    """Validate structural prerequisites, parse candidate columns, and build row rules."""
    _check_required_columns(raw)

    if (window_start is None) != (window_end is None):
        raise ValueError("Provide both window_start and window_end, or omit both.")
    start, end = (
        resolve_window(window_start, window_end)
        if window_start is not None and window_end is not None
        else (None, None)
    )

    raw_count = pl.col("count").cast(pl.String, strict=False).str.strip_chars().replace("", None)
    staged = raw.with_columns(
        pl.col("series")
        .cast(pl.String, strict=False)
        .str.strip_chars()
        .str.to_lowercase()
        .alias("series"),
        _parse_event_date(raw),
        raw_count.alias("_raw_count"),
        raw_count.cast(pl.Float64, strict=False).alias("_float_count"),
    )
    return staged, _build_row_rules(start, end)


def _pivot_to_wide_silver(valid_staged: pl.DataFrame) -> pl.DataFrame:
    """Pivot validated long rows into one row per `event_date` with total & serious counts."""
    if valid_staged.is_empty():
        return pl.DataFrame(
            schema={
                "event_date": pl.Date,
                "total_reports": pl.Int64,
                "serious_reports": pl.Int64,
            }
        )

    typed = valid_staged.select(
        pl.col("series").cast(pl.String),
        pl.col("event_date").cast(pl.Date),
        pl.col("_float_count").cast(pl.Int64).alias("count"),
    )
    wide = typed.pivot(on="series", index="event_date", values="count")

    if "all_events" not in wide.columns:
        wide = wide.with_columns(pl.lit(None, dtype=pl.Int64).alias("all_events"))
    if "serious_events" not in wide.columns:
        wide = wide.with_columns(pl.lit(None, dtype=pl.Int64).alias("serious_events"))

    # Days with total reports but zero serious reports omit the serious bucket in openFDA
    return wide.select(
        pl.col("event_date").cast(pl.Date),
        pl.col("all_events").cast(pl.Int64).alias("total_reports"),
        pl.when(pl.col("all_events").is_not_null())
        .then(pl.col("serious_events").fill_null(0))
        .otherwise(pl.col("serious_events"))
        .cast(pl.Int64)
        .alias("serious_reports"),
    ).sort("event_date")


def _wide_consistency_rules() -> dict[str, pl.Expr]:
    """Biostatistical consistency rules evaluated on wide daily Silver rows."""
    return {
        "missing total_reports for date with serious_reports": pl.col("total_reports").is_null(),
        "serious_reports exceeds total_reports": (
            pl.col("total_reports").is_not_null()
            & pl.col("serious_reports").is_not_null()
            & (pl.col("serious_reports") > pl.col("total_reports"))
        ),
    }


def resolve_latest_revisions(bronze_df: pl.DataFrame) -> pl.DataFrame:
    """Deduplicate overlapping Bronze snapshots by keeping the newest `_ingested_at` per key."""
    required = {"series", "time", "_ingested_at"}
    missing = sorted(required - set(bronze_df.columns))
    if missing:
        raise ValueError(f"resolve_latest_revisions requires columns: {', '.join(missing)}.")
    if bronze_df.is_empty():
        return bronze_df

    return (
        bronze_df.with_columns(
            pl.col("series")
            .cast(pl.String, strict=False)
            .str.strip_chars()
            .str.to_lowercase()
            .alias("_dedup_series"),
            pl.coalesce(
                _parse_event_date(bronze_df).cast(pl.String),
                pl.col("time").cast(pl.String, strict=False),
            ).alias("_dedup_time"),
        )
        .sort(["_dedup_series", "_dedup_time", "_ingested_at"])
        .unique(subset=["_dedup_series", "_dedup_time"], keep="last", maintain_order=True)
        .drop(["_dedup_series", "_dedup_time"])
    )


def validate_faers_batch(
    raw: pl.DataFrame,
    *,
    window_start: str | date | None = None,
    window_end: str | date | None = None,
) -> pl.DataFrame:
    """Enforce the Silver FAERS data contract with fail-fast semantics.

    Raises:
        ValueError: Required columns are missing, the batch is empty, or any row
            or daily cross-series check fails.
    """
    staged, row_rules = _prepare_staged_frame(raw, window_start=window_start, window_end=window_end)
    if staged.is_empty():
        raise ValueError("Empty Bronze batch: zero rows to validate.")

    for reason, broken_expr in row_rules.items():
        invalid = staged.filter(broken_expr)
        if invalid.height > 0:
            examples = [
                (row["series"], str(row["event_date"] or row["time"]))
                for row in invalid.select("series", "event_date", "time")
                .head(3)
                .iter_rows(named=True)
            ]
            raise ValueError(
                f"Silver contract violation ({reason}) in {invalid.height} row(s). "
                f"Examples: {examples}."
            )

    wide = _pivot_to_wide_silver(staged)
    for reason, broken_expr in _wide_consistency_rules().items():
        invalid = wide.filter(broken_expr)
        if invalid.height > 0:
            examples = [str(d) for d in invalid["event_date"].head(3).to_list()]
            raise ValueError(
                f"Silver contract violation ({reason}) in {invalid.height} date(s). "
                f"Examples: {examples}."
            )

    return wide


def partition_valid_and_quarantine(
    raw: pl.DataFrame,
    *,
    window_start: str | date | None = None,
    window_end: str | date | None = None,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Split a Bronze batch into validated wide Silver rows and annotated quarantine rows."""
    staged, row_rules = _prepare_staged_frame(raw, window_start=window_start, window_end=window_end)
    raw_cols = list(raw.columns)
    if staged.is_empty():
        return (
            _pivot_to_wide_silver(staged),
            raw.with_columns(pl.lit(None, dtype=pl.String).alias("_quarantine_reason")),
        )

    row_reason_tags = [
        pl.when(expr).then(pl.lit(reason)).otherwise(pl.lit(None, dtype=pl.String))
        for reason, expr in row_rules.items()
    ]
    annotated = staged.with_columns(
        pl.concat_list(row_reason_tags)
        .list.drop_nulls()
        .list.join("; ")
        .replace("", None)
        .alias("_quarantine_reason")
    )

    row_bad = annotated.filter(pl.col("_quarantine_reason").is_not_null()).select(
        *raw_cols, "_quarantine_reason"
    )
    row_good = annotated.filter(pl.col("_quarantine_reason").is_null())

    wide_candidates = _pivot_to_wide_silver(row_good)
    wide_reason_tags = [
        pl.when(expr).then(pl.lit(reason)).otherwise(pl.lit(None, dtype=pl.String))
        for reason, expr in _wide_consistency_rules().items()
    ]
    wide_annotated = wide_candidates.with_columns(
        pl.concat_list(wide_reason_tags)
        .list.drop_nulls()
        .list.join("; ")
        .replace("", None)
        .alias("_wide_reason")
    )

    bad_dates = wide_annotated.filter(pl.col("_wide_reason").is_not_null()).select(
        "event_date", pl.col("_wide_reason").alias("_quarantine_reason")
    )
    if bad_dates.height > 0:
        wide_bad = (
            row_good.drop("_quarantine_reason")
            .join(bad_dates, on="event_date", how="inner")
            .select(*raw_cols, "_quarantine_reason")
        )
        quarantine_df = pl.concat([row_bad, wide_bad], how="vertical")
    else:
        quarantine_df = row_bad

    silver_df = (
        wide_annotated.filter(pl.col("_wide_reason").is_null())
        .select(*SILVER_COLUMNS)
        .sort("event_date")
    )
    return silver_df, quarantine_df


def latest_bronze_snapshot(bronze_dir: Path | str | None = None) -> Path:
    """Return the most recently modified Parquet snapshot under `bronze_dir`."""
    root = Path(bronze_dir) if bronze_dir is not None else bronze_directory()
    snapshots = sorted(root.rglob("*.parquet"), key=lambda path: path.stat().st_mtime)
    if not snapshots:
        raise FileNotFoundError(f"No Bronze Parquet snapshots found under {root}.")
    return snapshots[-1]


if __name__ == "__main__":
    snapshot_path = latest_bronze_snapshot()
    bronze = pl.read_parquet(snapshot_path)

    win_start = bronze["_window_start"][0] if "_window_start" in bronze.columns else None
    win_end = bronze["_window_end"][0] if "_window_end" in bronze.columns else None

    silver = validate_faers_batch(bronze, window_start=win_start, window_end=win_end)
    print(f"Replayed Bronze : {snapshot_path}")
    print(f"Silver shape    : {silver.height} rows x {silver.width} columns")
    print(f"Date range      : {silver['event_date'].min()} -> {silver['event_date'].max()}")
    print("Silver schema   :", {col: str(dtype) for col, dtype in silver.schema.items()})
    print("Null counts     :", {col: int(silver[col].null_count()) for col in SILVER_COLUMNS})
    print()
    with pl.Config(tbl_rows=10, tbl_cols=10, tbl_width_chars=120):
        print(silver.head(6))
