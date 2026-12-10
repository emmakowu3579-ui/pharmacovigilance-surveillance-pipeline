"""Read-only inspection utilities for openFDA FAERS daily pharmacovigilance counts.

Pure Python + Polars functions (zero orchestrator imports, zero writes to `data/`)
for auditing raw openFDA JSON payloads, date coverage, Polars inferred types,
and series completeness before writing Bronze snapshots.
"""

from __future__ import annotations  # Evaluate modern union type hints lazily

from typing import Any  # Type hint for raw JSON payload dictionaries

import polars as pl  # Fast DataFrame schema inspection and tabular previews

from src.ingestion.openfda_faers import (  # Shared query builder and raw API fetcher
    fetch_faers_window,
)


def inspect_raw_payload(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Audit raw openFDA FAERS JSON rows and inspect Polars schema inference."""
    row_count = len(rows)
    if row_count == 0:
        return {
            "row_count": 0,
            "all_columns_sorted": [],
            "series_observed": [],
            "min_time": None,
            "max_time": None,
            "unique_key_count": 0,
            "has_duplicate_keys": False,
            "polars_schema": {},
            "null_counts": {},
            "dataframe": pl.DataFrame(),
        }

    all_keys = sorted({key for row in rows for key in row.keys()})
    df = pl.from_dicts(rows, infer_schema_length=None)
    keys = [(row.get("series"), row.get("time")) for row in rows]
    unique_key_count = len(set(keys))
    times = sorted(str(row.get("time")) for row in rows if row.get("time") is not None)

    return {
        "row_count": row_count,
        "all_columns_sorted": all_keys,
        "series_observed": sorted({str(row.get("series")) for row in rows}),
        "min_time": times[0] if times else None,
        "max_time": times[-1] if times else None,
        "unique_key_count": unique_key_count,
        "has_duplicate_keys": unique_key_count != row_count,
        "polars_schema": {col: str(dtype) for col, dtype in df.schema.items()},
        "null_counts": {col: int(df[col].null_count()) for col in df.columns},
        "dataframe": df,
    }


def print_inspection_report(
    summary: dict[str, Any],
    request_meta: dict[str, Any],
) -> None:
    """Print a concise, human-readable openFDA FAERS inspection report to stdout."""
    print("=" * 74)
    print("OPENFDA FAERS DAILY PHARMACOVIGILANCE INSPECTION REPORT")
    print("=" * 74)
    print(f"Endpoint         : {request_meta['endpoint']}")
    print(
        f"Status           : HTTP {request_meta['status_code']} (requests={request_meta['requests_made']})"
    )
    print(f"API last_updated : {request_meta['api_last_updated']}")
    print(f"Window           : [{request_meta['window_start']}, {request_meta['window_end']})")
    print(f"Series counts    : {request_meta['series_counts']}")
    print(
        f"Total rows       : {summary['row_count']} (duplicate_keys={summary['has_duplicate_keys']})"
    )
    print(f"Observed dates   : {summary['min_time']} -> {summary['max_time']}")
    print(f"Polars schema    : {summary['polars_schema']}")
    print(f"Null counts      : {summary['null_counts']}")
    print()

    df: pl.DataFrame = summary["dataframe"]
    if df.height > 0:
        print("--- Sample Raw Rows (First 4 per Series) ---")
        with pl.Config(tbl_rows=10, tbl_cols=10, tbl_width_chars=120):
            print(df.sort(["series", "time"]).group_by("series", maintain_order=True).head(4))


if __name__ == "__main__":
    raw_rows, meta = fetch_faers_window()
    report = inspect_raw_payload(raw_rows)
    print_inspection_report(report, meta)
