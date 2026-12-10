"""Centralized pipeline settings, domain constants, and input validators.

Environment-dependent paths and optional credentials are loaded from `.env`
with safe local defaults. Domain constants (openFDA FAERS endpoint, tracked
pharmacovigilance series, and default surveillance windows) are defined here
as plain Python constants.
"""

from __future__ import annotations  # Evaluate modern union type hints (e.g., str | date) lazily

import os  # Read environment variables for paths and optional API keys
from collections.abc import Sequence  # Type hint for ordered series collections (list, tuple)
from datetime import date  # Represent and validate calendar window boundaries
from pathlib import Path  # Resolve cross-platform local filesystem paths

from dotenv import load_dotenv  # Load local overrides from a gitignored .env file if present

OPENFDA_FAERS_URL = "https://api.fda.gov/drug/event.json"
FAERS_SOURCE_NAME = "openfda_faers"

# openFDA search filters for each tracked daily pharmacovigilance series
SERIES_FILTERS: dict[str, str | None] = {
    "all_events": None,
    "serious_events": "serious:1",
}
DEFAULT_SERIES: tuple[str, ...] = ("all_events", "serious_events")

DEFAULT_START_DATE = date(2025, 1, 1)  # Inclusive lower bound (YYYY-MM-DD)
DEFAULT_END_DATE = date(2025, 4, 1)  # Exclusive upper bound (YYYY-MM-DD; 90 days in Q1 2025)

# Daily cadence defaults for incremental catch-up windows
INITIAL_DAYS = 365
OVERLAP_DAYS = 14

BRONZE_RAW_COLUMNS: tuple[str, ...] = ("series", "time", "count")


def bronze_directory() -> Path:
    """Resolve the local root directory for append-only Bronze Parquet snapshots."""
    load_dotenv(".env")
    return Path(os.getenv("BRONZE_DIR") or "data/bronze").expanduser()


def sqlite_db_path() -> Path:
    """Resolve the local SQLite database path for Silver and Gold tables."""
    load_dotenv(".env")
    return Path(os.getenv("SQLITE_DB_PATH") or "data/faers_surveillance.sqlite3").expanduser()


def openfda_api_key() -> str | None:
    """Return the optional openFDA API key from the environment."""
    load_dotenv(".env")
    key = os.getenv("OPENFDA_API_KEY", "").strip()
    return key or None


def resolve_series(series: Sequence[str] | None = None) -> tuple[str, ...]:
    """Validate, deduplicate, and preserve canonical ordering of requested FAERS series."""
    if series is None:
        return DEFAULT_SERIES

    cleaned = tuple(dict.fromkeys(item.strip().lower() for item in series))
    if not cleaned:
        raise ValueError("series must contain at least one series name.")
    unsupported = [name for name in cleaned if name not in SERIES_FILTERS]
    if unsupported:
        valid = ", ".join(SERIES_FILTERS)
        raise ValueError(f"Unsupported FAERS series {unsupported}. Expected one of: {valid}.")
    return cleaned


def resolve_window(
    start_date: str | date | None = None,
    end_date: str | date | None = None,
) -> tuple[date, date]:
    """Parse and validate a half-open [start_date, end_date) surveillance window."""
    raw_start = DEFAULT_START_DATE if start_date is None else start_date
    raw_end = DEFAULT_END_DATE if end_date is None else end_date

    start = date.fromisoformat(raw_start) if isinstance(raw_start, str) else raw_start
    end = date.fromisoformat(raw_end) if isinstance(raw_end, str) else raw_end
    if start >= end:
        raise ValueError(
            f"start_date ({start.isoformat()}) must come strictly before "
            f"end_date ({end.isoformat()})."
        )
    return start, end
