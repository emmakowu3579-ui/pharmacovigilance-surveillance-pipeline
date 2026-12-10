"""Command-line interface for operating the openFDA FAERS surveillance pipeline.

Usage examples:
    python -m src.cli counts
    python -m src.cli run --start-date 2025-01-01 --end-date 2025-04-01
    python -m src.cli catch-up
    python -m src.cli backfill --start-date 2024-01-01 --end-date 2025-01-01
    python -m src.cli serve
"""

from __future__ import annotations  # Evaluate modern union type hints lazily

import argparse  # Parse CLI subcommands and typed flags
import sqlite3  # Handle database exceptions cleanly on exit
import sys  # Write handled errors to stderr and set exit codes
from collections.abc import Sequence  # Type hint for optional argv lists in tests
from datetime import date  # Parse ISO YYYY-MM-DD date flags

import httpx  # Handle permanent HTTP 4xx errors cleanly on exit

from src import config  # Default database path and configuration helpers
from src.ingestion.openfda_faers import TemporarySourceError  # Handle retry-exhausted API errors
from src.storage import sqlite_store  # Prefect-free SQLite counts and watermark queries

DEFAULT_DAILY_CRON = "0 6 * * *"  # Daily at 06:00 UTC


def make_parser() -> argparse.ArgumentParser:
    """Build the top-level argument parser and subcommands."""
    parser = argparse.ArgumentParser(
        prog="python -m src.cli",
        description="Operate the openFDA FAERS Bronze -> Silver -> Gold surveillance pipeline.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # Read-only SQLite summary (does not import or invoke Prefect)
    subparsers.add_parser(
        "counts",
        help="Print Silver/Gold row counts, distinct keys, and current watermark (Prefect-free).",
    )

    run_cmd = subparsers.add_parser(
        "run",
        help="Run a bounded ingestion window (defaults to Q1 2025).",
    )
    run_cmd.add_argument(
        "--start-date", type=date.fromisoformat, help="Inclusive start (YYYY-MM-DD)."
    )
    run_cmd.add_argument("--end-date", type=date.fromisoformat, help="Exclusive end (YYYY-MM-DD).")
    run_cmd.add_argument(
        "--skip-db", action="store_true", help="Validate without writing to SQLite."
    )
    run_cmd.add_argument(
        "--no-bronze", action="store_true", help="Skip saving a Bronze Parquet file."
    )

    catchup_cmd = subparsers.add_parser(
        "catch-up",
        help="Resume from the SQLite watermark with a 14-day overlap window.",
    )
    catchup_cmd.add_argument(
        "--end-date",
        type=date.fromisoformat,
        help="Exclusive end date (YYYY-MM-DD; defaults to today UTC).",
    )
    catchup_cmd.add_argument(
        "--no-bronze", action="store_true", help="Skip saving a Bronze Parquet file."
    )

    backfill_cmd = subparsers.add_parser(
        "backfill",
        help="Re-ingest an explicit historical date window.",
    )
    backfill_cmd.add_argument(
        "--start-date", type=date.fromisoformat, required=True, help="Inclusive start."
    )
    backfill_cmd.add_argument(
        "--end-date", type=date.fromisoformat, required=True, help="Exclusive end."
    )
    backfill_cmd.add_argument(
        "--skip-db", action="store_true", help="Validate without writing to SQLite."
    )
    backfill_cmd.add_argument(
        "--no-bronze", action="store_true", help="Skip saving a Bronze Parquet file."
    )

    serve_cmd = subparsers.add_parser(
        "serve",
        help="Serve the Prefect deployment on a daily schedule (default: 06:00 UTC).",
    )
    serve_cmd.add_argument(
        "--cron",
        default=DEFAULT_DAILY_CRON,
        help=f"Cron expression in UTC (default: '{DEFAULT_DAILY_CRON}').",
    )
    serve_cmd.add_argument(
        "--no-bronze",
        action="store_true",
        help="Skip saving Bronze Parquet snapshots during scheduled runs.",
    )
    return parser


def _print_counts() -> int:
    db = config.sqlite_db_path()
    counts = sqlite_store.row_counts(db)
    watermark = sqlite_store.latest_event_date(db)
    print(f"Database  : {db}")
    print(f"Watermark : {watermark or 'none (empty)'}")
    print(f"{'table':<24} {'rows':>6} {'distinct_dates':>15}")
    for table, (rows, distinct) in counts.items():
        print(f"{table:<24} {rows:>6} {distinct:>15}")
    return 0


def run_command(args: argparse.Namespace) -> int:
    """Dispatch parsed CLI arguments to SQLite inspection or the Prefect flow."""
    if args.command == "counts":
        return _print_counts()

    # Lazy import keeps `counts` fast and completely independent of Prefect
    from prefect.schedules import Cron  # Schedule specification for `serve`

    from flows.faers_ingestion import ingest_faers  # Lean 4-task Prefect ingestion flow

    if args.command == "serve":
        ingest_faers.serve(
            name="faers-daily",
            schedules=[Cron(args.cron, timezone="UTC")],
            parameters={
                "incremental": True,
                "write_bronze": not args.no_bronze,
                "skip_db": False,
            },
            limit=1,
        )
        return 0

    result = ingest_faers(
        start_date=getattr(args, "start_date", None),
        end_date=getattr(args, "end_date", None),
        incremental=args.command == "catch-up",
        write_bronze=not args.no_bronze,
        skip_db=getattr(args, "skip_db", False),
    )
    print(f"Window      : [{result['window_start']}, {result['window_end']})")
    print(f"Raw rows    : {result['raw_rows']}")
    print(f"Silver rows : {result['silver_rows']}")
    if result["bronze_path"]:
        print(f"Bronze file : {result['bronze_path']}")
    if result["loaded"] is None:
        print("SQLite      : skipped")
    else:
        print(
            f"SQLite      : committed {result['loaded'][0]} Silver and {result['loaded'][1]} Gold upserts"
        )
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Parse CLI arguments and run the requested command with clean error handling."""
    args = make_parser().parse_args(argv)
    try:
        return run_command(args)
    except (ValueError, TemporarySourceError, httpx.HTTPStatusError, sqlite3.Error) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
