# Pharmacovigilance Surveillance Pipeline (openFDA FAERS) — Learning Tracker

## Project Focus
- **Domain:** Pharmacovigilance & Biostatistics Surveillance (daily FDA Adverse Event Reporting System — total drug adverse events vs. serious adverse events).
- **Architecture:** Medallion Architecture (`Bronze -> Silver -> Gold`) modeled after clean separation of pure Python/Polars business logic (`src/`) from orchestration (`flows/` and CLI entrypoints).
- **Dataset & Scope:** **openFDA FAERS** (`https://api.fda.gov/drug/event.json?count=receivedate`, free, no API key required), tracking two clean daily series (`all_events`, `serious_events`) pivoted in Silver into one daily row keyed by `event_date` (`total_reports`, `serious_reports`).
- **Downstream ML Goal:** Daily pharmacovigilance volume forecasting & safety spike detection (`XGBoost`/`LightGBM`, `TimeSeriesSplit`, Optuna, MLflow, champion/challenger gate) using `serious_event_rate`, 7d/28d rolling averages, lags, and cyclical weekday seasonality (`weekday_sin`, `weekday_cos`).

---

## Current Stage
- **Active Stage:** `Step 5a Completed — DataOps Hardening Done` *(ready for Step 5b: Historical Backfill & MLOps Forecasting)*.
- **Up Next:** Backfill 2–3 years of daily FAERS history and build the MLOps forecasting pipeline (`XGBoost`/`LightGBM` + `TimeSeriesSplit` + Optuna + MLflow + champion/challenger gate).

---

## Concept Checklist

Check off each concept as we walk through it and connect it to our surveillance pipeline.

- [ ] **`schema`** — The expected column names, data types, and nullability rules for a dataset (e.g., `event_date: date`, `total_reports: int`, `serious_reports: int`).
- [ ] **`payload`** — The raw data package returned by an upstream source (e.g., the JSON response sent by the openFDA REST API before any cleaning).
- [ ] **`load` (batch vs. action)** — The two meanings of "load": a *noun* (a single delivered batch/snapshot of rows for a time window) vs. a *verb* (the operation of writing that data into storage).
- [ ] **`Bronze / Silver / Gold`** — Medallion layers: **Bronze** = immutable raw snapshots + lineage; **Silver** = validated, typed, deduplicated daily FAERS records; **Gold** = derived pharmacovigilance indicators & ML forecasting features.
- [ ] **`schema drift (fail-fast / quarantine / rescue)`** — How to react when an upstream agency renames a column, adds a new field, or sends unexpected values like `"Suppressed"`: stop immediately (**fail-fast**), route bad rows to quarantine (**quarantine**), or preserve/coerce safely (**rescue**).
- [ ] **`watermark`** — A saved high-water date tracking the latest period already processed (`latest_event_date` in Silver) so future runs fetch only newer data instead of re-downloading everything.
- [ ] **`overlap window`** — Intentionally re-fetching a small lookback period behind the watermark (e.g., 14 days) to capture late-arriving reports and retroactive FDA updates.
- [ ] **`catch-up`** — Automatically ingesting missed consecutive days when a scheduled pipeline was paused, offline, or failed.
- [ ] **`backfill`** — Intentionally running the pipeline over a specific historical date range (e.g., 2023–2024) to populate or recompute past dates.
- [ ] **`idempotency & upsert`** — Ensuring running the same pipeline twice for the same window produces the exact same Silver/Gold state (no duplicate rows), using keyed update-or-insert (**upsert**) logic keyed on `event_date`.
- [ ] **`ETL vs. ELT`** — **ETL** transforms data *before* loading into the target store; **ELT** loads raw data first (into Bronze) and transforms it afterward (into Silver/Gold) so raw payloads remain auditable and replayable.
- [ ] **`orchestration / DataOps`** — Scheduling, retries, dependency ordering, observability, and testing around our pure pipeline functions (e.g., wrapping `src/` with Prefect `flows/` later without tangling orchestration into core logic).

---

## Session Log

| Date | Stage / Topic | Concepts Covered | Questions & Notes |
| :--- | :--- | :--- | :--- |
| 2026-11-24 | Step 0 — Workspace Initialization | Folder skeleton, medallion layout, `.gitignore`, learning roadmap | Initialized clean starter workspace (`docs/`, `data/` medallion layers, `src/` packages, `flows/`, `tests/`). No pipeline code written yet. |
| 2026-11-24 | Step 1a — Multi-Jurisdiction Panel Inspection | `payload`, `schema`, panel keys, Socrata omitted keys, pagination | Upgraded Step 1a (`inspect_cdc_hrd.py`, `README.md`, walkthrough notebook) from single-jurisdiction `DC` to the **51-jurisdiction US States + DC panel** (ready for panel ML forecasting). Live catalog probe confirmed `2020-08-08 -> 2026-11-14` (`21,976` rows = `67` jurisdictions × `328` weeks: `51` states+DC, `5` territories, `11` rollups `USA`+`Regions 1-10`). Live 51-state window `[2024-10-06, 2024-12-01)` returned `408` balanced rows, `322` `String` columns (up from `315` in `DC` alone — proving cross-state Socrata omitted keys!), `0` missing target cells, and clear cross-state scale spread (`CA` ~700 vs. `DC` ~10). |
| 2026-11-26 | Step 1b — Config, Extractor & Bronze Snapshots | `Bronze`, `ELT`, `TemporarySourceError` vs. permanent errors, atomic writes, lineage, offline tests | Added `src/config.py`, `.env.example`, `src/ingestion/cdc_hrd.py`, `pytest.ini`, and offline unit tests (`tests/test_extract.py`), and slimmed `inspect_cdc_hrd.py` to share config/extractor code. Live run wrote an immutable `zstd` Bronze Parquet snapshot (`408 rows × 327 cols`: 322 raw `String` columns + 5 typed lineage columns) under `data/bronze/ingest_date=2026-11-26/`. Wired Part 2 of `notebooks/epi_surveillance_walkthrough.ipynb` to live Bronze functions. |
| 2026-11-30 | Step 2 — Silver Data Contract Validation | `Silver`, `schema`, `schema drift (fail-fast / quarantine)`, revision deduplication | Added `src/transforms/validate_hrd.py` (`validate_hrd_batch`, `partition_valid_and_quarantine`, `resolve_latest_revisions`, `latest_bronze_snapshot`) and 16 offline unit tests (`tests/test_validate.py`; 27 total tests passing). Replayed the real 408-row persisted Bronze snapshot cleanly into typed Silver (`String`, `Date`, `Int64`, `Int64`, `Int64`) with zero violations and wired Part 3 of `notebooks/epi_surveillance_walkthrough.ipynb`. |
| 2026-12-01 | Dataset Pivot to openFDA FAERS (Steps 0–2) | `Bronze`, `Silver`, wide daily pivot, `serious_reports <= total_reports`, date-window chunking | Switched from 322-column weekly CDC HRD to clean daily **openFDA FAERS** (`drug/event.json`, `all_events` + `serious_events`) for clearer DE/DataOps/MLOps learning. Built `src/config.py`, `src/ingestion/openfda_faers.py`, `src/ingestion/inspect_faers.py`, `src/transforms/validate_faers.py`, 26 offline tests (`test_extract.py` + `test_validate.py`), live Bronze Parquet snapshot (`180 rows × 8 cols` for Q1 2025), Silver replay (`90 daily rows × 3 cols`), and updated `README.md` + walkthrough notebook. |
| 2026-12-01 | Step 3 — Gold Features & Idempotent SQLite Load | `Gold`, `idempotency & upsert`, atomic transactions, full-history warm-up, `watermark` | Built `src/features/faers_features.py` (`serious_event_rate`, `reports_7d_avg`, `reports_28d_avg`, `ratio_to_7d_avg`, `reports_lag_1d`, `reports_lag_7d`, `weekday_sin`, `weekday_cos`) and `src/storage/sqlite_store.py` (built-in `sqlite3`, `PRIMARY KEY (event_date)`, `ON CONFLICT DO UPDATE`, atomic single-transaction Silver + Gold commits, `latest_event_date` watermark). Verified 34 offline tests passing (including idempotency & rollback) and live double-load of Q1 2025 (`90` rows, `90` distinct keys in both tables; watermark `2025-03-31`). Wired Part 4 of the walkthrough notebook. |
| 2026-12-01 | Step 4 — Lean Prefect Orchestration & CLI | `orchestration / DataOps`, `watermark`, `overlap window`, `catch-up`, `backfill`, selective retries | Built lean 4-task Prefect flow (`flows/faers_ingestion.py` with `persist_result=False`, `cache_policy=NO_CACHE`, `TemporarySourceError`-only retries, 14-day overlap catch-up), CLI (`src/cli.py` with Prefect-free `counts`, `run`, `catch-up`, `backfill`, and daily `serve` at `0 6 * * *` UTC), and offline flow/CLI tests (`tests/test_flow.py`). |
| 2026-12-10 | Step 5a — DataOps Hardening & CI | `orchestration / DataOps`, `uv` + `uv.lock`, `pyproject.toml`, linting/formatting (`ruff`), Git hygiene, GitHub Actions CI (YAML) | Switched dependency management to `uv` (`pyproject.toml` `[dependency-groups]` + cross-platform `uv.lock`), installed `ruff` (`check` + `format --check` passing with 0 issues), ignored `market-data-ml-pipeline/` in `.gitignore`, pushed to GitHub (`pharmacovigilance-surveillance-pipeline`), connected Prefect Cloud (`k-scholar/default`), and added `.github/workflows/ci.yml` running `uv sync --locked`, `ruff`, and offline `pytest`. |
