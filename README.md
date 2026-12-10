# Pharmacovigilance & Adverse Event Surveillance Data Pipeline (`openFDA FAERS`)

An end-to-end, incrementally built **biostatistics & pharmacovigilance data pipeline** modeled on the **Bronze -> Silver -> Gold** medallion architecture. It ingests daily drug adverse event report counts from the **openFDA FAERS (FDA Adverse Event Reporting System)** REST API (`https://api.fda.gov/drug/event.json`, tracking both `all_events` and `serious_events`) and transforms raw API payloads into clean, auditable, analytics- and forecasting-ready tables.

---

## Why This Project Exists

Analyzing regulatory pharmacovigilance feeds with ad-hoc scripts breaks down quickly in practice:

- **Retroactive FDA updates:** openFDA refreshes FAERS periodically and adds late-arriving reports to recent dates, requiring **overlap windows** and **idempotent upserts** rather than brittle overwrites.
- **Strong reporting seasonality:** Daily submission volume drops sharply on weekends and holidays while the proportion of serious events shifts — requiring clean daily time-series features (`weekday_sin`/`weekday_cos`, 7-day/28-day rolling averages, and lags) for forecasting and anomaly detection.
- **Data quality & repeatability:** A strict data contract ensures non-negative integer counts, valid calendar windows, and biostatistical consistency (`serious_reports <= total_reports`) with zero duplicate keys on reruns or backfills.

---

## Architecture at a Glance

```mermaid
flowchart LR
    A["openFDA FAERS API<br/>(drug/event.json)"] --> B["Bronze<br/>Immutable Raw Parquet<br/>(series, time, count + lineage)"]
    B --> C["Silver<br/>Validated Daily Table<br/>Key: (event_date)"]
    C --> D["Gold<br/>Pharmacovigilance Indicators &<br/>Forecasting Features"]
    B -. "Contract anomaly" .-> Q["Quarantine<br/>Isolated Anomalies"]
```

| Layer | Responsibility | Storage |
| :--- | :--- | :--- |
| **Bronze** | Preserve raw openFDA daily count records (`series`, `time`, `count`) untouched as `pl.String`, stamped with `_ingested_at`, `_source`, `_api_last_updated`, `_window_start`, and `_window_end`. | Append-only Parquet files under `data/bronze/` |
| **Silver** | Validate and pivot long Bronze counts into one typed row per `event_date` (`total_reports`, `serious_reports`), enforcing `serious_reports <= total_reports` and unique keys. | SQLite (`faers_daily_reports`, Postgres-ready later) |
| **Gold** | Recompute `serious_event_rate`, 7-day & 28-day rolling averages, scale-free trend ratios, lags (`lag_1d`, `lag_7d`), and cyclical `weekday_sin`/`weekday_cos` from full stored Silver history in the same transaction. | SQLite (`faers_daily_features`) |
| **Orchestration** | Wrap pure Python/Polars functions in thin Prefect tasks for selective retries, daily watermark + 14-day overlap catch-up, manual backfills, and scheduled runs. | `flows/` (added in Step 4) |

---

## Workspace Layout

```text
pharmacovigilance-surveillance-pipeline/
├── README.md                     # Project brief, architecture overview, and quickstart
├── LEARNING_TRACKER.md           # Concept checklist, build stage, and dated session log
├── .env.example                  # Optional local overrides (paths & openFDA API key)
├── .github/workflows/ci.yml      # GitHub Actions CI (ruff lint/format + offline pytest)
├── pyproject.toml                # Portable package metadata, Ruff lint/format, and pytest config
├── pytest.ini                    # Pytest discovery root and pythonpath configuration
├── requirements.txt              # Pinned Python dependencies for the local .venv
├── docs/                         # Deep-dive technical notes & data contracts
├── notebooks/                    # Consolidated VS Code interactive walkthrough notebook
│   ├── README.md                 # VS Code kernel setup and section map
│   └── faers_surveillance_walkthrough.ipynb
├── data/                         # Local medallion storage (gitignored; folders kept via .gitkeep)
│   ├── bronze/                   # Immutable raw openFDA Parquet snapshots + lineage
│   ├── quarantine/               # Isolated malformed or inconsistent records
│   ├── silver/                   # Validated, deduplicated daily pharmacovigilance records
│   └── gold/                     # Derived biostatistical indicators & forecasting features
├── src/                          # Pure Python + Polars core logic (zero orchestrator imports)
│   ├── config.py                 # Centralized settings, series filters, and validators
│   ├── cli.py                    # CLI control panel (`run`, `catch-up`, `backfill`, `counts`, `serve`)
│   ├── ingestion/                # openFDA extractor (`openfda_faers.py`) & inspector (`inspect_faers.py`)
│   ├── transforms/               # Bronze -> Silver contract validation & quarantine (`validate_faers.py`)
│   ├── features/                 # Silver -> Gold biostatistical & forecasting features (`faers_features.py`)
│   └── storage/                  # Atomic, idempotent SQLite Silver + Gold persistence (`sqlite_store.py`)
├── flows/                        # Lean 4-task Prefect orchestration (`faers_ingestion.py`)
└── tests/                        # Fast offline unit, contract, idempotency, and flow tests
    ├── test_extract.py           # Offline unit tests for config, extraction, and Bronze snapshots
    ├── test_validate.py          # Offline unit tests for Silver contract, quarantine, and replay
    ├── test_features.py          # Offline unit tests for Gold biostatistical & lag features
    ├── test_storage.py           # Offline unit tests for idempotency, warm-up rebuilds, and rollback
    └── test_flow.py              # Offline unit tests for Prefect flow, retries, catch-up, and CLI
```

---

## Quickstart (Current Stage: Step 5a Complete)

Create/activate the local virtual environment and install dependencies:

```powershell
python -m venv .venv
.venv\Scripts\pip.exe install -r requirements.txt
```

Run code quality checks (`ruff`) and the full offline test suite (no internet required):

```powershell
.venv\Scripts\ruff.exe check src flows tests
.venv\Scripts\ruff.exe format --check src flows tests
.venv\Scripts\pytest.exe -v
```

Operate the pipeline through the CLI (`python -m src.cli`):

```powershell
# Check SQLite row counts, distinct keys, and watermark (Prefect-free)
.venv\Scripts\python.exe -m src.cli counts

# Run a bounded window (Bronze -> Silver -> Gold -> SQLite)
.venv\Scripts\python.exe -m src.cli run --start-date 2025-01-01 --end-date 2025-04-01

# Incremental catch-up from the SQLite watermark with 14-day overlap
.venv\Scripts\python.exe -m src.cli catch-up

# Explicit historical backfill (e.g., full year 2024 for ML training)
.venv\Scripts\python.exe -m src.cli backfill --start-date 2024-01-01 --end-date 2025-01-01

# Serve the daily schedule (06:00 UTC by default; override with --cron)
.venv\Scripts\python.exe -m src.cli serve
```

Or open [`notebooks/faers_surveillance_walkthrough.ipynb`](./notebooks/faers_surveillance_walkthrough.ipynb) in VS Code, select the `.venv` kernel, and run cells interactively.

---

## Incremental Build Roadmap

- [x] **Step 0:** Starter repository structure, `.gitignore`, and learning tracker
- [x] **Step 1a:** Read-only openFDA FAERS inspection & consolidated VS Code walkthrough notebook
- [x] **Step 1b:** Config, resilient openFDA extractor (`TemporarySourceError`), immutable Bronze Parquet snapshots, and offline unit tests
- [x] **Step 2:** Silver data contract validation (`serious_reports <= total_reports`), quarantine routing, and Bronze replay
- [x] **Step 3:** Gold biostatistical features and atomic, idempotent SQLite Silver + Gold upserts
- [x] **Step 4:** Lean 4-task Prefect orchestration (`flows/faers_ingestion.py`), CLI (`src/cli.py`), daily schedule (`0 6 * * *`), and offline flow tests
- [x] **Step 5a:** DataOps hardening (`pyproject.toml`, `ruff` linting/formatting, `.gitignore` + Git init, and GitHub Actions CI workflow)
- [ ] **Step 5b:** Historical backfill & MLOps forecasting (`XGBoost`/`LightGBM`, `TimeSeriesSplit`, Optuna, MLflow, champion/challenger gate)

See [`LEARNING_TRACKER.md`](./LEARNING_TRACKER.md) for the full concept checklist and session log.
