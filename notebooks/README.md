# Interactive Walkthrough Notebook

Interactive exploration and medallion layer walkthroughs live in [`faers_surveillance_walkthrough.ipynb`](./faers_surveillance_walkthrough.ipynb).

## Running in VS Code
1. Open [`faers_surveillance_walkthrough.ipynb`](./faers_surveillance_walkthrough.ipynb) in VS Code.
2. Select the workspace `.venv` Python interpreter as the Jupyter kernel.
3. Run the **Environment Setup** cell first, then execute sections in order.

## Notebook Sections

| Section | Scope | Companion Module |
| :--- | :--- | :--- |
| **Part 1 — Raw Data Inspection** | Live read-only openFDA FAERS daily count audit (`all_events`, `serious_events`) over `[2025-01-01, 2025-04-01)`. | `src/ingestion/inspect_faers.py` |
| **Part 2 — Bronze Layer** | Raw string preservation, five lineage metadata columns, and live Hive-partitioned Parquet snapshot inspection. | `src/config.py`, `src/ingestion/openfda_faers.py` |
| **Part 3 — Silver Layer** | Live Bronze-to-Silver replay (`validate_faers_batch`), overlapping revision deduplication, and annotated quarantine routing. | `src/transforms/validate_faers.py` |
| **Part 4 — Gold Layer & SQLite** | Daily pharmacovigilance indicators (`serious_event_rate`, 7d/28d rolling means, lags, `weekday_sin`/`weekday_cos`) and atomic, idempotent SQLite upserts. | `src/features/faers_features.py`, `src/storage/sqlite_store.py` |
