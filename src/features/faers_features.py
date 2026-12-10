"""Silver-to-Gold biostatistical and forecasting features for openFDA FAERS.

Pure Python + Polars transformations (zero orchestrator or database imports).
Pass the complete stored Silver history so trailing rolling averages and lag
features have full warm-up context across incremental batches.
"""

from __future__ import annotations  # Evaluate modern union type hints lazily

import math  # Mathematical constant (pi) for cyclical weekday encoding

import polars as pl  # Fast vectorized rolling windows, lags, and expressions

GOLD_COLUMNS: tuple[str, ...] = (
    "event_date",
    "serious_event_rate",
    "reports_7d_avg",
    "reports_28d_avg",
    "ratio_to_7d_avg",
    "reports_lag_1d",
    "reports_lag_7d",
    "weekday_sin",
    "weekday_cos",
)

GOLD_SCHEMA: dict[str, pl.DataType] = {
    "event_date": pl.Date,
    "serious_event_rate": pl.Float64,
    "reports_7d_avg": pl.Float64,
    "reports_28d_avg": pl.Float64,
    "ratio_to_7d_avg": pl.Float64,
    "reports_lag_1d": pl.Int64,
    "reports_lag_7d": pl.Int64,
    "weekday_sin": pl.Float64,
    "weekday_cos": pl.Float64,
}


def build_faers_features(silver: pl.DataFrame) -> pl.DataFrame:
    """Compute daily pharmacovigilance indicators and trailing ML features from Silver.

    Features remain `null` during warm-up periods (first 6 days for 7-day average,
    first 27 days for 28-day average, first 1 and 7 days for lags) so no synthetic
    values leak into downstream analytics or models.
    """
    required = {"event_date", "total_reports", "serious_reports"}
    missing = sorted(required - set(silver.columns))
    if missing:
        raise ValueError(
            f"Missing required Silver columns for Gold features: {', '.join(missing)}."
        )

    if silver.is_empty():
        return pl.DataFrame(schema=GOLD_SCHEMA)

    two_pi = 2.0 * math.pi
    return (
        silver.sort("event_date")
        .with_columns(
            pl.when(pl.col("total_reports") > 0)
            .then(pl.col("serious_reports") / pl.col("total_reports"))
            .otherwise(None)
            .round(4)
            .alias("serious_event_rate"),
            pl.col("total_reports").rolling_mean(window_size=7).round(2).alias("reports_7d_avg"),
            pl.col("total_reports").rolling_mean(window_size=28).round(2).alias("reports_28d_avg"),
            pl.col("total_reports").shift(1).cast(pl.Int64).alias("reports_lag_1d"),
            pl.col("total_reports").shift(7).cast(pl.Int64).alias("reports_lag_7d"),
            # Polars ISO weekday: Monday=1 .. Sunday=7 -> map to 0..6 on the unit circle
            ((pl.col("event_date").dt.weekday() - 1) * (two_pi / 7.0))
            .sin()
            .round(4)
            .alias("weekday_sin"),
            ((pl.col("event_date").dt.weekday() - 1) * (two_pi / 7.0))
            .cos()
            .round(4)
            .alias("weekday_cos"),
        )
        .with_columns(
            pl.when(pl.col("reports_7d_avg").is_not_null() & (pl.col("reports_7d_avg") > 0))
            .then(pl.col("total_reports") / pl.col("reports_7d_avg"))
            .otherwise(None)
            .round(4)
            .alias("ratio_to_7d_avg")
        )
        .select(*GOLD_COLUMNS)
    )
