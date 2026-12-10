"""Offline unit tests for Silver-to-Gold openFDA FAERS biostatistical features."""

from __future__ import annotations  # Evaluate modern union type hints lazily

from datetime import date, timedelta  # Generate consecutive daily calendars for window assertions

import polars as pl  # Construct sample Silver DataFrames and inspect Gold outputs
import pytest  # Test runner and floating-point approx assertions

from src.features import faers_features  # Gold feature builder and schema constants under test


def _make_silver(days: int = 30) -> pl.DataFrame:
    """Create a deterministic consecutive daily Silver DataFrame starting on a Monday."""
    start = date(2025, 1, 6)  # Monday
    return pl.DataFrame(
        {
            "event_date": [start + timedelta(days=i) for i in range(days)],
            "total_reports": [100 + 10 * i for i in range(days)],
            "serious_reports": [50 + 5 * i for i in range(days)],
        }
    )


def test_build_faers_features_computes_hand_verified_rates_rolling_means_and_lags() -> None:
    gold = faers_features.build_faers_features(_make_silver(days=30))

    assert gold.columns == list(faers_features.GOLD_COLUMNS)
    assert gold.height == 30

    # Serious rate is exactly 0.5 on every day in this deterministic series
    assert gold["serious_event_rate"][0] == pytest.approx(0.5)

    # 7-day rolling mean is null for the first 6 days, then mean(100, 110, ..., 160) = 130.0
    assert gold["reports_7d_avg"][:6].to_list() == [None] * 6
    assert gold["reports_7d_avg"][6] == pytest.approx(130.0)
    assert gold["ratio_to_7d_avg"][6] == pytest.approx(round(160.0 / 130.0, 4))

    # 28-day rolling mean is null for the first 27 days, then mean(100..370) = 235.0
    assert gold["reports_28d_avg"][:27].to_list() == [None] * 27
    assert gold["reports_28d_avg"][27] == pytest.approx(235.0)

    # Lag 1d and Lag 7d align with prior calendar days
    assert gold["reports_lag_1d"][0] is None
    assert gold["reports_lag_1d"][1] == 100
    assert gold["reports_lag_7d"][6] is None
    assert gold["reports_lag_7d"][7] == 100

    # Monday (index 0) maps to angle 0 -> sin=0.0, cos=1.0
    assert gold["weekday_sin"][0] == pytest.approx(0.0)
    assert gold["weekday_cos"][0] == pytest.approx(1.0)


def test_build_faers_features_handles_zero_total_reports_without_div_by_zero() -> None:
    silver = pl.DataFrame(
        {
            "event_date": [date(2025, 1, 6)],
            "total_reports": [0],
            "serious_reports": [0],
        }
    )
    gold = faers_features.build_faers_features(silver)
    assert gold["serious_event_rate"][0] is None
    assert gold["ratio_to_7d_avg"][0] is None


def test_build_faers_features_returns_typed_empty_frame_for_empty_silver() -> None:
    empty = pl.DataFrame(
        schema={"event_date": pl.Date, "total_reports": pl.Int64, "serious_reports": pl.Int64}
    )
    gold = faers_features.build_faers_features(empty)
    assert gold.height == 0
    assert gold.schema == faers_features.GOLD_SCHEMA


def test_build_faers_features_rejects_missing_silver_columns() -> None:
    incomplete = pl.DataFrame({"event_date": [date(2025, 1, 6)], "total_reports": [100]})
    with pytest.raises(
        ValueError, match="Missing required Silver columns for Gold features: serious_reports"
    ):
        faers_features.build_faers_features(incomplete)
