
import pandas as pd
import pytest

from src.detectors.temporal import detect_temporal_leakage


def test_temporal_overlap():
    train = pd.DataFrame({
        "date": ["2026-01-01", "2026-01-05"],
        "sales": [100, 150],
    })

    test = pd.DataFrame({
        "date": ["2026-01-03", "2026-01-07"],
        "sales": [120, 180],
    })

    result = detect_temporal_leakage(
        train, test, "date"
    )

    assert result["has_overlap"] is True
    assert result["confidence"] == "REVIEW"


def test_correct_chronological_split():
    train = pd.DataFrame({
        "date": ["2026-01-01", "2026-01-02"],
        "sales": [100, 110],
    })

    test = pd.DataFrame({
        "date": ["2026-01-03", "2026-01-04"],
        "sales": [120, 130],
    })

    result = detect_temporal_leakage(
        train, test, "date"
    )

    assert result["has_overlap"] is False


def test_missing_timestamp_column():
    train = pd.DataFrame({
        "date": ["2026-01-01"]
    })

    test = pd.DataFrame({
        "sales": [120]
    })

    with pytest.raises(ValueError):
        detect_temporal_leakage(
            train, test, "date"
        )


def test_invalid_timestamp():
    train = pd.DataFrame({
        "date": ["invalid-date"]
    })

    test = pd.DataFrame({
        "date": ["2026-01-03"]
    })

    with pytest.raises(ValueError):
        detect_temporal_leakage(
            train, test, "date"
        )
