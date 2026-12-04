
import pandas as pd

from src.detectors.metadata import detect_metadata_leakage


def test_post_outcome_detection():
    df = pd.DataFrame({
        "income": [30000, 50000],
        "approval_date": ["2026-01-01", "2026-02-01"],
        "approved": [1, 0],
    })

    findings = detect_metadata_leakage(df, "approved")

    assert len(findings) == 1
    assert findings[0]["issue"] == (
        "Potential Post-Outcome Leakage"
    )
    assert findings[0]["confidence"] == "REVIEW"


def test_identifier_detection():
    df = pd.DataFrame({
        "customer_id": ["C101", "C102"],
        "income": [30000, 50000],
        "approved": [1, 0],
    })

    findings = detect_metadata_leakage(df, "approved")

    assert len(findings) == 1
    assert findings[0]["column"] == "customer_id"


def test_clean_metadata():
    df = pd.DataFrame({
        "age": [25, 40],
        "income": [30000, 60000],
        "approved": [0, 1],
    })

    findings = detect_metadata_leakage(df, "approved")

    assert findings == []


def test_target_not_flagged():
    df = pd.DataFrame({
        "income": [30000, 50000],
        "approval_date": [1, 0],
    })

    findings = detect_metadata_leakage(
        df, "approval_date"
    )

    assert findings == []
