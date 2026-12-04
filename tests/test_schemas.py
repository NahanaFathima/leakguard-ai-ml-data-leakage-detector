
import pytest

from src.schemas import (
    standardize_finding,
    standardize_results,
)


def test_standardize_target_copy():
    result = {
        "column": "result_copy",
        "issue": "Direct Target Copy",
        "severity": "HIGH",
        "confidence": "CONFIRMED",
        "explanation": "Feature copies the target.",
        "suggested_fix": "Review and remove if inappropriate.",
    }

    finding = standardize_finding(result)

    assert finding["column"] == "result_copy"
    assert finding["severity"] == "HIGH"
    assert finding["confidence"] == "CONFIRMED"
    assert finding["evidence"] == {}


def test_standardize_overlap():
    result = {
        "issue": "Train/Test Row Overlap",
        "overlap_count": 5,
        "overlap_percentage": 25.0,
        "has_overlap": True,
        "severity": "HIGH",
        "confidence": "CONFIRMED",
    }

    finding = standardize_finding(result)

    assert finding["evidence"]["overlap_count"] == 5
    assert finding["evidence"]["overlap_percentage"] == 25.0


def test_no_overlap_excluded():
    result = {
        "issue": "Train/Test Row Overlap",
        "has_overlap": False,
        "severity": "NONE",
        "confidence": "NONE",
    }

    findings = standardize_results(result)

    assert findings == []


def test_invalid_severity():
    result = {
        "issue": "Test Issue",
        "severity": "CRITICAL",
        "confidence": "REVIEW",
    }

    with pytest.raises(ValueError):
        standardize_finding(result)


def test_multiple_findings():
    results = [
        {
            "issue": "Target Copy",
            "severity": "HIGH",
            "confidence": "CONFIRMED",
        },
        {
            "issue": "Group Overlap",
            "severity": "MEDIUM",
            "confidence": "REVIEW",
        },
    ]

    findings = standardize_results(results)

    assert len(findings) == 2
    assert findings[0]["issue"] == "Target Copy"
    assert findings[1]["confidence"] == "REVIEW"
