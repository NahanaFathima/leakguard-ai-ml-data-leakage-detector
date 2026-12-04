
import pytest

from src.dashboard import calculate_risk_summary


def test_dashboard_counts_findings():
    findings = [
        {
            "issue": "Direct Target Copy",
            "severity": "HIGH",
            "confidence": "CONFIRMED",
        },
        {
            "issue": "Potential Identifier Leakage",
            "severity": "LOW",
            "confidence": "REVIEW",
        },
        {
            "issue": "Potential Post-Outcome Leakage",
            "severity": "MEDIUM",
            "confidence": "REVIEW",
        },
    ]

    result = calculate_risk_summary(findings)

    assert result["total_findings"] == 3
    assert result["confirmed"] == 1
    assert result["needs_review"] == 2
    assert result["high_severity"] == 1
    assert result["medium_severity"] == 1
    assert result["low_severity"] == 1


def test_empty_findings():
    result = calculate_risk_summary([])

    assert result["total_findings"] == 0
    assert result["confirmed"] == 0
    assert result["needs_review"] == 0


def test_category_counts():
    findings = [
        {
            "issue": "Direct Target Copy",
            "severity": "HIGH",
            "confidence": "CONFIRMED",
        },
        {
            "issue": "Direct Target Copy",
            "severity": "HIGH",
            "confidence": "CONFIRMED",
        },
    ]

    result = calculate_risk_summary(findings)

    assert (
        result["category_counts"]["Direct Target Copy"]
        == 2
    )


def test_invalid_findings_type():
    with pytest.raises(ValueError):
        calculate_risk_summary("invalid")


def test_missing_required_fields():
    findings = [
        {
            "issue": "Direct Target Copy",
            "severity": "HIGH",
        }
    ]

    with pytest.raises(ValueError):
        calculate_risk_summary(findings)


def test_invalid_confidence():
    findings = [
        {
            "issue": "Test Issue",
            "severity": "HIGH",
            "confidence": "UNKNOWN",
        }
    ]

    with pytest.raises(ValueError):
        calculate_risk_summary(findings)
