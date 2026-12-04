
import pytest

from src.explainability import explain_finding


def test_direct_target_copy_explanation():
    finding = {
        "issue": "Direct Target Copy",
        "column": "result_copy",
        "severity": "HIGH",
        "confidence": "CONFIRMED",
    }

    result = explain_finding(finding)

    assert result["issue"] == "Direct Target Copy"
    assert result["column"] == "result_copy"
    assert "target" in result["meaning"].lower()
    assert result["confidence"] == "CONFIRMED"


def test_metadata_explanation():
    finding = {
        "issue": "Potential Identifier Leakage",
        "column": "customer_id",
        "severity": "LOW",
        "confidence": "REVIEW",
    }

    result = explain_finding(finding)

    assert result["column"] == "customer_id"
    assert result["confidence"] == "REVIEW"
    assert "group-aware" in result["action"].lower()


def test_temporal_explanation():
    finding = {
        "issue": "Temporal Split Leakage",
        "column": "date",
        "severity": "HIGH",
        "confidence": "REVIEW",
    }

    result = explain_finding(finding)

    assert "chronological" in result["action"].lower()


def test_unknown_issue():
    finding = {
        "issue": "Unknown Leakage Issue",
        "column": None,
        "severity": "MEDIUM",
        "confidence": "REVIEW",
    }

    result = explain_finding(finding)

    assert result["meaning"] != ""
    assert result["action"] != ""


def test_invalid_finding():
    with pytest.raises(ValueError):
        explain_finding("invalid")


def test_missing_issue():
    finding = {
        "column": "feature",
        "severity": "HIGH"
    }

    with pytest.raises(ValueError):
        explain_finding(finding)
