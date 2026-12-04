
import json

import pandas as pd
import pytest

from src.reporting import (
    generate_audit_report,
    export_report_json,
)
from src.reporting import export_report_markdown

@pytest.fixture
def sample_dataset():
    return pd.DataFrame({
        "study_hours": [5, 2, 8],
        "passed": [1, 0, 1],
        "result_copy": [1, 0, 1],
    })


@pytest.fixture
def sample_findings():
    return [{
        "issue": "Direct Target Copy",
        "column": "result_copy",
        "severity": "HIGH",
        "confidence": "CONFIRMED",
        "explanation": "Feature copies the target.",
        "suggested_fix": "Remove after review.",
        "evidence": {},
    }]


def test_report_contains_dataset_info(
    sample_dataset,
    sample_findings,
):
    report = generate_audit_report(
        sample_dataset,
        target="passed",
        findings=sample_findings,
        dataset_name="target_copy.csv",
    )

    assert report["dataset_information"]["total_rows"] == 3
    assert report["dataset_information"]["target_column"] == "passed"
    assert report["dataset_information"]["dataset_name"] == (
        "target_copy.csv"
    )


def test_report_risk_summary(
    sample_dataset,
    sample_findings,
):
    report = generate_audit_report(
        sample_dataset,
        "passed",
        sample_findings,
    )

    assert report["risk_summary"]["total_findings"] == 1
    assert report["risk_summary"]["confirmed"] == 1
    assert report["risk_summary"]["high_severity"] == 1


def test_report_contains_explanations(
    sample_dataset,
    sample_findings,
):
    report = generate_audit_report(
        sample_dataset,
        "passed",
        sample_findings,
    )

    finding = report["findings"][0]

    assert finding["meaning"] != ""
    assert finding["risk"] != ""
    assert finding["recommended_action"] != ""


def test_report_json_export(
    sample_dataset,
    sample_findings,
):
    report = generate_audit_report(
        sample_dataset,
        "passed",
        sample_findings,
    )

    json_text = export_report_json(report)
    parsed = json.loads(json_text)

    assert parsed["report_metadata"]["project"] == (
        "LeakGuard AI"
    )


def test_report_does_not_modify_original(
    sample_dataset,
    sample_findings,
):
    original = sample_dataset.copy(deep=True)

    generate_audit_report(
        sample_dataset,
        "passed",
        sample_findings,
    )

    pd.testing.assert_frame_equal(
        sample_dataset, original
    )


def test_report_rejects_missing_target(
    sample_dataset,
    sample_findings,
):
    with pytest.raises(ValueError):
        generate_audit_report(
            sample_dataset,
            "nonexistent_target",
            sample_findings,
        )

def test_markdown_report_export(
    sample_dataset, sample_findings
):
    report = generate_audit_report(
        sample_dataset,
        "passed",
        sample_findings
    )

    markdown = export_report_markdown(report)

    assert "# LeakGuard AI" in markdown
    assert "Dataset Information" in markdown
    assert "Direct Target Copy" in markdown
    assert "Recommended Action" in markdown


def test_markdown_report_invalid_input():
    with pytest.raises(ValueError):
        export_report_markdown("invalid")


def test_markdown_report_empty_findings(sample_dataset):
    report = generate_audit_report(
        sample_dataset,
        "passed",
        []
    )

    markdown = export_report_markdown(report)

    assert "No issues were detected" in markdown
