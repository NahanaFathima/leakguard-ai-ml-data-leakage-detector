
import json
from datetime import datetime, timezone

import pandas as pd

from src.dashboard import calculate_risk_summary
from src.explainability import explain_finding


def generate_audit_report(
    df,
    target,
    findings,
    dataset_name="Uploaded Dataset",
    task_type="Classification",
    fix_manifest=None,
    split_manifest=None,
    evaluation_metrics=None,
):
    """
    Generate a structured leakage audit report.

    Does not modify the original dataset.
    Does not include raw dataset records.
    """

    if not isinstance(df, pd.DataFrame):
        raise ValueError("Dataset must be a DataFrame.")

    if df.empty:
        raise ValueError("Dataset cannot be empty.")

    if not df.columns.is_unique:
        raise ValueError("Duplicate columns are not supported.")

    if target not in df.columns:
        raise ValueError("Target column not found.")

    if task_type not in {"Classification", "Regression"}:
        raise ValueError("Invalid machine learning task.")

    if not isinstance(dataset_name, str) or not dataset_name.strip():
        raise ValueError("Dataset name must be a non-empty string.")

    for name, value in [
        ("fix_manifest", fix_manifest),
        ("split_manifest", split_manifest),
        ("evaluation_metrics", evaluation_metrics),
    ]:
        if value is not None and not isinstance(value, dict):
            raise ValueError(f"{name} must be a dictionary.")

    # Validate and summarize detector findings.
    summary = calculate_risk_summary(findings)

    # Explain findings in user-friendly language.
    explained_findings = []

    for finding in findings:
        explanation = explain_finding(finding)

        explained_findings.append({
            "issue": explanation["issue"],
            "column": explanation["column"],
            "severity": explanation["severity"],
            "confidence": explanation["confidence"],
            "meaning": explanation["meaning"],
            "risk": explanation["risk"],
            "recommended_action": explanation["action"],
            "detector_explanation": finding.get(
                "explanation", ""
            ),
            "detector_suggested_fix": finding.get(
                "suggested_fix", ""
            ),
            "evidence": explanation["evidence"],
        })

    # Make optional information independent of
    # the original dictionaries.
    def json_safe_copy(value):
        if value is None:
            return None

        try:
            return json.loads(json.dumps(value))
        except (TypeError, ValueError) as error:
            raise ValueError(
                "Report information must be JSON serializable."
            ) from error

    report = {
        "report_metadata": {
            "project": "LeakGuard AI",
            "report_type": "ML Data Leakage Audit",
            "version": "1.0",
            "generated_at_utc": datetime.now(
                timezone.utc
            ).isoformat(),
        },

        "dataset_information": {
            "dataset_name": dataset_name,
            "total_rows": int(len(df)),
            "total_columns": int(len(df.columns)),
            "target_column": target,
            "task_type": task_type,
            "missing_values": int(
                df.isna().sum().sum()
            ),
        },

        "risk_summary": summary,

        "findings": explained_findings,

        "approved_fixes": json_safe_copy(
            fix_manifest
        ),

        "split_information": json_safe_copy(
            split_manifest
        ),

        "model_evaluation": json_safe_copy(
            evaluation_metrics
        ),

        "limitations": [
            (
                "The report covers only checks that "
                "were actually executed."
            ),
            (
                "Review findings are not automatically "
                "confirmed data leakage."
            ),
            (
                "No detected issues does not guarantee "
                "that the dataset is leakage-free."
            ),
            (
                "Model scores are reliable only when "
                "the evaluation design is appropriate."
            ),
        ],
    }

    # Verify that the entire report can be
    # converted to JSON before returning it.
    json_safe_copy(report)

    return report


def export_report_json(report):
    """
    Convert an audit report into formatted JSON text.
    """

    if not isinstance(report, dict):
        raise ValueError("Report must be a dictionary.")

    try:
        return json.dumps(
            report,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        )
    except (TypeError, ValueError) as error:
        raise ValueError(
            "Report cannot be exported as valid JSON."
        ) from error

def export_report_markdown(report):
    """
    Convert a structured audit report into
    a human-readable Markdown document.
    """

    if not isinstance(report, dict):
        raise ValueError("Report must be a dictionary.")

    required = {
        "report_metadata",
        "dataset_information",
        "risk_summary",
        "findings",
    }

    if not required.issubset(report):
        raise ValueError("Report is missing required sections.")

    metadata = report["report_metadata"]
    dataset = report["dataset_information"]
    summary = report["risk_summary"]

    def safe(value):
        return str(value).replace("\n", " ").replace("|", "\\|")

    lines = [
        "# LeakGuard AI – Data Leakage Audit Report",
        "",
        f"**Generated:** {safe(metadata['generated_at_utc'])}",
        "",
        "## 1. Dataset Information",
        "",
        f"- Dataset: {safe(dataset['dataset_name'])}",
        f"- Rows: {dataset['total_rows']}",
        f"- Columns: {dataset['total_columns']}",
        f"- Target: {safe(dataset['target_column'])}",
        f"- Task: {safe(dataset['task_type'])}",
        f"- Missing Values: {dataset['missing_values']}",
        "",
        "## 2. Risk Summary",
        "",
        f"- Total Findings: {summary['total_findings']}",
        f"- Confirmed: {summary['confirmed']}",
        f"- Needs Review: {summary['needs_review']}",
        f"- High Severity: {summary['high_severity']}",
        f"- Medium Severity: {summary['medium_severity']}",
        f"- Low Severity: {summary['low_severity']}",
        "",
        "## 3. Detailed Findings",
        "",
    ]

    if not report["findings"]:
        lines.append(
            "No issues were detected by the executed checks."
        )
        lines.append("")

    for number, finding in enumerate(report["findings"], 1):
        lines.extend([
            f"### 3.{number} {safe(finding['issue'])}",
            "",
            f"**Column:** {safe(finding.get('column') or 'N/A')}",
            "",
            f"**Severity:** {safe(finding['severity'])}",
            "",
            f"**Confidence:** {safe(finding['confidence'])}",
            "",
            "**What does it mean?**",
            "",
            safe(finding["meaning"]),
            "",
            "**Why does it matter?**",
            "",
            safe(finding["risk"]),
            "",
            "**Recommended Action**",
            "",
            safe(finding["recommended_action"]),
            "",
        ])

        evidence = finding.get("evidence") or {}

        if evidence:
            lines.extend([
                "**Supporting Evidence**",
                "",
                "```json",
                json.dumps(
                    evidence,
                    indent=2,
                    default=str,
                    ensure_ascii=False
                ),
                "```",
                "",
            ])

    lines.extend([
        "## 4. Audit Limitations",
        "",
    ])

    for limitation in report.get("limitations", []):
        lines.append(f"- {safe(limitation)}")

    lines.extend([
        "",
        "---",
        "Generated by LeakGuard AI",
    ])

    return "\n".join(lines)
