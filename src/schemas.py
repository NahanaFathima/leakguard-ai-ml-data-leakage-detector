
from typing import Any, TypedDict


class LeakageFinding(TypedDict):
    issue: str
    column: str | None
    severity: str
    confidence: str
    explanation: str
    suggested_fix: str
    evidence: dict[str, Any]


def standardize_finding(
    result: dict,
    column: str | None = None
) -> LeakageFinding:
    """Convert a detector result into a common format."""

    severity = result.get("severity", "MEDIUM")
    confidence = result.get("confidence", "REVIEW")

    if severity not in {"HIGH", "MEDIUM", "LOW", "NONE"}:
        raise ValueError("Invalid severity.")

    if confidence not in {"CONFIRMED", "REVIEW", "NONE"}:
        raise ValueError("Invalid confidence.")

    # Extra detector fields become supporting evidence.
    standard_fields = {
        "issue",
        "column",
        "severity",
        "confidence",
        "explanation",
        "suggested_fix",
    }

    evidence = {
        key: value
        for key, value in result.items()
        if key not in standard_fields
    }

    return {
        "issue": result["issue"],
        "column": result.get("column", column),
        "severity": severity,
        "confidence": confidence,
        "explanation": result.get("explanation", ""),
        "suggested_fix": result.get("suggested_fix", ""),
        "evidence": evidence,
    }


def standardize_results(results):
    """Normalize one result or a list of results."""

    if isinstance(results, dict):
        results = [results]

    findings = []

    for result in results:
        # No issue was detected.
        if result.get("has_overlap") is False:
            continue

        if result.get("confidence") == "NONE":
            continue

        findings.append(standardize_finding(result))

    return findings
