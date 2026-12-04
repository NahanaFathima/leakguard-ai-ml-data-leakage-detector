
import pandas as pd


SUSPICIOUS_KEYWORDS = [
    "approved_at",
    "approval_date",
    "outcome_date",
    "final_result",
    "status_after",
    "discharge_date",
    "payment_completed",
    "target_encoded",
]

ID_KEYWORDS = [
    "customer_id",
    "patient_id",
    "student_id",
    "user_id",
    "device_id",
]


def detect_metadata_leakage(df, target):
    """
    Identify suspicious metadata columns.

    Column names alone do not prove leakage.
    All findings require user review.
    """

    if target not in df.columns:
        raise ValueError("Target column not found.")

    findings = []

    for column in df.columns:

        if column == target:
            continue

        column_lower = column.lower().strip()

        # Detect suspicious post-outcome features
        if any(
            keyword in column_lower
            for keyword in SUSPICIOUS_KEYWORDS
        ):
            findings.append({
                "issue": "Potential Post-Outcome Leakage",
                "column": column,
                "severity": "MEDIUM",
                "confidence": "REVIEW",
                "explanation": (
                    f"The column '{column}' may contain "
                    "information generated after the "
                    "prediction outcome."
                ),
                "suggested_fix": (
                    "Verify whether this feature is available "
                    "at prediction time. Exclude it if it "
                    "contains future or post-outcome information."
                ),
            })

        # Detect potential entity identifiers
        elif any(
            keyword in column_lower
            for keyword in ID_KEYWORDS
        ):
            findings.append({
                "issue": "Potential Identifier Leakage",
                "column": column,
                "severity": "LOW",
                "confidence": "REVIEW",
                "explanation": (
                    f"The column '{column}' appears to be "
                    "an identifier. It may allow the model "
                    "to memorize entity-specific information."
                ),
                "suggested_fix": (
                    "Review whether the identifier is necessary. "
                    "Consider a group-aware evaluation strategy "
                    "when predicting for unseen entities."
                ),
            })

    return findings
