
import pandas as pd
import numpy as np
from scipy.stats import spearmanr


def detect_target_copy(df, target):
    """
    Identify feature columns that exactly match
    the target column.
    """

    if target not in df.columns:
        raise ValueError(
            f"Target column '{target}' not found."
        )

    findings = []

    for column in df.columns:
        if column == target:
            continue

        # Compare the feature directly with the target.
        matches = (
            df[column].eq(df[target])
            | (df[column].isna() & df[target].isna())
        )

        if matches.all():
            findings.append({
                "column": column,
                "issue": "Direct Target Copy",
                "severity": "HIGH",
                "confidence": "CONFIRMED",
                "explanation": (
                    f"The column '{column}' exactly matches "
                    f"the target '{target}' in every row. "
                    "This may expose the answer during training."
                ),
                "suggested_fix": (
                    "Review whether the feature is available "
                    "at prediction time. Remove it if it "
                    "reveals the target."
                ),
            })

    return findings


def detect_target_proxies(
    df,
    target,
    correlation_threshold=0.95,
    min_samples=20
):
    """
    Detect numeric features strongly associated
    with the target using Spearman correlation.
    """

    if target not in df.columns:
        raise ValueError("Target column not found.")

    if not 0 < correlation_threshold <= 1:
        raise ValueError("Invalid correlation threshold.")

    if min_samples < 3:
        raise ValueError("min_samples must be at least 3.")

    findings = []

    target_values = pd.to_numeric(
        df[target], errors="coerce"
    )

    if target_values.nunique(dropna=True) < 2:
        return findings

    for column in df.columns:

        if column == target:
            continue

        if not pd.api.types.is_numeric_dtype(df[column]):
            continue

        feature_values = pd.to_numeric(
            df[column], errors="coerce"
        )

        valid = (
            feature_values.notna()
            & target_values.notna()
            & np.isfinite(feature_values)
            & np.isfinite(target_values)
        )

        x = feature_values[valid]
        y = target_values[valid]

        if len(x) < min_samples:
            continue

        if x.nunique() < 2 or y.nunique() < 2:
            continue

        if x.equals(y):
            continue

        correlation, _ = spearmanr(x, y)

        if not np.isfinite(correlation):
            continue

        if abs(correlation) >= correlation_threshold:
            findings.append({
                "issue": "Strong Target Association",
                "column": column,
                "severity": "MEDIUM",
                "confidence": "REVIEW",
                "explanation": (
                    f"The feature '{column}' has a strong "
                    f"Spearman correlation ({correlation:.3f}) "
                    f"with target '{target}'. "
                    "Correlation alone does not prove leakage."
                ),
                "suggested_fix": (
                    "Check whether this feature is available "
                    "at prediction time. Do not automatically "
                    "remove it."
                ),
                "correlation": round(float(correlation), 4),
                "sample_count": int(len(x)),
                "method": "Spearman rank correlation"
            })

    return findings
