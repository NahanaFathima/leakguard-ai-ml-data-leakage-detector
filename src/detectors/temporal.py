
import pandas as pd


def detect_temporal_leakage(train_df, test_df, timestamp_column):
    """
    Check chronological ordering of train/test datasets.

    This check is intended for forecasting tasks where
    training observations must precede test observations.
    """

    if timestamp_column not in train_df.columns:
        raise ValueError("Timestamp missing from training data.")

    if timestamp_column not in test_df.columns:
        raise ValueError("Timestamp missing from testing data.")

    if train_df.empty or test_df.empty:
        raise ValueError("Train and test datasets cannot be empty.")

    train_dates = pd.to_datetime(
        train_df[timestamp_column],
        errors="raise"
    )

    test_dates = pd.to_datetime(
        test_df[timestamp_column],
        errors="raise"
    )

    if train_dates.isna().any() or test_dates.isna().any():
        raise ValueError("Timestamp column contains missing dates.")

    latest_train = train_dates.max()
    earliest_test = test_dates.min()

    has_overlap = latest_train >= earliest_test

    return {
        "issue": "Temporal Split Leakage",
        "column": timestamp_column,
        "severity": "HIGH" if has_overlap else "NONE",
        "confidence": "REVIEW" if has_overlap else "NONE",
        "has_overlap": bool(has_overlap),
        "explanation": (
            "Training data contains timestamps that are "
            "equal to or later than testing timestamps."
            if has_overlap else
            "Training data precedes the testing period."
        ),
        "suggested_fix": (
            "Review the prediction timeline. For forecasting, "
            "use chronological splitting with an appropriate "
            "gap when needed."
        ),
        "latest_train_timestamp": str(latest_train),
        "earliest_test_timestamp": str(earliest_test),
    }
