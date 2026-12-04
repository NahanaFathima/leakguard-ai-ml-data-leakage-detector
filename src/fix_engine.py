
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit
import math

def apply_column_fixes(df, target, approved_columns):
    """
    Remove explicitly approved feature columns.

    The original dataset is never modified.
    """

    if not isinstance(df, pd.DataFrame):
        raise ValueError("Input must be a DataFrame.")

    if target not in df.columns:
        raise ValueError("Target column not found.")

    if not df.columns.is_unique:
        raise ValueError("Duplicate column names are not supported.")

    if df.empty:
        raise ValueError("Dataset cannot be empty.")

    if not isinstance(approved_columns, (list, tuple)):
        raise ValueError("Approved columns must be a list or tuple.")

    if len(approved_columns) != len(set(approved_columns)):
        raise ValueError("Duplicate approved columns are not allowed.")

    for column in approved_columns:
        if not isinstance(column, str):
            raise ValueError("Column names must be strings.")

        if column == target:
            raise ValueError("Target column cannot be removed.")

        if column not in df.columns:
            raise ValueError(
                f"Column '{column}' does not exist."
            )

    if len(df.columns) - len(approved_columns) < 2:
        raise ValueError(
            "At least one feature and the target must remain."
        )

    # Never alter the original DataFrame.
    corrected_df = df.copy(deep=True)

    corrected_df = corrected_df.drop(
        columns=list(approved_columns)
    )

    fix_manifest = {
        "action": "remove_columns",
        "removed_columns": list(approved_columns),
        "target_preserved": target,
        "original_column_count": len(df.columns),
        "corrected_column_count": len(corrected_df.columns),
        "original_row_count": len(df),
        "corrected_row_count": len(corrected_df),
    }

    return corrected_df, fix_manifest

def create_group_aware_split(
    df,
    target,
    group_column,
    test_size=0.25,
    random_state=42
):
    """
    Create train/test partitions without shared group IDs.

    Original dataset remains unchanged.
    """

    if not isinstance(df, pd.DataFrame):
        raise ValueError("Input must be a DataFrame.")

    if df.empty:
        raise ValueError("Dataset cannot be empty.")

    if not df.columns.is_unique:
        raise ValueError("Duplicate columns are not supported.")

    if target not in df.columns:
        raise ValueError("Target column not found.")

    if group_column not in df.columns:
        raise ValueError("Group column not found.")

    if group_column == target:
        raise ValueError(
            "Group column cannot be the target."
        )

    if not 0 < test_size < 1:
        raise ValueError(
            "test_size must be between 0 and 1."
        )

    if df[group_column].isna().any():
        raise ValueError(
            "Group column contains missing values."
        )

    groups = df[group_column]

    if groups.nunique() < 2:
        raise ValueError(
            "At least two distinct groups are required."
        )

    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=test_size,
        random_state=random_state
    )

    train_idx, test_idx = next(
        splitter.split(
            df,
            y=df[target],
            groups=groups
        )
    )

    # Preserve the original dataset.
    train_df = df.iloc[train_idx].copy().reset_index(
        drop=True
    )

    test_df = df.iloc[test_idx].copy().reset_index(
        drop=True
    )

    # Confirm groups are disjoint.
    train_groups = set(train_df[group_column])
    test_groups = set(test_df[group_column])

    shared_groups = train_groups.intersection(test_groups)

    if shared_groups:
        raise RuntimeError(
            "Group separation validation failed."
        )

    split_manifest = {
        "action": "group_aware_split",
        "group_column": group_column,
        "target": target,
        "requested_test_size": test_size,
        "random_state": random_state,
        "original_rows": len(df),
        "training_rows": len(train_df),
        "testing_rows": len(test_df),
        "training_groups": len(train_groups),
        "testing_groups": len(test_groups),
        "shared_groups": 0,
    }

    return train_df, test_df, split_manifest

def create_chronological_split(
    df,
    target,
    timestamp_column,
    test_size=0.25,
    gap=0
):
    """
    Create chronological train/test partitions.

    gap represents the number of distinct timestamp
    periods excluded between training and testing.

    Identical timestamps remain in the same partition.
    The original DataFrame is never modified.
    """

    if not isinstance(df, pd.DataFrame):
        raise ValueError("Input must be a DataFrame.")

    if df.empty:
        raise ValueError("Dataset cannot be empty.")

    if not df.columns.is_unique:
        raise ValueError("Duplicate columns are not supported.")

    if target not in df.columns:
        raise ValueError("Target column not found.")

    if timestamp_column not in df.columns:
        raise ValueError("Timestamp column not found.")

    if timestamp_column == target:
        raise ValueError(
            "Timestamp column cannot be the target."
        )

    if not 0 < test_size < 1:
        raise ValueError(
            "test_size must be between 0 and 1."
        )

    if type(gap) is not int or gap < 0:
        raise ValueError(
            "gap must be a non-negative integer."
        )

    try:
        dates = pd.to_datetime(
            df[timestamp_column],
            errors="raise"
        )
    except (ValueError, TypeError, OverflowError) as error:
        raise ValueError(
            "Timestamp column contains invalid dates."
        ) from error

    if dates.isna().any():
        raise ValueError(
            "Timestamp column contains missing dates."
        )

    working = df.copy(deep=True)
    working["_split_timestamp"] = dates.to_numpy()

    # Prevent collision with our temporary column.
    if "_split_timestamp" in df.columns:
        raise ValueError(
            "Reserved column name '_split_timestamp' exists."
        )

    working = working.sort_values(
        "_split_timestamp",
        kind="stable"
    )

    # Split by distinct timestamps, not individual rows.
    unique_dates = working[
        "_split_timestamp"
    ].drop_duplicates().tolist()

    n_periods = len(unique_dates)

    if n_periods < 2:
        raise ValueError(
            "At least two distinct timestamps are required."
        )

    n_test = max(
        1,
        math.ceil(n_periods * test_size)
    )

    train_end = n_periods - n_test - gap
    test_start = n_periods - n_test

    if train_end < 1:
        raise ValueError(
            "Not enough timestamp periods for the "
            "requested test size and gap."
        )

    train_dates = set(unique_dates[:train_end])
    test_dates = set(unique_dates[test_start:])

    train_df = working[
        working["_split_timestamp"].isin(train_dates)
    ].drop(columns=["_split_timestamp"]).reset_index(
        drop=True
    )

    test_df = working[
        working["_split_timestamp"].isin(test_dates)
    ].drop(columns=["_split_timestamp"]).reset_index(
        drop=True
    )

    if train_df.empty or test_df.empty:
        raise RuntimeError(
            "Chronological split produced an empty partition."
        )

    latest_train = unique_dates[train_end - 1]
    earliest_test = unique_dates[test_start]

    if latest_train >= earliest_test:
        raise RuntimeError(
            "Chronological separation validation failed."
        )

    manifest = {
        "action": "chronological_split",
        "target": target,
        "timestamp_column": timestamp_column,
        "requested_test_size": test_size,
        "gap_periods": gap,
        "original_rows": len(df),
        "training_rows": len(train_df),
        "testing_rows": len(test_df),
        "excluded_rows": (
            len(df) - len(train_df) - len(test_df)
        ),
        "latest_train_timestamp": str(latest_train),
        "earliest_test_timestamp": str(earliest_test),
    }

    return train_df, test_df, manifest

def create_duplicate_safe_split(
    df,
    target,
    test_size=0.25,
    random_state=42
):
    """
    Create train/test datasets without identical
    feature records appearing across partitions.

    Preserve all rows and the original dataset.
    """

    if not isinstance(df, pd.DataFrame):
        raise ValueError("Input must be a DataFrame.")

    if df.empty:
        raise ValueError("Dataset cannot be empty.")

    if not df.columns.is_unique:
        raise ValueError("Duplicate column names are not allowed.")

    if target not in df.columns:
        raise ValueError("Target column not found.")

    if not 0 < test_size < 1:
        raise ValueError("test_size must be between 0 and 1.")

    feature_columns = [
        col for col in df.columns if col != target
    ]

    if not feature_columns:
        raise ValueError("At least one feature is required.")

    # Assign the same group to identical feature rows.
    # Missing values are included in the grouping.
    try:
        groups = df.groupby(
            feature_columns,
            dropna=False,
            sort=False
        ).ngroup()
    except (TypeError, ValueError) as error:
        raise ValueError(
            "Feature columns must contain supported "
            "scalar values for duplicate grouping."
        ) from error

    unique_groups = groups.nunique()

    if unique_groups < 2:
        raise ValueError(
            "At least two distinct feature records "
            "are required."
        )

    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=test_size,
        random_state=random_state
    )

    train_idx, test_idx = next(
        splitter.split(
            df,
            y=df[target],
            groups=groups
        )
    )

    train_df = df.iloc[train_idx].copy().reset_index(
        drop=True
    )

    test_df = df.iloc[test_idx].copy().reset_index(
        drop=True
    )

    train_groups = set(groups.iloc[train_idx])
    test_groups = set(groups.iloc[test_idx])

    if not train_groups.isdisjoint(test_groups):
        raise RuntimeError(
            "Duplicate-safe separation failed."
        )

    manifest = {
        "action": "duplicate_safe_split",
        "target": target,
        "requested_test_size": test_size,
        "random_state": random_state,
        "original_rows": len(df),
        "training_rows": len(train_df),
        "testing_rows": len(test_df),
        "unique_feature_groups": int(unique_groups),
        "duplicate_feature_rows": int(
            len(df) - unique_groups
        ),
        "shared_feature_groups": 0,
        "rows_preserved": (
            len(train_df) + len(test_df) == len(df)
        ),
    }

    return train_df, test_df, manifest
