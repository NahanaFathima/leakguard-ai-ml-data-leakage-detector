
import pandas as pd


def detect_train_test_overlap(train_df, test_df, target=None):
    """
    Detect exact feature-row overlap between
    training and testing datasets.
    """

    if train_df.empty or test_df.empty:
        raise ValueError(
            "Train and test datasets cannot be empty."
        )

    if not train_df.columns.is_unique or not test_df.columns.is_unique:
        raise ValueError("Duplicate column names are not allowed.")

    train_features = set(train_df.columns) - {target}
    test_features = set(test_df.columns) - {target}

    if train_features != test_features:
        raise ValueError(
            "Train and test must contain the same feature columns."
        )

    columns = sorted(train_features)

    if not columns:
        raise ValueError("No feature columns available for comparison.")

    # Work on copies and use a consistent column order.
    train = train_df[columns].copy()
    test = test_df[columns].copy()

    # Exact comparison requires consistent data types.
    # Both datasets are expected to follow the same schema.
    for column in columns:
        if train[column].dtype != test[column].dtype:
            raise ValueError(
                f"Column '{column}' has different data types "
                "in train and test."
            )

    # Hash each feature row, excluding its index.
    train_hashes = pd.util.hash_pandas_object(
        train, index=False
    )
    test_hashes = pd.util.hash_pandas_object(
        test, index=False
    )

    # Identify matching hash candidates.
    matching_mask = test_hashes.isin(set(train_hashes))

    # Verify the actual rows to guard against hash collisions.
    candidate_rows = test.loc[matching_mask]
    train_unique = train.drop_duplicates()

    verified_indices = []

    for idx, row in candidate_rows.iterrows():
        row_matches = (
            train_unique.eq(row) |
            (train_unique.isna() & row.isna())
        ).all(axis=1)

        if row_matches.any():
            verified_indices.append(idx)

    overlap_count = len(verified_indices)

    return {
        "issue": "Train/Test Row Overlap",
        "overlap_count": overlap_count,
        "test_rows": len(test_df),
        "overlap_percentage": round(
            overlap_count / len(test_df) * 100, 2
        ),
        "has_overlap": overlap_count > 0,
        "severity": "HIGH" if overlap_count else "NONE",
        "confidence": "CONFIRMED" if overlap_count else "NONE",
        "explanation": (
            f"{overlap_count} of {len(test_df)} test records "
            "have identical feature rows in training data."
        ),
        "suggested_fix": (
    "Review duplicate records across training and testing "
    "datasets. If they represent the same observations, "
    "rebuild the split or apply an appropriate deduplication "
    "policy without modifying the original data."
),
    }

def detect_group_overlap(train_df, test_df, group_column):
    """
    Detect entity IDs shared between training and testing sets.

    Group overlap is a review warning, not automatically
    proof of leakage.
    """

    if train_df.empty or test_df.empty:
        raise ValueError(
            "Train and test datasets cannot be empty."
        )

    if group_column not in train_df.columns:
        raise ValueError(
            f"Group column '{group_column}' missing in training data."
        )

    if group_column not in test_df.columns:
        raise ValueError(
            f"Group column '{group_column}' missing in testing data."
        )

    train_groups = set(
        train_df[group_column].dropna().unique()
    )

    test_groups = set(
        test_df[group_column].dropna().unique()
    )

    shared_groups = train_groups.intersection(test_groups)

    overlap_count = len(shared_groups)

    affected_test_rows = int(
        test_df[group_column].isin(shared_groups).sum()
    )

    return {
        "issue": "Group Overlap",
        "group_column": group_column,
        "overlapping_groups": overlap_count,
        "affected_test_rows": affected_test_rows,
        "test_rows": len(test_df),
        "overlap_percentage": round(
            affected_test_rows / len(test_df) * 100, 2
        ),
        "has_overlap": overlap_count > 0,
        "severity": "MEDIUM" if overlap_count else "NONE",
        "confidence": "REVIEW" if overlap_count else "NONE",
        "explanation": (
            f"{overlap_count} group IDs appear in both "
            "training and testing datasets. "
            "This may cause leakage if the model is expected "
            "to predict for previously unseen groups."
        ),
        "suggested_fix": (
            "Review whether groups must be independent. "
            "If so, consider GroupShuffleSplit or GroupKFold."
        ),
    }
