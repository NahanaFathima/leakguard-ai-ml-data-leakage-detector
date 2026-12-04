
import pandas as pd
import pytest
from src.fix_engine import create_group_aware_split
from src.fix_engine import apply_column_fixes
from src.fix_engine import create_chronological_split
from src.fix_engine import create_duplicate_safe_split

@pytest.fixture
def sample_data():
    return pd.DataFrame({
        "study_hours": [5, 2, 8],
        "attendance": [85, 60, 95],
        "passed": [1, 0, 1],
        "result_copy": [1, 0, 1],
    })


def test_remove_approved_column(sample_data):
    corrected, manifest = apply_column_fixes(
        sample_data,
        target="passed",
        approved_columns=["result_copy"],
    )

    assert "result_copy" not in corrected.columns
    assert "passed" in corrected.columns
    assert manifest["removed_columns"] == ["result_copy"]


def test_original_unchanged(sample_data):
    original = sample_data.copy(deep=True)

    apply_column_fixes(
        sample_data,
        "passed",
        ["result_copy"]
    )

    pd.testing.assert_frame_equal(sample_data, original)


def test_target_protected(sample_data):
    with pytest.raises(ValueError):
        apply_column_fixes(
            sample_data,
            "passed",
            ["passed"]
        )


def test_unknown_column_rejected(sample_data):
    with pytest.raises(ValueError):
        apply_column_fixes(
            sample_data,
            "passed",
            ["unknown_column"]
        )


def test_no_approval_means_no_changes(sample_data):
    corrected, manifest = apply_column_fixes(
        sample_data,
        "passed",
        []
    )

    pd.testing.assert_frame_equal(corrected, sample_data)
    assert manifest["removed_columns"] == []


def test_cannot_remove_every_feature(sample_data):
    with pytest.raises(ValueError):
        apply_column_fixes(
            sample_data,
            "passed",
            ["study_hours", "attendance", "result_copy"]
        )

def test_group_split_has_no_shared_groups():
    df = pd.DataFrame({
        "customer_id": [
            "C101", "C101",
            "C102", "C102",
            "C103", "C103",
            "C104", "C104"
        ],
        "purchases": [5, 7, 2, 4, 8, 9, 3, 6],
        "target": [1, 1, 0, 0, 1, 1, 0, 0]
    })

    train, test, manifest = create_group_aware_split(
        df,
        target="target",
        group_column="customer_id"
    )

    assert set(train["customer_id"]).isdisjoint(
        set(test["customer_id"])
    )
    assert manifest["shared_groups"] == 0
    assert len(train) + len(test) == len(df)


def test_group_split_preserves_original():
    df = pd.DataFrame({
        "customer_id": ["C101", "C102", "C103", "C104"],
        "target": [1, 0, 1, 0]
    })

    original = df.copy(deep=True)

    create_group_aware_split(
        df, "target", "customer_id"
    )

    pd.testing.assert_frame_equal(df, original)


def test_group_split_reproducible():
    df = pd.DataFrame({
        "customer_id": [
            "C101", "C102", "C103",
            "C104", "C105", "C106"
        ],
        "target": [1, 0, 1, 0, 1, 0]
    })

    train1, test1, _ = create_group_aware_split(
        df, "target", "customer_id", random_state=42
    )

    train2, test2, _ = create_group_aware_split(
        df, "target", "customer_id", random_state=42
    )

    pd.testing.assert_frame_equal(train1, train2)
    pd.testing.assert_frame_equal(test1, test2)


def test_group_split_rejects_missing_column():
    df = pd.DataFrame({
        "customer_id": ["C101", "C102"],
        "target": [1, 0]
    })

    with pytest.raises(ValueError):
        create_group_aware_split(
            df, "target", "missing_id"
        )


def test_group_split_rejects_single_group():
    df = pd.DataFrame({
        "customer_id": ["C101", "C101", "C101"],
        "target": [1, 0, 1]
    })

    with pytest.raises(ValueError):
        create_group_aware_split(
            df, "target", "customer_id"
        )

def test_chronological_split_order():
    df = pd.DataFrame({
        "date": pd.date_range(
            "2026-01-01", periods=12
        ).astype(str),
        "sales": list(range(100, 112)),
        "target": [0, 1] * 6,
    })

    train, test, manifest = create_chronological_split(
        df, "target", "date", test_size=0.25
    )

    assert pd.to_datetime(train["date"]).max() < (
        pd.to_datetime(test["date"]).min()
    )
    assert len(train) + len(test) == len(df)
    assert manifest["action"] == "chronological_split"


def test_chronological_split_gap():
    df = pd.DataFrame({
        "date": pd.date_range(
            "2026-01-01", periods=10
        ).astype(str),
        "target": [0, 1] * 5,
    })

    train, test, manifest = create_chronological_split(
        df, "target", "date",
        test_size=0.2, gap=2
    )

    assert len(train) == 6
    assert len(test) == 2
    assert manifest["excluded_rows"] == 2
    assert manifest["gap_periods"] == 2


def test_chronological_split_original_unchanged():
    df = pd.DataFrame({
        "date": [
            "2026-01-03", "2026-01-01",
            "2026-01-04", "2026-01-02"
        ],
        "target": [1, 0, 1, 0],
    })

    original = df.copy(deep=True)

    create_chronological_split(
        df, "target", "date"
    )

    pd.testing.assert_frame_equal(df, original)


def test_chronological_split_keeps_equal_dates_together():
    df = pd.DataFrame({
        "date": [
            "2026-01-01", "2026-01-01",
            "2026-01-02", "2026-01-02",
            "2026-01-03", "2026-01-03",
            "2026-01-04", "2026-01-04"
        ],
        "target": [0, 1] * 4,
    })

    train, test, _ = create_chronological_split(
        df, "target", "date", test_size=0.25
    )

    assert set(train["date"]).isdisjoint(
        set(test["date"])
    )


def test_chronological_split_invalid_gap():
    df = pd.DataFrame({
        "date": [
            "2026-01-01", "2026-01-02",
            "2026-01-03"
        ],
        "target": [0, 1, 0],
    })

    with pytest.raises(ValueError):
        create_chronological_split(
            df, "target", "date",
            test_size=0.5, gap=3
        )

def test_duplicate_safe_split_no_overlap():
    df = pd.DataFrame({
        "hours": [5, 2, 5, 8, 3, 7],
        "attendance": [85, 60, 85, 95, 70, 90],
        "passed": [1, 0, 1, 1, 0, 1]
    })

    train, test, manifest = create_duplicate_safe_split(
        df, "passed"
    )

    train_features = set(
        map(tuple, train[["hours", "attendance"]].to_numpy())
    )
    test_features = set(
        map(tuple, test[["hours", "attendance"]].to_numpy())
    )

    assert train_features.isdisjoint(test_features)
    assert manifest["shared_feature_groups"] == 0


def test_duplicate_safe_split_preserves_rows():
    df = pd.DataFrame({
        "feature": [1, 2, 2, 3, 4, 5],
        "target": [0, 1, 1, 0, 1, 0]
    })

    train, test, manifest = create_duplicate_safe_split(
        df, "target"
    )

    assert len(train) + len(test) == len(df)
    assert manifest["rows_preserved"] is True
    assert manifest["duplicate_feature_rows"] == 1


def test_duplicate_safe_split_original_unchanged():
    df = pd.DataFrame({
        "feature": [1, 2, 3, 4],
        "target": [0, 1, 0, 1]
    })

    original = df.copy(deep=True)

    create_duplicate_safe_split(df, "target")

    pd.testing.assert_frame_equal(df, original)


def test_duplicate_safe_split_missing_values():
    df = pd.DataFrame({
        "feature": [1.0, None, None, 3.0, 4.0],
        "target": [0, 1, 1, 0, 1]
    })

    train, test, _ = create_duplicate_safe_split(
        df, "target"
    )

    # Both records with missing feature values
    # must remain in the same partition.
    assert (
        train["feature"].isna().sum() == 2
        or test["feature"].isna().sum() == 2
    )


def test_duplicate_safe_split_single_group():
    df = pd.DataFrame({
        "feature": [5, 5, 5],
        "target": [1, 1, 1]
    })

    with pytest.raises(ValueError):
        create_duplicate_safe_split(df, "target")
