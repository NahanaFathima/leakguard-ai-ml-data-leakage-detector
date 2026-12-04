
import pandas as pd
import pytest

from src.detectors.overlap import (
    detect_train_test_overlap,
    detect_group_overlap,
)

def test_detect_overlap():
    train = pd.DataFrame({
        "hours": [5, 2, 8],
        "attendance": [85, 60, 95],
        "passed": [1, 0, 1],
    })

    test = pd.DataFrame({
        "hours": [5, 3],
        "attendance": [85, 70],
        "passed": [1, 0],
    })

    result = detect_train_test_overlap(
        train, test, target="passed"
    )

    assert result["has_overlap"] is True
    assert result["overlap_count"] == 1
    assert result["overlap_percentage"] == 50.0


def test_no_overlap():
    train = pd.DataFrame({
        "hours": [5, 2],
        "passed": [1, 0]
    })

    test = pd.DataFrame({
        "hours": [8, 3],
        "passed": [1, 0]
    })

    result = detect_train_test_overlap(
        train, test, target="passed"
    )

    assert result["has_overlap"] is False
    assert result["overlap_count"] == 0


def test_reordered_columns():
    train = pd.DataFrame({
        "hours": [5, 2],
        "attendance": [85, 60],
        "passed": [1, 0]
    })

    test = pd.DataFrame({
        "attendance": [85],
        "passed": [1],
        "hours": [5]
    })

    result = detect_train_test_overlap(
        train, test, target="passed"
    )

    assert result["overlap_count"] == 1


def test_empty_test_dataset():
    train = pd.DataFrame({
        "hours": [5],
        "passed": [1]
    })

    test = pd.DataFrame({
        "hours": [],
        "passed": []
    })

    with pytest.raises(ValueError):
        detect_train_test_overlap(
            train, test, target="passed"
        )

def test_detect_group_overlap():
    train = pd.DataFrame({
        "customer_id": ["C101", "C102", "C103"],
        "purchases": [5, 2, 8]
    })

    test = pd.DataFrame({
        "customer_id": ["C101", "C104"],
        "purchases": [7, 3]
    })

    result = detect_group_overlap(
        train, test, "customer_id"
    )

    assert result["has_overlap"] is True
    assert result["overlapping_groups"] == 1
    assert result["affected_test_rows"] == 1
    assert result["overlap_percentage"] == 50.0
    assert result["confidence"] == "REVIEW"


def test_no_group_overlap():
    train = pd.DataFrame({
        "customer_id": ["C101", "C102"],
        "purchases": [5, 2]
    })

    test = pd.DataFrame({
        "customer_id": ["C103", "C104"],
        "purchases": [8, 3]
    })

    result = detect_group_overlap(
        train, test, "customer_id"
    )

    assert result["has_overlap"] is False
    assert result["overlapping_groups"] == 0


def test_missing_group_column():
    train = pd.DataFrame({
        "customer_id": ["C101", "C102"]
    })

    test = pd.DataFrame({
        "other_id": ["C101", "C103"]
    })

    with pytest.raises(ValueError):
        detect_group_overlap(
            train, test, "customer_id"
        )


def test_repeated_group_in_test():
    train = pd.DataFrame({
        "customer_id": ["C101", "C102"]
    })

    test = pd.DataFrame({
        "customer_id": ["C101", "C101", "C103"]
    })

    result = detect_group_overlap(
        train, test, "customer_id"
    )

    assert result["overlapping_groups"] == 1
    assert result["affected_test_rows"] == 2
    assert result["overlap_percentage"] == 66.67
