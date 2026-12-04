
import numpy as np
import pandas as pd
import pytest

from src.evaluator import evaluate_classification
from src.evaluator import evaluate_regression
from src.evaluator import compare_leakage_impact

@pytest.fixture
def classification_data():
    rng = np.random.default_rng(42)

    df = pd.DataFrame({
        "study_hours": np.arange(1, 81),
        "attendance": rng.integers(50, 100, 80),
    })

    df["passed"] = (
        df["study_hours"] > 40
    ).astype(int)

    df["result_copy"] = df["passed"]

    train = pd.concat([
        df.iloc[:30],
        df.iloc[40:70],
    ], ignore_index=True)

    test = pd.concat([
        df.iloc[30:40],
        df.iloc[70:80],
    ], ignore_index=True)

    return train, test


def test_classifier_returns_metrics(classification_data):
    train, test = classification_data

    metrics, model = evaluate_classification(
        train, test,
        target="passed",
        excluded_columns=["result_copy"]
    )

    assert 0 <= metrics["accuracy"] <= 1
    assert 0 <= metrics["f1_weighted"] <= 1
    assert metrics["model"] == "Logistic Regression"
    assert model is not None


def test_leakage_feature_excluded(classification_data):
    train, test = classification_data

    metrics, _ = evaluate_classification(
        train, test,
        "passed",
        excluded_columns=["result_copy"]
    )

    assert "result_copy" not in metrics["features_used"]
    assert "passed" not in metrics["features_used"]


def test_original_data_unchanged(classification_data):
    train, test = classification_data

    original_train = train.copy(deep=True)
    original_test = test.copy(deep=True)

    evaluate_classification(
        train, test, "passed", ["result_copy"]
    )

    pd.testing.assert_frame_equal(train, original_train)
    pd.testing.assert_frame_equal(test, original_test)


def test_missing_target_rejected(classification_data):
    train, test = classification_data

    with pytest.raises(ValueError):
        evaluate_classification(
            train, test, "unknown_target"
        )


def test_single_class_training_rejected():
    train = pd.DataFrame({
        "feature": [1, 2, 3],
        "target": [1, 1, 1]
    })

    test = pd.DataFrame({
        "feature": [4, 5],
        "target": [0, 1]
    })

    with pytest.raises(ValueError):
        evaluate_classification(
            train, test, "target"
        )


@pytest.fixture
def regression_data():
    rng = np.random.default_rng(42)

    df = pd.DataFrame({
        "study_hours": np.arange(1, 101),
        "attendance": rng.integers(50, 100, 100),
    })

    df["final_score"] = (
        df["study_hours"] * 0.7
        + df["attendance"] * 0.2
        + rng.normal(0, 3, 100)
    )

    df["score_copy"] = df["final_score"]

    train = df.iloc[:80].copy()
    test = df.iloc[80:].copy()

    return train, test


def test_regression_returns_metrics(regression_data):
    train, test = regression_data

    metrics, model = evaluate_regression(
        train,
        test,
        target="final_score",
        excluded_columns=["score_copy"],
    )

    assert metrics["mae"] >= 0
    assert metrics["rmse"] >= 0
    assert metrics["model"] == "Ridge Regression"
    assert model is not None


def test_regression_excludes_leakage(regression_data):
    train, test = regression_data

    metrics, _ = evaluate_regression(
        train,
        test,
        "final_score",
        ["score_copy"]
    )

    assert "score_copy" not in metrics["features_used"]
    assert "final_score" not in metrics["features_used"]


def test_regression_preserves_original(regression_data):
    train, test = regression_data

    original_train = train.copy(deep=True)
    original_test = test.copy(deep=True)

    evaluate_regression(
        train, test, "final_score", ["score_copy"]
    )

    pd.testing.assert_frame_equal(train, original_train)
    pd.testing.assert_frame_equal(test, original_test)


def test_regression_missing_target(regression_data):
    train, test = regression_data

    with pytest.raises(ValueError):
        evaluate_regression(
            train, test, "unknown_target"
        )


def test_regression_invalid_target():
    train = pd.DataFrame({
        "feature": [1, 2, 3, 4],
        "target": ["a", "b", "c", "d"]
    })

    test = pd.DataFrame({
        "feature": [5, 6],
        "target": ["e", "f"]
    })

    with pytest.raises(ValueError):
        evaluate_regression(
            train, test, "target"
        )


def test_classification_leakage_comparison(
    classification_data
):
    train, test = classification_data

    result = compare_leakage_impact(
        train,
        test,
        target="passed",
        leakage_columns=["result_copy"],
        task_type="Classification",
    )

    assert result["comparison_metric"] == "f1_weighted"
    assert result["same_holdout"] is True

    assert "result_copy" in (
        result["leaky_model"]["metrics"]["features_used"]
    )

    assert "result_copy" not in (
        result["repaired_model"]["metrics"]["features_used"]
    )


def test_regression_leakage_comparison(regression_data):
    train, test = regression_data

    result = compare_leakage_impact(
        train,
        test,
        target="final_score",
        leakage_columns=["score_copy"],
        task_type="Regression",
    )

    assert result["comparison_metric"] == "mae"
    assert result["leaky_model"]["metrics"]["mae"] >= 0
    assert result["repaired_model"]["metrics"]["mae"] >= 0


def test_comparison_preserves_original_data(
    classification_data
):
    train, test = classification_data

    original_train = train.copy(deep=True)
    original_test = test.copy(deep=True)

    compare_leakage_impact(
        train, test, "passed", ["result_copy"]
    )

    pd.testing.assert_frame_equal(
        train, original_train
    )

    pd.testing.assert_frame_equal(
        test, original_test
    )


def test_comparison_rejects_target_as_leakage(
    classification_data
):
    train, test = classification_data

    with pytest.raises(ValueError):
        compare_leakage_impact(
            train,
            test,
            "passed",
            ["passed"],
        )


def test_comparison_rejects_missing_leakage_feature(
    classification_data
):
    train, test = classification_data

    with pytest.raises(ValueError):
        compare_leakage_impact(
            train,
            test,
            "passed",
            ["unknown_feature"],
        )
