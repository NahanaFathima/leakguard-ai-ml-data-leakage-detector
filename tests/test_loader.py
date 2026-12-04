
import pandas as pd
import pytest

from src.loader import validate_dataset


def test_valid_dataset():
    df = pd.DataFrame({
        "feature": [1, 2, 3],
        "target": [0, 1, 0]
    })

    result = validate_dataset(df, target="target")

    assert result.equals(df)


def test_empty_dataset():
    df = pd.DataFrame()

    with pytest.raises(ValueError):
        validate_dataset(df)


def test_missing_target_column():
    df = pd.DataFrame({
        "feature": [1, 2],
        "target": [0, 1]
    })

    with pytest.raises(ValueError):
        validate_dataset(df, target="missing")


def test_all_missing_target():
    df = pd.DataFrame({
        "feature": [1, 2, 3],
        "target": [None, None, None]
    })

    with pytest.raises(ValueError):
        validate_dataset(df, target="target")
