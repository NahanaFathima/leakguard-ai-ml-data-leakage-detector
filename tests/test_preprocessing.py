
import pytest

from src.detectors.preprocessing import (
    detect_preprocessing_leakage
)


def test_fit_before_split():
    recipe = {
        "steps": [
            {
                "operation": "fit",
                "transformer": "StandardScaler",
                "data": "all"
            },
            {"operation": "split"}
        ]
    }

    findings = detect_preprocessing_leakage(recipe)

    assert len(findings) == 1
    assert findings[0]["severity"] == "HIGH"
    assert findings[0]["confidence"] == "CONFIRMED"


def test_safe_preprocessing():
    recipe = {
        "steps": [
            {"operation": "split"},
            {
                "operation": "fit",
                "transformer": "StandardScaler",
                "data": "train"
            }
        ]
    }

    findings = detect_preprocessing_leakage(recipe)

    assert findings == []


def test_fit_on_test_data():
    recipe = {
        "steps": [
            {"operation": "split"},
            {
                "operation": "fit",
                "transformer": "SimpleImputer",
                "data": "test"
            }
        ]
    }

    findings = detect_preprocessing_leakage(recipe)

    assert len(findings) == 1


def test_fit_on_all_data_after_split():
    recipe = {
        "steps": [
            {"operation": "split"},
            {
                "operation": "fit",
                "transformer": "StandardScaler",
                "data": "all"
            }
        ]
    }

    findings = detect_preprocessing_leakage(recipe)

    assert len(findings) == 1


def test_invalid_recipe():
    recipe = {"steps": []}

    with pytest.raises(ValueError):
        detect_preprocessing_leakage(recipe)
