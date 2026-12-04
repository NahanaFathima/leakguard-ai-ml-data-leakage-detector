
import pandas as pd

from src.detectors.target_proxy import (
    detect_target_copy,
    detect_target_proxies,
)


def test_detect_target_copy():
    df = pd.DataFrame({
        "study_hours": [5, 2, 8, 3],
        "passed": [1, 0, 1, 0],
        "result_copy": [1, 0, 1, 0]
    })

    findings = detect_target_copy(df, "passed")

    assert len(findings) == 1
    assert findings[0]["column"] == "result_copy"
    assert findings[0]["confidence"] == "CONFIRMED"


def test_no_target_copy():
    df = pd.DataFrame({
        "study_hours": [5, 2, 8, 3],
        "passed": [1, 0, 1, 0]
    })

    findings = detect_target_copy(df, "passed")

    assert findings == []


def test_missing_target():
    df = pd.DataFrame({
        "study_hours": [5, 2, 8]
    })

    try:
        detect_target_copy(df, "passed")
        assert False, "Expected ValueError"
    except ValueError:
        pass

import numpy as np


def test_strong_numeric_proxy():
    df = pd.DataFrame({
        "feature": np.arange(100) * 2 + 5,
        "target": np.arange(100)
    })

    findings = detect_target_proxies(
        df, "target"
    )

    assert len(findings) == 1
    assert findings[0]["column"] == "feature"
    assert findings[0]["confidence"] == "REVIEW"


def test_weak_association():
    rng = np.random.default_rng(42)

    df = pd.DataFrame({
        "feature": rng.normal(size=100),
        "target": rng.normal(size=100)
    })

    findings = detect_target_proxies(
        df, "target"
    )

    assert findings == []


def test_insufficient_samples():
    df = pd.DataFrame({
        "feature": [10, 20, 30],
        "target": [1, 2, 3]
    })

    findings = detect_target_proxies(
        df, "target"
    )

    assert findings == []


def test_constant_feature():
    df = pd.DataFrame({
        "feature": [5] * 30,
        "target": list(range(30))
    })

    findings = detect_target_proxies(
        df, "target"
    )

    assert findings == []


def test_exact_copy_skipped():
    df = pd.DataFrame({
        "feature": list(range(30)),
        "target": list(range(30))
    })

    findings = detect_target_proxies(
        df, "target"
    )

    assert findings == []
