
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    OneHotEncoder,
    StandardScaler,
)
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

def evaluate_classification(
    train_df,
    test_df,
    target,
    excluded_columns=None,
):
    """
    Train and evaluate a classification baseline.

    Uses existing train/test partitions.
    Fits preprocessing on training data only.
    """

    excluded_columns = excluded_columns or []

    if not isinstance(train_df, pd.DataFrame):
        raise ValueError("Training data must be a DataFrame.")

    if not isinstance(test_df, pd.DataFrame):
        raise ValueError("Testing data must be a DataFrame.")

    if train_df.empty or test_df.empty:
        raise ValueError("Train and test cannot be empty.")

    if not train_df.columns.is_unique or not test_df.columns.is_unique:
        raise ValueError("Duplicate column names are not supported.")

    if target not in train_df or target not in test_df:
        raise ValueError("Target column missing.")

    if target in excluded_columns:
        raise ValueError("Cannot exclude the target column.")

    if len(excluded_columns) != len(set(excluded_columns)):
        raise ValueError("Duplicate excluded columns.")

    features = [
        col for col in train_df.columns
        if col != target and col not in excluded_columns
    ]

    if not features:
        raise ValueError("No features available.")

    if not set(features).issubset(test_df.columns):
        raise ValueError("Testing data is missing features.")

    if train_df[target].isna().any() or test_df[target].isna().any():
        raise ValueError("Target contains missing values.")

    X_train = train_df[features].copy()
    X_test = test_df[features].copy()

    y_train = train_df[target].copy()
    y_test = test_df[target].copy()

    if y_train.nunique() < 2:
        raise ValueError(
            "Training data must contain at least two classes."
        )

    if not set(y_test.unique()).issubset(
        set(y_train.unique())
    ):
        raise ValueError(
            "Testing data contains unseen target classes."
        )

    numeric_cols = X_train.select_dtypes(
        include=np.number
    ).columns.tolist()

    categorical_cols = [
        col for col in features
        if col not in numeric_cols
    ]

    for col in categorical_cols:
        X_train[col] = X_train[col].astype("string").fillna(
            "__MISSING__"
        ).astype(str)

        X_test[col] = X_test[col].astype("string").fillna(
            "__MISSING__"
        ).astype(str)

    transformers = []

    if numeric_cols:
        numeric_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ])

        transformers.append(
            ("numeric", numeric_pipeline, numeric_cols)
        )

    if categorical_cols:
        categorical_pipeline = Pipeline([
            ("encoder", OneHotEncoder(
                handle_unknown="ignore"
            )),
        ])

        transformers.append(
            ("categorical", categorical_pipeline, categorical_cols)
        )

    preprocessor = ColumnTransformer(transformers)

    pipeline = Pipeline([
        ("preprocessing", preprocessor),
        ("classifier", LogisticRegression(
            max_iter=1000,
            random_state=42
        )),
    ])

    try:
        pipeline.fit(X_train, y_train)
        predictions = pipeline.predict(X_test)
    except (ValueError, TypeError) as error:
        raise ValueError(
            f"Model training or prediction failed: {error}"
        ) from error

    metrics = {
        "accuracy": round(
            float(accuracy_score(y_test, predictions)), 4
        ),
        "precision_weighted": round(
            float(precision_score(
                y_test, predictions,
                average="weighted",
                zero_division=0
            )), 4
        ),
        "recall_weighted": round(
            float(recall_score(
                y_test, predictions,
                average="weighted",
                zero_division=0
            )), 4
        ),
        "f1_weighted": round(
            float(f1_score(
                y_test, predictions,
                average="weighted",
                zero_division=0
            )), 4
        ),
        "training_samples": len(train_df),
        "testing_samples": len(test_df),
        "features_used": features,
        "excluded_columns": excluded_columns,
        "model": "Logistic Regression",
    }

    return metrics, pipeline



def evaluate_regression(
    train_df,
    test_df,
    target,
    excluded_columns=None,
):
    """
    Train and evaluate a Ridge regression baseline.

    Preprocessing is fitted only on training data.
    The original datasets remain unchanged.
    """

    excluded_columns = (
        [] if excluded_columns is None
        else list(excluded_columns)
    )

    if not isinstance(train_df, pd.DataFrame):
        raise ValueError("Training data must be a DataFrame.")

    if not isinstance(test_df, pd.DataFrame):
        raise ValueError("Testing data must be a DataFrame.")

    if train_df.empty or test_df.empty:
        raise ValueError("Train and test cannot be empty.")

    if not train_df.columns.is_unique or not test_df.columns.is_unique:
        raise ValueError("Duplicate column names are not supported.")

    if target not in train_df.columns or target not in test_df.columns:
        raise ValueError("Target column missing.")

    if target in excluded_columns:
        raise ValueError("Cannot exclude the target.")

    if len(excluded_columns) != len(set(excluded_columns)):
        raise ValueError("Duplicate excluded columns.")

    if not set(excluded_columns).issubset(train_df.columns):
        raise ValueError("Unknown excluded column.")

    features = [
        col for col in train_df.columns
        if col != target and col not in excluded_columns
    ]

    if not features:
        raise ValueError("No features available.")

    if not set(features).issubset(test_df.columns):
        raise ValueError("Testing data is missing features.")

    X_train = train_df[features].copy()
    X_test = test_df[features].copy()

    try:
        y_train = pd.to_numeric(
            train_df[target], errors="raise"
        ).astype(float)

        y_test = pd.to_numeric(
            test_df[target], errors="raise"
        ).astype(float)

    except (ValueError, TypeError) as error:
        raise ValueError(
            "Regression target must be numeric."
        ) from error

    if (
        not np.isfinite(y_train).all()
        or not np.isfinite(y_test).all()
    ):
        raise ValueError(
            "Regression target contains missing "
            "or infinite values."
        )

    numeric_cols = X_train.select_dtypes(
        include=np.number
    ).columns.tolist()

    categorical_cols = [
        col for col in features
        if col not in numeric_cols
    ]

    for col in numeric_cols:
        if X_train[col].notna().sum() == 0:
            raise ValueError(
                f"Numeric feature '{col}' is entirely missing."
            )

        if (
            not np.isfinite(
                X_train[col].dropna().astype(float)
            ).all()
            or not np.isfinite(
                X_test[col].dropna().astype(float)
            ).all()
        ):
            raise ValueError(
                f"Numeric feature '{col}' contains infinity."
            )

    for col in categorical_cols:
        X_train[col] = (
            X_train[col]
            .astype("string")
            .fillna("__MISSING__")
            .astype(str)
        )

        X_test[col] = (
            X_test[col]
            .astype("string")
            .fillna("__MISSING__")
            .astype(str)
        )

    transformers = []

    if numeric_cols:
        numeric_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ])

        transformers.append(
            ("numeric", numeric_pipeline, numeric_cols)
        )

    if categorical_cols:
        categorical_pipeline = Pipeline([
            ("encoder", OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=False
            )),
        ])

        transformers.append(
            ("categorical", categorical_pipeline, categorical_cols)
        )

    preprocessor = ColumnTransformer(transformers)

    pipeline = Pipeline([
        ("preprocessing", preprocessor),
        ("regressor", Ridge(alpha=1.0)),
    ])

    try:
        pipeline.fit(X_train, y_train)
        predictions = pipeline.predict(X_test)

    except (ValueError, TypeError) as error:
        raise ValueError(
            f"Model evaluation failed: {error}"
        ) from error

    mae = mean_absolute_error(y_test, predictions)

    rmse = np.sqrt(
        mean_squared_error(y_test, predictions)
    )

    # R² is undefined for a single test observation.
    r2 = (
        r2_score(y_test, predictions)
        if len(y_test) >= 2
        else None
    )

    metrics = {
        "mae": round(float(mae), 4),
        "rmse": round(float(rmse), 4),
        "r2": (
            round(float(r2), 4)
            if r2 is not None and np.isfinite(r2)
            else None
        ),
        "training_samples": len(train_df),
        "testing_samples": len(test_df),
        "features_used": features,
        "excluded_columns": excluded_columns,
        "model": "Ridge Regression",
    }

    return metrics, pipeline



def compare_leakage_impact(
    train_df,
    test_df,
    target,
    leakage_columns,
    task_type="Classification",
    additional_excluded_columns=None,
):
    """
    Compare an intentionally leaky model with a
    model that excludes specified leakage features.

    Uses identical train/test partitions.

    The leaky result is for demonstration only.
    """

    if task_type not in {"Classification", "Regression"}:
        raise ValueError("Invalid task type.")

    if not isinstance(leakage_columns, (list, tuple)):
        raise ValueError(
            "Leakage columns must be a list or tuple."
        )

    if not leakage_columns:
        raise ValueError(
            "Select at least one leakage column."
        )

    additional = (
        [] if additional_excluded_columns is None
        else list(additional_excluded_columns)
    )

    if len(set(leakage_columns)) != len(leakage_columns):
        raise ValueError("Duplicate leakage columns.")

    if len(set(additional)) != len(additional):
        raise ValueError("Duplicate excluded columns.")

    if target in leakage_columns or target in additional:
        raise ValueError(
            "The target cannot be an excluded feature."
        )

    for column in leakage_columns + additional:
        if column not in train_df.columns:
            raise ValueError(
                f"Column '{column}' missing from training data."
            )

        if column not in test_df.columns:
            raise ValueError(
                f"Column '{column}' missing from testing data."
            )

    if set(leakage_columns) & set(additional):
        raise ValueError(
            "Leakage columns and additional exclusions "
            "must not overlap."
        )

    evaluator = (
        evaluate_classification
        if task_type == "Classification"
        else evaluate_regression
    )

    # Illustrative model that retains known leakage.
    leaky_metrics, _ = evaluator(
        train_df,
        test_df,
        target,
        excluded_columns=additional,
    )

    # Repaired feature set; same training/testing rows.
    repaired_exclusions = additional + list(
        leakage_columns
    )

    repaired_metrics, _ = evaluator(
        train_df,
        test_df,
        target,
        excluded_columns=repaired_exclusions,
    )

    metric_name = (
        "f1_weighted"
        if task_type == "Classification"
        else "mae"
    )

    leaky_score = leaky_metrics[metric_name]
    repaired_score = repaired_metrics[metric_name]

    return {
        "task_type": task_type,
        "comparison_metric": metric_name,
        "leaky_model": {
            "label": "INVALID - Known Leakage Included",
            "metrics": leaky_metrics,
        },
        "repaired_model": {
            "label": "Leakage Feature Excluded",
            "metrics": repaired_metrics,
        },
        "excluded_leakage_columns": list(
            leakage_columns
        ),
        "score_difference": round(
            float(repaired_score - leaky_score), 4
        ),
        "same_holdout": True,
        "warning": (
            "The leaky score is not a valid estimate "
            "of generalization performance. Excluding "
            "known leakage features does not guarantee "
            "the remaining data or split is leakage-free."
        ),
    }
