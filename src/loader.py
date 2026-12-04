
import io

import pandas as pd


MAX_FILE_SIZE = 10 * 1024 * 1024  # 10 MB


def load_csv(uploaded_file):
    """Read and validate an uploaded CSV file."""

    if uploaded_file.size > MAX_FILE_SIZE:
        raise ValueError("File exceeds the 10 MB limit.")

    try:
        df = pd.read_csv(
            io.BytesIO(uploaded_file.getvalue())
        )
    except (pd.errors.ParserError,
            pd.errors.EmptyDataError,
            UnicodeError,
            ValueError) as error:
        raise ValueError(
            "Unable to read the CSV file."
        ) from error

    return validate_dataset(df)


def validate_dataset(df, target=None):
    """Perform basic structural validation."""

    if df.empty:
        raise ValueError("Dataset cannot be empty.")

    if len(df.columns) < 2:
        raise ValueError(
            "Dataset must contain at least two columns."
        )

    if not df.columns.is_unique:
        raise ValueError(
            "Dataset contains duplicate column names."
        )

    if target is not None:
        if target not in df.columns:
            raise ValueError(
                f"Target column '{target}' does not exist."
            )

        if df[target].isna().all():
            raise ValueError(
                "Target column contains only missing values."
            )

    return df
