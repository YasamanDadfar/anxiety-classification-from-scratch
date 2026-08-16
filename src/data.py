from pathlib import Path

import pandas as pd


TARGET_COLUMN = "Anxiety Level (1-10)"


def load_data(filepath: str | Path) -> pd.DataFrame:
    """Load the anxiety dataset from a CSV file."""

    filepath = Path(filepath)

    if not filepath.exists():
        raise FileNotFoundError(f"Dataset not found: {filepath}")

    return pd.read_csv(filepath)


def create_binary_target(
    data: pd.DataFrame,
    threshold: float = 5
):
    """
    Split the dataset into features (X) and binary target (y).

    Anxiety level > threshold -> 1
    Anxiety level <= threshold -> 0
    """

    X = data.drop(columns=[TARGET_COLUMN]).copy()

    y = (
        data[TARGET_COLUMN] > threshold
    ).astype(int)

    return X, y