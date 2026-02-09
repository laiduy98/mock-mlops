"""
Dataset preprocessing module.
Loads raw data and performs initial preprocessing.
"""

from pathlib import Path
from typing import Tuple

import pandas as pd
from loguru import logger
from tqdm import tqdm
import typer

from test_cookie.config import PROCESSED_DATA_DIR, RAW_DATA_DIR

app = typer.Typer()


def load_raw_data(input_path: Path) -> pd.DataFrame:
    """Load raw CSV data."""
    logger.info(f"Loading data from {input_path}")
    df = pd.read_csv(input_path)
    logger.info(f"Loaded {len(df)} rows, {len(df.columns)} columns")
    return df


def handle_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """
    Handle missing values in the dataset.

    Strategy:
    - Numerical: median imputation
    - Categorical: mode imputation
    - Target: drop rows with missing target
    """
    logger.info("Handling missing values...")

    # Store original shape
    original_shape = df.shape

    # Drop rows with missing target (churn)
    df = df.dropna(subset=["churn"])

    # Numerical columns - fill with median
    numerical_cols = df.select_dtypes(include=["float64", "int64"]).columns
    for col in numerical_cols:
        if col != "churn":  # Skip target column
            median_val = df[col].median()
            df[col] = df[col].fillna(median_val)

    # Categorical columns - fill with mode
    categorical_cols = df.select_dtypes(include=["object"]).columns
    for col in categorical_cols:
        mode_val = df[col].mode()[0] if not df[col].mode().empty else "Unknown"
        df[col] = df[col].fillna(mode_val)

    logger.info(f"Dropped {original_shape[0] - df.shape[0]} rows with missing target")
    logger.info(f"Remaining missing values: {df.isnull().sum().sum()}")

    return df


def encode_categorical_variables(df: pd.DataFrame) -> pd.DataFrame:
    """
    Encode categorical variables using one-hot encoding.

    Note: In production, you might want to use sklearn's OneHotEncoder
    with handle_unknown='ignore' for consistency.
    """
    logger.info("Encoding categorical variables...")

    # Identify categorical columns
    categorical_cols = df.select_dtypes(include=["object"]).columns.tolist()
    logger.info(f"Categorical columns: {categorical_cols}")

    # One-hot encode
    df_encoded = pd.get_dummies(
        df,
        columns=categorical_cols,
        drop_first=True,  # Avoid dummy variable trap
        dtype=int
    )

    logger.info(f"Encoded shape: {df_encoded.shape}")
    return df_encoded


def split_features_target(
    df: pd.DataFrame, target_col: str = "churn"
) -> Tuple[pd.DataFrame, pd.Series]:
    """Split DataFrame into features (X) and target (y)."""
    logger.info(f"Splitting features and target (target={target_col})...")

    X = df.drop(columns=[target_col])
    y = df[target_col].astype(int)  # Ensure target is integer

    logger.info(f"Features shape: {X.shape}, Target shape: {y.shape}")
    return X, y


def process_dataset(
    input_path: Path,
    output_dir: Path,
) -> Tuple[Path, Path, Path, Path]:
    """
    Full preprocessing pipeline.

    Returns:
        Tuple of (X_train_path, y_train_path, X_test_path, y_test_path)
    """
    logger.info("="*50)
    logger.info("Starting dataset preprocessing pipeline")
    logger.info("="*50)

    # Load data
    df = load_raw_data(input_path)

    # Handle missing values
    df = handle_missing_values(df)

    # Encode categorical variables
    df = encode_categorical_variables(df)

    # Split features and target
    X, y = split_features_target(df)

    # Create output directory
    output_dir.mkdir(parents=True, exist_ok=True)

    # Save processed data
    prefix = input_path.stem.replace("_raw", "")
    X_path = output_dir / f"{prefix}_features.csv"
    y_path = output_dir / f"{prefix}_target.csv"

    X.to_csv(X_path, index=False)
    y.to_csv(y_path, index=False)

    logger.success(f"Saved features to {X_path}")
    logger.success(f"Saved target to {y_path}")

    # Log target distribution
    logger.info(f"Target distribution:\n{y.value_counts(normalize=True)}")

    return X_path, y_path


@app.command()
def main(
    # ---- REPLACE DEFAULT PATHS AS APPROPRIATE ----
    train_input_path: Path = RAW_DATA_DIR / "train.csv",
    test_input_path: Path = RAW_DATA_DIR / "test.csv",
    output_dir: Path = PROCESSED_DATA_DIR,
    # ----------------------------------------------
):
    """
    Process raw training and test datasets.

    Usage:
        uv run python -m test_cookie.dataset
        uv run python -m test_cookie.dataset --train-input-path data/raw/train.csv
    """
    logger.info("Processing training data...")
    X_train_path, y_train_path = process_dataset(train_input_path, output_dir)

    logger.info("\nProcessing test data...")
    X_test_path, y_test_path = process_dataset(test_input_path, output_dir)

    logger.success("="*50)
    logger.success("Dataset preprocessing complete!")
    logger.success(f"X_train: {X_train_path}")
    logger.success(f"y_train: {y_train_path}")
    logger.success(f"X_test: {X_test_path}")
    logger.success(f"y_test: {y_test_path}")
    logger.success("="*50)


if __name__ == "__main__":
    app()
