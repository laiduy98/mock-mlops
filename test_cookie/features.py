"""
Feature engineering module.
Creates additional features and applies scaling.
"""

from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from loguru import logger
import typer

from test_cookie.config import PROCESSED_DATA_DIR

app = typer.Typer()


def create_derived_features(X: pd.DataFrame) -> pd.DataFrame:
    """
    Create derived features from existing ones.

    Note: In a real scenario, you'd need to track which columns
    are derived from which to handle test data properly.
    """
    logger.info("Creating derived features...")

    X_new = X.copy()

    # Example derived features (these depend on specific column names)
    # In production, you'd want to use a ColumnTransformer or Pipeline

    # Spend per tenure (if columns exist)
    if "monthly_spend" in X.columns and "tenure" in X.columns:
        X_new["total_spend_per_tenure"] = (
            X_new["monthly_spend"] * X_new["tenure"]
        )

    # Support tickets per month
    if "support_tickets" in X.columns and "tenure" in X.columns:
        # Avoid division by zero
        tenure_safe = X_new["tenure"].replace(0, 1)
        X_new["tickets_per_month"] = X_new["support_tickets"] / tenure_safe

    # Last login category (bins)
    if "last_login_days" in X.columns:
        X_new["last_login_category"] = pd.cut(
            X_new["last_login_days"],
            bins=[0, 7, 30, 90, np.inf],
            labels=["active", "week", "month", "dormant"]
        )
        # One-hot encode the category
        X_new = pd.get_dummies(X_new, columns=["last_login_category"], drop_first=True, dtype=int)

    logger.info(f"Added derived features. New shape: {X_new.shape}")
    return X_new


def scale_features(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame, StandardScaler]:
    """
    Scale numerical features using StandardScaler.

    Returns:
        Tuple of (X_train_scaled, X_test_scaled, scaler)
    """
    logger.info("Scaling features...")

    # Identify numerical columns (excluding one-hot encoded)
    # One-hot encoded columns have values 0 or 1
    numerical_cols = [
        col for col in X_train.columns
        if X_train[col].nunique() > 2 and X_train[col].dtype in [np.float64, int]
    ]

    logger.info(f"Numerical columns to scale: {numerical_cols}")

    # Fit scaler on training data only
    scaler = StandardScaler()
    X_train_scaled = X_train.copy()
    X_test_scaled = X_test.copy()

    X_train_scaled[numerical_cols] = scaler.fit_transform(
        X_train[numerical_cols]
    )
    X_test_scaled[numerical_cols] = scaler.transform(
        X_test[numerical_cols]
    )

    logger.info("Feature scaling complete.")
    return X_train_scaled, X_test_scaled, scaler


def generate_features(
    X_train_path: Path,
    y_train_path: Path,
    X_test_path: Path,
    y_test_path: Path,
    output_dir: Path,
) -> Tuple[Path, Path, Path, Path, Path]:
    """
    Full feature engineering pipeline.

    Returns:
        Tuple of (X_train_path, y_train_path, X_test_path, y_test_path, scaler_path)
    """
    logger.info("="*50)
    logger.info("Starting feature engineering pipeline")
    logger.info("="*50)

    # Load processed data
    logger.info("Loading processed data...")
    X_train = pd.read_csv(X_train_path)
    y_train = pd.read_csv(y_train_path).squeeze()
    X_test = pd.read_csv(X_test_path)
    y_test = pd.read_csv(y_test_path).squeeze()

    logger.info(f"X_train shape: {X_train.shape}, y_train shape: {y_train.shape}")
    logger.info(f"X_test shape: {X_test.shape}, y_test shape: {y_test.shape}")

    # Align columns between train and test (in case of different one-hot encodings)
    train_cols = set(X_train.columns)
    test_cols = set(X_test.columns)

    # Add missing columns to test set
    for col in train_cols - test_cols:
        X_test[col] = 0

    # Remove extra columns from test set
    extra_cols = test_cols - train_cols
    if extra_cols:
        X_test = X_test.drop(columns=list(extra_cols))

    # Ensure same column order
    X_test = X_test[X_train.columns]

    logger.info("Train and test features aligned.")

    # Create derived features
    X_train = create_derived_features(X_train)
    X_test = create_derived_features(X_test)

    # Re-align after derived features
    train_cols = set(X_train.columns)
    test_cols = set(X_test.columns)

    for col in train_cols - test_cols:
        X_test[col] = 0

    extra_cols = test_cols - train_cols
    if extra_cols:
        X_test = X_test.drop(columns=list(extra_cols))

    X_test = X_test[X_train.columns]

    # Scale features
    X_train_scaled, X_test_scaled, scaler = scale_features(X_train, X_test)

    # Create output directory
    output_dir.mkdir(parents=True, exist_ok=True)

    # Save features and scaler
    X_train_out = output_dir / "train_features.csv"
    y_train_out = output_dir / "train_target.csv"
    X_test_out = output_dir / "test_features.csv"
    y_test_out = output_dir / "test_target.csv"
    scaler_out = output_dir / "scaler.pkl"

    X_train_scaled.to_csv(X_train_out, index=False)
    y_train.to_csv(y_train_out, index=False)
    X_test_scaled.to_csv(X_test_out, index=False)
    y_test.to_csv(y_test_out, index=False)

    # Save scaler using pickle
    import pickle
    with open(scaler_out, "wb") as f:
        pickle.dump(scaler, f)

    logger.success(f"Saved train features to {X_train_out}")
    logger.success(f"Saved train target to {y_train_out}")
    logger.success(f"Saved test features to {X_test_out}")
    logger.success(f"Saved test target to {y_test_out}")
    logger.success(f"Saved scaler to {scaler_out}")

    return X_train_out, y_train_out, X_test_out, y_test_out, scaler_out


@app.command()
def main(
    # ---- REPLACE DEFAULT PATHS AS APPROPRIATE ----
    input_dir: Path = PROCESSED_DATA_DIR,
    output_dir: Path = PROCESSED_DATA_DIR / "features",
    # -----------------------------------------
):
    """
    Generate features from processed dataset.

    Usage:
        uv run python -m test_cookie.features
        uv run python -m test_cookie.features --input-dir data/processed --output-dir data/processed/features
    """
    X_train_path = input_dir / "train_features.csv"
    y_train_path = input_dir / "train_target.csv"
    X_test_path = input_dir / "test_features.csv"
    y_test_path = input_dir / "test_target.csv"

    generate_features(
        X_train_path, y_train_path,
        X_test_path, y_test_path,
        output_dir
    )

    logger.success("="*50)
    logger.success("Feature engineering complete!")
    logger.success("="*50)


if __name__ == "__main__":
    app()
