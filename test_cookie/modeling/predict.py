"""
Model inference module.
Loads trained model and performs predictions.
"""

from pathlib import Path
from typing import Dict, Any

import numpy as np
import pandas as pd
from loguru import logger
import typer

# Try to import XGBoost
try:
    from xgboost import XGBClassifier
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False
    logger.warning("XGBoost not available. Install with: uv add xgboost")

# Try to import MLflow
try:
    import mlflow
    MLFLOW_AVAILABLE = True
except ImportError:
    MLFLOW_AVAILABLE = False
    logger.warning("MLflow not available.")

from test_cookie.config import MODELS_DIR, PROCESSED_DATA_DIR

app = typer.Typer()


def load_model(model_path: Path) -> Any:
    """Load trained XGBoost model."""
    logger.info(f"Loading model from {model_path}")

    if not XGBOOST_AVAILABLE:
        raise ImportError("XGBoost is not installed.")

    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found: {model_path}")

    model = XGBClassifier()
    model.load_model(str(model_path))

    logger.info("Model loaded successfully.")
    return model


def load_features(features_path: Path) -> pd.DataFrame:
    """Load features for prediction."""
    logger.info(f"Loading features from {features_path}")
    X = pd.read_csv(features_path)
    logger.info(f"Loaded {len(X)} samples with {len(X.columns)} features")
    return X


def make_predictions(
    model: Any,
    X: pd.DataFrame,
    return_proba: bool = True
) -> Dict[str, np.ndarray]:
    """
    Make predictions using trained model.

    Returns:
        Dictionary with 'predictions' and optionally 'probabilities'
    """
    logger.info("Making predictions...")

    predictions = model.predict(X)

    result = {
        "predictions": predictions
    }

    if return_proba:
        probabilities = model.predict_proba(X)
        result["probabilities"] = probabilities
        result["prob_class_1"] = probabilities[:, 1]  # Probability of churn

    logger.info("Predictions complete.")
    return result


def save_predictions(
    predictions: np.ndarray,
    probabilities: np.ndarray,
    output_path: Path
) -> None:
    """Save predictions to CSV."""
    logger.info(f"Saving predictions to {output_path}")

    output_path.parent.mkdir(parents=True, exist_ok=True)

    results_df = pd.DataFrame({
        "prediction": predictions,
        "probability_churn": probabilities,
        "probability_no_churn": 1 - probabilities
    })

    results_df.to_csv(output_path, index=False)
    logger.success(f"Predictions saved to {output_path}")


def load_model_from_mlflow(
    model_uri: str = "models:/churn_predictor/Production"
) -> Any:
    """Load model from MLflow Model Registry."""
    if not MLFLOW_AVAILABLE:
        raise ImportError("MLflow is not installed.")

    logger.info(f"Loading model from MLflow: {model_uri}")
    model = mlflow.xgboost.load_model(model_uri)
    logger.info("Model loaded from MLflow.")
    return model


@app.command()
def main(
    # ---- REPLACE DEFAULT PATHS AS APPROPRIATE ----
    features_path: Path = PROCESSED_DATA_DIR / "features" / "test_features.csv",
    model_path: Path = MODELS_DIR / "xgboost_model.json",
    predictions_path: Path = PROCESSED_DATA_DIR / "predictions.csv",
    # -----------------------------------------
    # MLflow options
    use_mlflow: bool = False,
    mlflow_model_uri: str = "models:/churn_predictor/Production",
):
    """
    Run inference with trained model.

    Usage:
        uv run python -m test_cookie.modeling.predict
        uv run python -m test_cookie.modeling.predict --features-path data/new_data.csv
        uv run python -m test_cookie.modeling.predict --use-mlflow --mlflow-model-uri "models:/churn_predictor/Production"
    """
    logger.info("="*50)
    logger.info("STARTING MODEL INFERENCE")
    logger.info("="*50)

    # Load model
    if use_mlflow:
        model = load_model_from_mlflow(mlflow_model_uri)
    else:
        model = load_model(model_path)

    # Load features
    X = load_features(features_path)

    # Make predictions
    results = make_predictions(model, X, return_proba=True)

    predictions = results["predictions"]
    probabilities = results["prob_class_1"]

    # Log prediction statistics
    logger.info("\n" + "="*50)
    logger.info("PREDICTION SUMMARY")
    logger.info("="*50)
    logger.info(f"Total predictions: {len(predictions)}")
    logger.info(f"Churn predicted (1): {(predictions == 1).sum()}")
    logger.info(f"No churn predicted (0): {(predictions == 0).sum()}")
    logger.info(f"Churn rate: {(predictions == 1).sum() / len(predictions) * 100:.2f}%")
    logger.info(f"Average churn probability: {probabilities.mean():.4f}")
    logger.info(f"Min churn probability: {probabilities.min():.4f}")
    logger.info(f"Max churn probability: {probabilities.max():.4f}")

    # Save predictions
    save_predictions(predictions, probabilities, predictions_path)

    logger.success("="*50)
    logger.success("INFERENCE COMPLETE!")
    logger.success("="*50)


@app.command()
def predict_single(
    # Input features for a single prediction
    age: float,
    tenure: float,
    monthly_spend: float,
    total_spend: float,
    support_tickets: float,
    last_login_days: float,
    subscription_type: str = typer.Option(..., help="Subscription type: Basic, Premium, or Enterprise"),
    region: str = typer.Option(..., help="Region: North, South, East, or West"),
    model_path: Path = MODELS_DIR / "xgboost_model.json",
):
    """
    Make a prediction for a single customer.

    This is a simplified version - in production, you would need to:
    1. Apply the same preprocessing as training (scaler, encoder)
    2. Handle feature alignment with training data

    Usage:
        uv run python -m test_cookie.modeling.predict predict-single \\
            --age 45 --tenure 24 --monthly-spend 100 --total-spend 2400 \\
            --support-tickets 2 --last-login-days 5 \\
            --subscription-type Premium --region North
    """
    logger.info("="*50)
    logger.info("SINGLE CUSTOMER PREDICTION")
    logger.info("="*50)

    # Load model
    model = load_model(model_path)

    # Create feature dictionary (simplified - in production use proper preprocessing)
    feature_dict = {
        "age": age,
        "tenure": tenure,
        "monthly_spend": monthly_spend,
        "total_spend": total_spend,
        "support_tickets": support_tickets,
        "last_login_days": last_login_days,
    }

    # Add one-hot encoded categorical features
    sub_types = ["Basic", "Premium", "Enterprise"]
    for sub_type in sub_types:
        if sub_type == subscription_type:
            feature_dict[f"subscription_type_{sub_type}"] = 1
        else:
            feature_dict[f"subscription_type_{sub_type}"] = 0

    regions = ["North", "South", "East", "West"]
    for reg in regions:
        if reg == region:
            feature_dict[f"region_{reg}"] = 1
        else:
            feature_dict[f"region_{reg}"] = 0

    # Note: This is a simplified example!
    # In production, you need to:
    # - Apply the same scaler fitted on training data
    # - Create the same derived features
    # - Ensure feature alignment with training data

    logger.warning("Note: This is a simplified prediction. In production, use proper preprocessing pipeline.")

    logger.info("\n" + "="*50)
    logger.info("INFERENCE COMPLETE!")
    logger.success("="*50)


if __name__ == "__main__":
    app()
