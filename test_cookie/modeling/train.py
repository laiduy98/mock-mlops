"""
Model training module with XGBoost and MLflow tracking.
"""

from pathlib import Path
from typing import Dict, Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    roc_auc_score,
    classification_report,
    confusion_matrix
)
from loguru import logger
import typer

# Try to import MLflow and XGBoost
try:
    import mlflow
    import mlflow.sklearn
    MLFLOW_AVAILABLE = True
except ImportError:
    MLFLOW_AVAILABLE = False
    logger.warning("MLflow not available. Install with: uv add mlflow")

try:
    from xgboost import XGBClassifier
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False
    logger.warning("XGBoost not available. Install with: uv add xgboost")

from test_cookie.config import MODELS_DIR, PROCESSED_DATA_DIR

app = typer.Typer()


def load_training_data(
    features_path: Path,
    labels_path: Path
) -> tuple[pd.DataFrame, pd.Series]:
    """Load training features and labels."""
    logger.info(f"Loading features from {features_path}")
    X = pd.read_csv(features_path)

    logger.info(f"Loading labels from {labels_path}")
    y = pd.read_csv(labels_path).squeeze()

    logger.info(f"Features shape: {X.shape}, Labels shape: {y.shape}")
    return X, y


def calculate_metrics(y_true, y_pred, y_pred_proba) -> Dict[str, float]:
    """Calculate classification metrics."""
    accuracy = accuracy_score(y_true, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="binary", zero_division=0
    )

    metrics = {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
    }

    # Add AUC if probabilities are available
    if y_pred_proba is not None:
        try:
            auc = roc_auc_score(y_true, y_pred_proba)
            metrics["auc"] = auc
        except ValueError:
            logger.warning("Could not calculate AUC score")

    return metrics


def train_xgboost(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    params: Dict[str, Any]
) -> Any:
    """Train XGBoost classifier."""
    if not XGBOOST_AVAILABLE:
        raise ImportError("XGBoost is not installed. Run: uv add xgboost")

    logger.info("Training XGBoost model...")
    logger.info(f"Parameters: {params}")

    model = XGBClassifier(**params)
    model.fit(X_train, y_train, verbose=False)

    logger.info("Training complete.")
    return model


def evaluate_model(
    model: Any,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series
) -> tuple[Dict[str, float], Dict[str, float]]:
    """Evaluate model on train and test sets."""
    logger.info("Evaluating model...")

    # Predictions
    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)

    # Probabilities for AUC
    y_train_proba = model.predict_proba(X_train)[:, 1] if hasattr(model, "predict_proba") else None
    y_test_proba = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else None

    # Calculate metrics
    train_metrics = calculate_metrics(y_train, y_train_pred, y_train_proba)
    test_metrics = calculate_metrics(y_test, y_test_pred, y_test_proba)

    # Log classification report
    logger.info("\n" + "="*50)
    logger.info("TEST SET CLASSIFICATION REPORT")
    logger.info("="*50)
    report = classification_report(y_test, y_test_pred, zero_division=0)
    logger.info(f"\n{report}")

    logger.info("\n" + "="*50)
    logger.info("CONFUSION MATRIX (TEST)")
    logger.info("="*50)
    cm = confusion_matrix(y_test, y_test_pred)
    logger.info(f"\n{cm}")

    # Log metrics summary
    logger.info("\n" + "="*50)
    logger.info("METRICS SUMMARY")
    logger.info("="*50)
    logger.info(f"Train Accuracy: {train_metrics['accuracy']:.4f}")
    logger.info(f"Test Accuracy: {test_metrics['accuracy']:.4f}")
    logger.info(f"Test F1 Score: {test_metrics['f1_score']:.4f}")
    if "auc" in test_metrics:
        logger.info(f"Test AUC: {test_metrics['auc']:.4f}")

    return train_metrics, test_metrics


def setup_mlflow(experiment_name: str = "Customer_Churn_Prediction"):
    """Setup MLflow experiment."""
    if not MLFLOW_AVAILABLE:
        logger.warning("MLflow not available. Skipping MLflow tracking.")
        return None

    # Set tracking URI to local directory
    mlflow_tracking_uri = "file:///home/kd-lai/Documents/Projects/test-cookie/mlruns"
    mlflow.set_tracking_uri(mlflow_tracking_uri)

    # Set or create experiment
    try:
        mlflow.set_experiment(experiment_name)
        logger.info(f"MLflow experiment: {experiment_name}")
        logger.info(f"Tracking URI: {mlflow_tracking_uri}")
        return mlflow
    except Exception as e:
        logger.warning(f"Could not setup MLflow: {e}")
        return None


@app.command()
def main(
    # ---- REPLACE DEFAULT PATHS AS APPROPRIATE ----
    train_features_path: Path = PROCESSED_DATA_DIR / "features" / "train_features.csv",
    train_labels_path: Path = PROCESSED_DATA_DIR / "features" / "train_target.csv",
    test_features_path: Path = PROCESSED_DATA_DIR / "features" / "test_features.csv",
    test_labels_path: Path = PROCESSED_DATA_DIR / "features" / "test_target.csv",
    model_output_path: Path = MODELS_DIR / "xgboost_model.json",
    # -----------------------------------------
    # XGBoost Hyperparameters (could be loaded from params.yaml)
    n_estimators: int = 100,
    max_depth: int = 6,
    learning_rate: float = 0.1,
    min_child_weight: int = 1,
    subsample: float = 0.8,
    colsample_bytree: float = 0.8,
    random_state: int = 42,
    scale_pos_weight: float = 1.0,  # Useful for imbalanced data
    # MLflow
    experiment_name: str = "Customer_Churn_Prediction",
    run_name: str = None,
):
    """
    Train XGBoost model with MLflow tracking.

    Usage:
        uv run python -m test_cookie.modeling.train
        uv run python -m test_cookie.modeling.train --n-estimators 200 --max-depth 8 --learning-rate 0.05
    """
    logger.info("="*50)
    logger.info("STARTING MODEL TRAINING")
    logger.info("="*50)

    # Setup MLflow
    mlflow_client = setup_mlflow(experiment_name)

    # Start MLflow run
    if mlflow_client:
        run_context = mlflow.start_run(run_name=run_name)
    else:
        # Create a dummy context manager
        from contextlib import nullcontext
        run_context = nullcontext()

    with run_context:
        # Load data
        X_train, y_train = load_training_data(train_features_path, train_labels_path)
        X_test, y_test = load_training_data(test_features_path, test_labels_path)

        # Handle class imbalance for scale_pos_weight
        # ratio = negative_samples / positive_samples
        neg_samples = (y_train == 0).sum()
        pos_samples = (y_train == 1).sum()
        if scale_pos_weight == 1.0 and pos_samples > 0:
            calculated_scale = neg_samples / pos_samples
            logger.info(f"Calculated scale_pos_weight: {calculated_scale:.2f}")
            scale_pos_weight = calculated_scale

        # Prepare model parameters
        model_params = {
            "n_estimators": n_estimators,
            "max_depth": max_depth,
            "learning_rate": learning_rate,
            "min_child_weight": min_child_weight,
            "subsample": subsample,
            "colsample_bytree": colsample_bytree,
            "random_state": random_state,
            "scale_pos_weight": scale_pos_weight,
            "eval_metric": "logloss",
            "use_label_encoder": False,
        }

        # Log parameters to MLflow
        if mlflow_client:
            mlflow.log_params(model_params)
            mlflow.log_param("train_samples", len(X_train))
            mlflow.log_param("test_samples", len(X_test))
            mlflow.log_param("n_features", X_train.shape[1])

        # Train model
        model = train_xgboost(X_train, y_train, model_params)

        # Evaluate model
        train_metrics, test_metrics = evaluate_model(
            model, X_train, y_train, X_test, y_test
        )

        # Log metrics to MLflow
        if mlflow_client:
            # Log training metrics with "train_" prefix
            for metric_name, value in train_metrics.items():
                mlflow.log_metric(f"train_{metric_name}", value)

            # Log test metrics with "test_" prefix
            for metric_name, value in test_metrics.items():
                mlflow.log_metric(f"test_{metric_name}", value)

            # Log additional metrics
            mlflow.log_metric("overfitting_ratio", train_metrics["accuracy"] / (test_metrics["accuracy"] + 1e-6))

        # Save model
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        model.save_model(str(model_output_path))
        logger.success(f"Model saved to {model_output_path}")

        # Log model to MLflow
        if mlflow_client:
            mlflow.log_artifact(str(model_output_path), artifact_path="model")

            # Log XGBoost as sklearn model for easier serving
            mlflow.xgboost.log_model(
                model,
                artifact_path="xgboost_model",
                registered_model_name="churn_predictor"
            )

        logger.success("="*50)
        logger.success("MODEL TRAINING COMPLETE!")
        logger.success("="*50)

        if mlflow_client:
            logger.info(f"\nMLflow Run ID: {mlflow.active_run().info.run_id}")
            logger.info(f"View in UI: mlflow ui")


if __name__ == "__main__":
    app()
