"""
Model evaluation module.
Evaluates trained model and generates evaluation reports.
"""

from pathlib import Path
from typing import Dict, Any

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    roc_auc_score,
    roc_curve,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)
from loguru import logger
import typer
import json

try:
    from xgboost import XGBClassifier
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False

from test_cookie.config import MODELS_DIR, REPORTS_DIR

app = typer.Typer()


def load_model(model_path: Path) -> Any:
    """Load trained XGBoost model."""
    logger.info(f"Loading model from {model_path}")
    if not XGBOOST_AVAILABLE:
        raise ImportError("XGBoost is not installed.")

    model = XGBClassifier()
    model.load_model(str(model_path))
    return model


def load_data(features_path: Path, labels_path: Path):
    """Load test features and labels."""
    logger.info(f"Loading features from {features_path}")
    X = pd.read_csv(features_path)

    logger.info(f"Loading labels from {labels_path}")
    y = pd.read_csv(labels_path).squeeze()

    return X, y


def calculate_metrics(y_true, y_pred, y_pred_proba) -> Dict[str, float]:
    """Calculate classification metrics."""
    accuracy = accuracy_score(y_true, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="binary", zero_division=0
    )

    metrics = {
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1_score": float(f1),
    }

    if y_pred_proba is not None:
        try:
            auc = roc_auc_score(y_true, y_pred_proba)
            metrics["auc"] = float(auc)
        except ValueError:
            logger.warning("Could not calculate AUC score")

    return metrics


def plot_confusion_matrix(y_true, y_pred, output_path: Path):
    """Plot and save confusion matrix."""
    cm = confusion_matrix(y_true, y_pred)
    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["No Churn", "Churn"]
    )

    fig, ax = plt.subplots(figsize=(8, 6))
    disp.plot(ax=ax, cmap="Blues", values_format="d")
    plt.title("Confusion Matrix")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"Confusion matrix saved to {output_path}")


def plot_roc_curve(y_true, y_pred_proba, output_path: Path):
    """Plot and save ROC curve."""
    fpr, tpr, thresholds = roc_curve(y_true, y_pred_proba)
    auc = roc_auc_score(y_true, y_pred_proba)

    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, label=f"ROC Curve (AUC = {auc:.4f})")
    plt.plot([0, 1], [0, 1], "k--", label="Random Classifier")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"ROC curve saved to {output_path}")


def save_classification_report(y_true, y_pred, output_path: Path):
    """Save classification report to text file."""
    report = classification_report(y_true, y_pred, zero_division=0)

    with open(output_path, "w") as f:
        f.write("Classification Report\n")
        f.write("=" * 50 + "\n\n")
        f.write(report)

    logger.info(f"Classification report saved to {output_path}")


def save_metrics_json(metrics: Dict[str, float], output_path: Path):
    """Save metrics to JSON file."""
    with open(output_path, "w") as f:
        json.dump(metrics, f, indent=2)
    logger.info(f"Metrics saved to {output_path}")


@app.command()
def main(
    model_path: Path = MODELS_DIR / "xgboost_model.json",
    test_features_path: Path = None,
    test_labels_path: Path = None,
    output_dir: Path = REPORTS_DIR / "evaluation",
):
    """
    Evaluate trained model on test set.

    Usage:
        uv run python -m test_cookie.modeling.evaluate
        uv run python -m test_cookie.modeling.evaluate --model-path models/xgboost_model.json
    """
    logger.info("="*50)
    logger.info("STARTING MODEL EVALUATION")
    logger.info("="*50)

    # Default paths if not provided
    if test_features_path is None:
        test_features_path = Path("data/processed/features/test_features.csv")
    if test_labels_path is None:
        test_labels_path = Path("data/processed/features/test_target.csv")

    # Load model and data
    model = load_model(model_path)
    X_test, y_test = load_data(test_features_path, test_labels_path)

    # Make predictions
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1]

    # Calculate metrics
    metrics = calculate_metrics(y_test, y_pred, y_pred_proba)

    # Log results
    logger.info("\n" + "="*50)
    logger.info("EVALUATION RESULTS")
    logger.info("="*50)
    for metric_name, value in metrics.items():
        logger.info(f"{metric_name}: {value:.4f}")

    # Create output directory
    output_dir.mkdir(parents=True, exist_ok=True)

    # Generate plots and reports
    plot_confusion_matrix(
        y_test, y_pred,
        output_dir / "confusion_matrix.png"
    )

    plot_roc_curve(
        y_test, y_pred_proba,
        output_dir / "roc_curve.png"
    )

    save_classification_report(
        y_test, y_pred,
        output_dir / "classification_report.txt"
    )

    save_metrics_json(
        metrics,
        output_dir / "metrics.json"
    )

    logger.success("="*50)
    logger.success("EVALUATION COMPLETE!")
    logger.success(f"Results saved to {output_dir}")
    logger.success("="*50)


if __name__ == "__main__":
    app()
