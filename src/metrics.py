"""Evaluation metrics for NILM: MAE, SAE, and ON/OFF classification metrics."""

import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score


def compute_mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean Absolute Error in Watts."""
    return float(np.mean(np.abs(y_true - y_pred)))


def compute_sae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Signal Aggregate Error (relative error in total energy consumption)."""
    total_true = np.sum(y_true)
    if total_true == 0:
        return 0.0
    total_pred = np.sum(y_pred)
    return float(np.abs(total_pred - total_true) / total_true)


def compute_classification_metrics(y_true: np.ndarray, y_pred: np.ndarray, threshold: float) -> dict:
    """Compute ON/OFF state detection metrics using a per-appliance power threshold."""
    true_on = (y_true >= threshold).astype(int)
    pred_on = (y_pred >= threshold).astype(int)

    return {
        "accuracy": float(accuracy_score(true_on, pred_on)),
        "precision": float(precision_score(true_on, pred_on, zero_division=0)),
        "recall": float(recall_score(true_on, pred_on, zero_division=0)),
        "f1_score": float(f1_score(true_on, pred_on, zero_division=0)),
    }
