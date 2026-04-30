"""
Computes and returns metrics for model evaluation.

Documentation: https://scikit-learn.org/stable/modules/model_evaluation.html
"""

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score


def reconstruction_errors(x_true: np.ndarray, x_pred: np.ndarray, diff_error_weight: float = 0.0) -> np.ndarray:
    per_timestep_mse = ((x_true - x_pred) ** 2).mean(axis=2)
    value_error = per_timestep_mse.mean(axis=1)
    if diff_error_weight <= 0.0 or x_true.shape[1] < 2:
        return value_error
    x_true_diff = np.diff(x_true, axis=1)
    x_pred_diff = np.diff(x_pred, axis=1)
    diff_per_timestep_mse = ((x_true_diff - x_pred_diff) ** 2).mean(axis=2)
    diff_error = diff_per_timestep_mse.mean(axis=1)
    return value_error + diff_error_weight * diff_error


def choose_threshold(train_errors: np.ndarray, quantile: float) -> float:
    return float(np.quantile(train_errors, quantile))


def evaluate_binary(y_true: np.ndarray, y_pred: np.ndarray, scores: np.ndarray) -> dict:
    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
    }
    if len(np.unique(y_true)) < 2:
        metrics["roc_auc"] = float("nan")
    else:
        try:
            metrics["roc_auc"] = float(roc_auc_score(y_true, scores))
        except ValueError:
            metrics["roc_auc"] = float("nan")
    return metrics
