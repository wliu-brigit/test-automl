"""Metric registry with built-in metrics for classification and regression."""

from typing import Callable

import numpy as np
from sklearn import metrics as sk_metrics

# Registry: name -> (function, higher_is_better)
_REGISTRY: dict[str, tuple[Callable, bool]] = {}


def register_metric(name: str, func: Callable, higher_is_better: bool) -> None:
    _REGISTRY[name] = (func, higher_is_better)


def compute_metric(
    name: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_pred_proba: np.ndarray | None = None,
) -> float:
    """Compute a named metric. Returns float value."""
    if name not in _REGISTRY:
        raise ValueError(f"Unknown metric: {name}. Available: {list(_REGISTRY.keys())}")
    func, _ = _REGISTRY[name]
    return func(y_true, y_pred, y_pred_proba)


def is_higher_better(name: str) -> bool:
    """Return True if higher values are better for this metric."""
    if name not in _REGISTRY:
        raise ValueError(f"Unknown metric: {name}")
    _, higher = _REGISTRY[name]
    return higher


def available_metrics() -> list[str]:
    return list(_REGISTRY.keys())


# --- Built-in metrics ---


def _accuracy(y_true, y_pred, y_proba=None):
    return float(sk_metrics.accuracy_score(y_true, y_pred))


def _precision(y_true, y_pred, y_proba=None):
    return float(sk_metrics.precision_score(y_true, y_pred, average="weighted", zero_division=0))


def _recall(y_true, y_pred, y_proba=None):
    return float(sk_metrics.recall_score(y_true, y_pred, average="weighted", zero_division=0))


def _f1(y_true, y_pred, y_proba=None):
    return float(sk_metrics.f1_score(y_true, y_pred, average="weighted", zero_division=0))


def _auc(y_true, y_pred, y_proba=None):
    if y_proba is not None:
        # Use probabilities if available
        if y_proba.ndim == 2:
            if y_proba.shape[1] == 2:
                return float(sk_metrics.roc_auc_score(y_true, y_proba[:, 1]))
            else:
                return float(
                    sk_metrics.roc_auc_score(y_true, y_proba, multi_class="ovr", average="weighted")
                )
        return float(sk_metrics.roc_auc_score(y_true, y_proba))
    # Fallback: treat predictions as scores
    return float(sk_metrics.roc_auc_score(y_true, y_pred))


def _logloss(y_true, y_pred, y_proba=None):
    if y_proba is not None:
        return float(sk_metrics.log_loss(y_true, y_proba))
    return float(sk_metrics.log_loss(y_true, y_pred))


def _rmse(y_true, y_pred, y_proba=None):
    return float(np.sqrt(sk_metrics.mean_squared_error(y_true, y_pred)))


def _mse(y_true, y_pred, y_proba=None):
    return float(sk_metrics.mean_squared_error(y_true, y_pred))


def _mae(y_true, y_pred, y_proba=None):
    return float(sk_metrics.mean_absolute_error(y_true, y_pred))


def _r2(y_true, y_pred, y_proba=None):
    return float(sk_metrics.r2_score(y_true, y_pred))


def _mape(y_true, y_pred, y_proba=None):
    return float(sk_metrics.mean_absolute_percentage_error(y_true, y_pred))


# Classification metrics
register_metric("accuracy", _accuracy, higher_is_better=True)
register_metric("precision", _precision, higher_is_better=True)
register_metric("recall", _recall, higher_is_better=True)
register_metric("f1", _f1, higher_is_better=True)
register_metric("auc", _auc, higher_is_better=True)
register_metric("logloss", _logloss, higher_is_better=False)

# Regression metrics
register_metric("rmse", _rmse, higher_is_better=False)
register_metric("mse", _mse, higher_is_better=False)
register_metric("mae", _mae, higher_is_better=False)
register_metric("r2", _r2, higher_is_better=True)
register_metric("mape", _mape, higher_is_better=False)
