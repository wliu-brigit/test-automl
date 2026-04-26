"""Standardized model interface for all AutoML experiments."""

from abc import ABC, abstractmethod
from typing import Any

import numpy as np
import pandas as pd


class BaseModel(ABC):
    """
    Every LLM-generated experiment must define `class Model(BaseModel)`.
    The harness only talks to this interface — model internals can be anything.
    """

    @abstractmethod
    def fit(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_val: pd.DataFrame | None = None,
        y_val: pd.Series | None = None,
    ) -> "BaseModel":
        """Train the model.

        The harness provides an 80/20 validation split from the training data.
        Use X_val/y_val for:
        - Early stopping (gradient boosting, neural nets)
        - Internal hyperparameter tuning
        - Tracking per-iteration validation metrics

        Store validation metrics in self.training_history if you want
        them logged (list of dicts, one per iteration/epoch).

        Returns self for chaining.
        """
        ...

    @abstractmethod
    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Feature engineering / preprocessing step.
        Takes raw features, returns transformed features.
        Called on both train and test data.
        """
        ...

    @abstractmethod
    def transform_predict(self, X: pd.DataFrame) -> np.ndarray:
        """
        Full pipeline: transform + predict in one call.
        Returns predictions (class labels for classification,
        continuous values for regression).
        """
        ...

    def transform_predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """
        Optional: transform + predict_proba for classification.
        Returns probability estimates.
        """
        raise NotImplementedError("predict_proba not supported by this model")

    @abstractmethod
    def save(self, path: str) -> None:
        """Serialize model to disk."""
        ...

    @classmethod
    @abstractmethod
    def load(cls, path: str) -> "BaseModel":
        """Deserialize model from disk."""
        ...

    def get_params(self) -> dict[str, Any]:
        """Return model hyperparameters for logging. Optional override."""
        return {}

    def get_training_history(self) -> list[dict[str, float]] | None:
        """Return per-iteration/epoch validation metrics.

        Example return value:
            [
                {"iteration": 1, "val_auc": 0.82, "train_auc": 0.85},
                {"iteration": 2, "val_auc": 0.84, "train_auc": 0.87},
                ...
            ]

        The harness logs this so the LLM can see training dynamics
        and make better decisions about hyperparameters.

        Default: returns self.training_history if it exists, else None.
        """
        return getattr(self, "training_history", None)
