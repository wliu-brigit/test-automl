"""Immutable evaluation harness — computes metrics on any BaseModel."""

import numpy as np
import pandas as pd

from automl.config import ProblemConfig
from automl.harness.data_manager import DataManager
from automl.interface import BaseModel
from automl.metrics import compute_metric


class Evaluator:
    """
    IMMUTABLE evaluation harness.
    Loads any model implementing BaseModel, runs transform_predict on test data,
    computes all configured metrics.
    """

    def __init__(self, config: ProblemConfig, data_manager: DataManager):
        self.config = config
        self.data_manager = data_manager

    def evaluate(
        self,
        model: BaseModel,
        X_test: pd.DataFrame,
        y_test: pd.Series,
    ) -> dict[str, float]:
        """
        Run model.transform_predict(X_test), compute all metrics.
        Returns dict of metric_name -> value.
        """
        predictions = model.transform_predict(X_test)

        y_pred_proba = None
        try:
            y_pred_proba = model.transform_predict_proba(X_test)
        except (NotImplementedError, AttributeError):
            pass

        results = {}
        for metric_name in self.config.all_metric_names():
            try:
                val = compute_metric(
                    metric_name,
                    np.array(y_test),
                    np.array(predictions),
                    y_pred_proba,
                )
                results[metric_name] = round(val, 6)
            except Exception:
                results[metric_name] = float("nan")

        return results
