"""Deterministic data profiler — computes stats for every feature.

Produces the `profile` section of data_card.json. No LLM involved,
pure facts: distributions, cardinalities, null rates, correlations.
"""

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger("automl.profiler")


def profile_dataset(
    train_path: Path,
    test_path: Path,
    target_column: str,
    exclude_columns: list[str] | None = None,
) -> dict:
    """Profile training and test data. Returns the profile dict."""
    exclude_columns = exclude_columns or []

    train_df = _load(train_path)
    test_df = _load(test_path)

    feature_cols = [
        c for c in train_df.columns
        if c != target_column and c not in exclude_columns
    ]

    target = train_df[target_column]

    features = {}
    for col in feature_cols:
        series = train_df[col]
        test_series = test_df[col] if col in test_df.columns else None
        features[col] = _profile_feature(series, target, test_series)

    target_profile = _profile_target(target)

    # Feature-target correlations ranked
    correlations = []
    for col, fp in features.items():
        corr = fp.get("correlation_with_target")
        if corr is not None:
            correlations.append({"feature": col, "abs_correlation": abs(corr), "correlation": corr})
    correlations.sort(key=lambda x: x["abs_correlation"], reverse=True)

    return {
        "profile": {
            "generated_by": "automl.profiler.data_profiler",
            "train_rows": len(train_df),
            "test_rows": len(test_df),
            "n_features": len(feature_cols),
            "target_column": target_column,
            "features": features,
            "target": target_profile,
            "feature_correlations_ranked": correlations[:20],
        }
    }


def _load(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix == ".parquet":
        return pd.read_parquet(path)
    return pd.read_csv(path)


def _profile_feature(
    series: pd.Series,
    target: pd.Series,
    test_series: pd.Series | None,
) -> dict:
    """Profile a single feature column."""
    result = {
        "dtype": str(series.dtype),
        "missing_rate": round(float(series.isnull().mean()), 4),
        "missing_count": int(series.isnull().sum()),
        "n_unique": int(series.nunique()),
    }

    # Classify feature type
    if _is_numeric(series):
        result["role"] = "numerical"
        result.update(_profile_numerical(series))
        result["correlation_with_target"] = _safe_correlation(series, target)
    elif _is_categorical(series):
        result["role"] = "categorical"
        result.update(_profile_categorical(series))
        result["correlation_with_target"] = _categorical_target_correlation(series, target)
    else:
        result["role"] = "text"
        result.update(_profile_text(series))
        result["correlation_with_target"] = None

    # Train/test distribution shift check
    if test_series is not None and result["role"] == "numerical":
        result["train_test_shift"] = _check_distribution_shift(series, test_series)

    return result


def _is_numeric(series: pd.Series) -> bool:
    return pd.api.types.is_numeric_dtype(series)


def _is_categorical(series: pd.Series) -> bool:
    if pd.api.types.is_categorical_dtype(series):
        return True
    if series.dtype == object or series.dtype.name == "string":
        nunique = series.nunique()
        # Treat as categorical if low cardinality relative to row count
        return nunique <= min(50, len(series) * 0.05)
    return False


def _profile_numerical(series: pd.Series) -> dict:
    clean = series.dropna()
    if len(clean) == 0:
        return {"distribution": {}}

    deciles = {}
    for q in [0.1, 0.25, 0.5, 0.75, 0.9]:
        deciles[f"p{int(q*100)}"] = round(float(clean.quantile(q)), 4)

    return {
        "distribution": {
            "mean": round(float(clean.mean()), 4),
            "std": round(float(clean.std()), 4),
            "min": round(float(clean.min()), 4),
            "max": round(float(clean.max()), 4),
            "skewness": round(float(clean.skew()), 4),
            **deciles,
        },
        "zeros_rate": round(float((clean == 0).mean()), 4),
        "negative_rate": round(float((clean < 0).mean()), 4),
    }


def _profile_categorical(series: pd.Series) -> dict:
    clean = series.dropna().astype(str)
    vc = clean.value_counts()

    top_values = []
    for val, count in vc.head(10).items():
        top_values.append({
            "value": str(val),
            "count": int(count),
            "frequency": round(float(count / len(clean)), 4),
        })

    rare_count = int((vc <= 5).sum())

    return {
        "top_values": top_values,
        "rare_categories_count": rare_count,
    }


def _profile_text(series: pd.Series) -> dict:
    clean = series.dropna().astype(str)
    lengths = clean.str.len()

    return {
        "avg_length": round(float(lengths.mean()), 1),
        "min_length": int(lengths.min()) if len(lengths) > 0 else 0,
        "max_length": int(lengths.max()) if len(lengths) > 0 else 0,
        "sample_values": clean.head(5).tolist(),
    }


def _safe_correlation(series: pd.Series, target: pd.Series) -> float | None:
    try:
        clean_mask = series.notna() & target.notna()
        if clean_mask.sum() < 10:
            return None
        corr = float(series[clean_mask].corr(target[clean_mask]))
        return round(corr, 4) if not np.isnan(corr) else None
    except (TypeError, ValueError):
        return None


def _categorical_target_correlation(series: pd.Series, target: pd.Series) -> float | None:
    """Compute correlation between categorical feature and target using eta-squared."""
    try:
        clean_mask = series.notna() & target.notna()
        s = series[clean_mask].astype(str)
        t = target[clean_mask].astype(float)

        if s.nunique() < 2 or len(s) < 10:
            return None

        # Eta-squared: proportion of variance in target explained by categories
        grand_mean = t.mean()
        groups = t.groupby(s)
        ss_between = sum(
            len(g) * (g.mean() - grand_mean) ** 2
            for _, g in groups
        )
        ss_total = ((t - grand_mean) ** 2).sum()

        if ss_total == 0:
            return None

        eta_sq = float(ss_between / ss_total)
        return round(eta_sq, 4)
    except (TypeError, ValueError):
        return None


def _check_distribution_shift(
    train_series: pd.Series, test_series: pd.Series
) -> dict:
    """Check for train/test distribution shift on numerical features."""
    train_clean = train_series.dropna()
    test_clean = test_series.dropna()

    if len(train_clean) < 10 or len(test_clean) < 10:
        return {"shift_detected": False}

    train_mean = float(train_clean.mean())
    test_mean = float(test_clean.mean())
    train_std = float(train_clean.std())

    if train_std == 0:
        return {"shift_detected": False}

    # Normalized mean difference
    mean_diff = abs(train_mean - test_mean) / train_std

    return {
        "train_mean": round(train_mean, 4),
        "test_mean": round(test_mean, 4),
        "normalized_mean_diff": round(mean_diff, 4),
        "shift_detected": mean_diff > 0.5,
    }


def _profile_target(target: pd.Series) -> dict:
    result = {"dtype": str(target.dtype)}

    if target.nunique() <= 20:
        # Classification target
        vc = target.value_counts()
        result["type"] = "classification"
        result["n_classes"] = int(target.nunique())
        result["class_distribution"] = {
            str(k): {"count": int(v), "frequency": round(float(v / len(target)), 4)}
            for k, v in vc.items()
        }
        # Imbalance ratio
        majority = vc.max()
        minority = vc.min()
        result["imbalance_ratio"] = round(float(majority / minority), 2) if minority > 0 else float("inf")
    else:
        # Regression target
        result["type"] = "regression"
        result["distribution"] = {
            "mean": round(float(target.mean()), 4),
            "std": round(float(target.std()), 4),
            "min": round(float(target.min()), 4),
            "max": round(float(target.max()), 4),
            "skewness": round(float(target.skew()), 4),
        }

    return result


def generate_data_card(
    train_path: Path,
    test_path: Path,
    target_column: str,
    output_path: Path,
    exclude_columns: list[str] | None = None,
) -> Path:
    """Generate data_card.json from training and test data."""
    logger.info("Profiling data: train=%s test=%s target=%s", train_path, test_path, target_column)

    card = profile_dataset(train_path, test_path, target_column, exclude_columns)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(card, f, indent=2)

    logger.info("Data card written to %s", output_path)
    n_features = card["profile"]["n_features"]
    logger.info("Profiled %d features", n_features)

    return output_path
