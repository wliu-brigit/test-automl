"""Exploratory data analysis — computes rich stats for LLM interpretation.

Produces cross-tabs, group-level target rates, missing value patterns,
feature interactions, and distribution summaries that go beyond the basic
profiler. These stats are passed to the LLM data brain to generate insights.
"""

import itertools
import logging

import numpy as np
import pandas as pd

logger = logging.getLogger("automl.explorer")


def explore_dataset(
    train_df: pd.DataFrame,
    target_column: str,
    exclude_columns: list[str] | None = None,
) -> dict:
    """Run exploratory analysis on training data. Returns structured findings."""
    exclude_columns = exclude_columns or []
    feature_cols = [c for c in train_df.columns if c != target_column and c not in exclude_columns]
    target = train_df[target_column]

    findings = {}

    # 1. Target rate by categorical features (cross-tabs)
    findings["target_rates_by_category"] = _target_rates_by_category(
        train_df, feature_cols, target
    )

    # 2. Target rate by numerical bins
    findings["target_rates_by_bins"] = _target_rates_by_bins(
        train_df, feature_cols, target
    )

    # 3. Missing value patterns
    findings["missing_patterns"] = _missing_patterns(train_df, feature_cols, target)

    # 4. Feature interactions (top pairs)
    findings["feature_interactions"] = _feature_interactions(
        train_df, feature_cols, target
    )

    # 5. Outlier analysis
    findings["outliers"] = _outlier_analysis(train_df, feature_cols)

    # 6. High-cardinality text field analysis
    findings["text_patterns"] = _text_field_patterns(train_df, feature_cols, target)

    return findings


def _target_rates_by_category(
    df: pd.DataFrame, feature_cols: list[str], target: pd.Series
) -> dict:
    """Compute target rate per category for categorical features."""
    results = {}
    for col in feature_cols:
        series = df[col]
        if not (pd.api.types.is_categorical_dtype(series) or series.dtype == object
                or series.dtype.name == "string"):
            # Also handle low-cardinality numericals
            if pd.api.types.is_numeric_dtype(series) and series.nunique() <= 10:
                pass  # include it
            else:
                continue

        groups = target.groupby(series.astype(str).fillna("_MISSING_"))
        if groups.ngroups > 20:
            continue

        rates = groups.agg(["mean", "count"])
        rates.columns = ["survival_rate", "count"]
        rates = rates.sort_values("survival_rate", ascending=False)

        results[col] = [
            {"value": str(idx), "target_rate": round(float(row["survival_rate"]), 4),
             "count": int(row["count"])}
            for idx, row in rates.iterrows()
        ]

    return results


def _target_rates_by_bins(
    df: pd.DataFrame, feature_cols: list[str], target: pd.Series
) -> dict:
    """Bin numerical features and compute target rate per bin."""
    results = {}
    for col in feature_cols:
        series = df[col]
        if not pd.api.types.is_numeric_dtype(series):
            continue
        if series.nunique() <= 10:
            continue  # already handled by category analysis

        clean_mask = series.notna()
        if clean_mask.sum() < 20:
            continue

        try:
            bins = pd.qcut(series[clean_mask], q=5, duplicates="drop")
            rates = target[clean_mask].groupby(bins).agg(["mean", "count"])
            rates.columns = ["target_rate", "count"]

            results[col] = [
                {"bin": str(idx), "target_rate": round(float(row["target_rate"]), 4),
                 "count": int(row["count"])}
                for idx, row in rates.iterrows()
            ]
        except (ValueError, TypeError):
            continue

    return results


def _missing_patterns(
    df: pd.DataFrame, feature_cols: list[str], target: pd.Series
) -> dict:
    """Analyze missing value patterns and their relationship to target."""
    results = {}
    for col in feature_cols:
        missing_rate = df[col].isnull().mean()
        if missing_rate < 0.01:
            continue

        is_missing = df[col].isnull()
        target_when_missing = float(target[is_missing].mean()) if is_missing.sum() > 5 else None
        target_when_present = float(target[~is_missing].mean()) if (~is_missing).sum() > 5 else None

        results[col] = {
            "missing_rate": round(float(missing_rate), 4),
            "target_rate_when_missing": round(target_when_missing, 4) if target_when_missing else None,
            "target_rate_when_present": round(target_when_present, 4) if target_when_present else None,
            "missingness_predictive": (
                target_when_missing is not None and target_when_present is not None
                and abs(target_when_missing - target_when_present) > 0.05
            ),
        }

    return results


def _feature_interactions(
    df: pd.DataFrame, feature_cols: list[str], target: pd.Series
) -> list[dict]:
    """Find top feature interactions by computing group target rates."""
    # Focus on categorical x categorical and categorical x binned-numerical
    cat_cols = []
    for col in feature_cols:
        series = df[col]
        if pd.api.types.is_categorical_dtype(series) or series.dtype == object:
            if series.nunique() <= 10:
                cat_cols.append(col)
        elif pd.api.types.is_numeric_dtype(series) and series.nunique() <= 10:
            cat_cols.append(col)

    interactions = []
    for col1, col2 in itertools.combinations(cat_cols, 2):
        try:
            group_key = df[col1].astype(str) + "_" + df[col2].astype(str)
            group_rates = target.groupby(group_key).agg(["mean", "count"])
            group_rates.columns = ["target_rate", "count"]
            group_rates = group_rates[group_rates["count"] >= 10]

            if len(group_rates) < 2:
                continue

            # Measure interaction strength: range of target rates across groups
            rate_range = float(group_rates["target_rate"].max() - group_rates["target_rate"].min())

            top_group = group_rates["target_rate"].idxmax()
            bottom_group = group_rates["target_rate"].idxmin()

            interactions.append({
                "features": [col1, col2],
                "interaction_strength": round(rate_range, 4),
                "highest_group": {"key": str(top_group),
                                  "target_rate": round(float(group_rates.loc[top_group, "target_rate"]), 4),
                                  "count": int(group_rates.loc[top_group, "count"])},
                "lowest_group": {"key": str(bottom_group),
                                 "target_rate": round(float(group_rates.loc[bottom_group, "target_rate"]), 4),
                                 "count": int(group_rates.loc[bottom_group, "count"])},
            })
        except (ValueError, TypeError, KeyError):
            continue

    interactions.sort(key=lambda x: x["interaction_strength"], reverse=True)
    return interactions[:10]


def _outlier_analysis(df: pd.DataFrame, feature_cols: list[str]) -> dict:
    """Detect outliers in numerical features using IQR method."""
    results = {}
    for col in feature_cols:
        series = df[col]
        if not pd.api.types.is_numeric_dtype(series):
            continue

        clean = series.dropna()
        if len(clean) < 20:
            continue

        q1 = float(clean.quantile(0.25))
        q3 = float(clean.quantile(0.75))
        iqr = q3 - q1
        if iqr == 0:
            continue

        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        n_outliers = int(((clean < lower) | (clean > upper)).sum())

        if n_outliers > 0:
            results[col] = {
                "n_outliers": n_outliers,
                "outlier_rate": round(float(n_outliers / len(clean)), 4),
                "lower_bound": round(lower, 4),
                "upper_bound": round(upper, 4),
            }

    return results


def _text_field_patterns(
    df: pd.DataFrame, feature_cols: list[str], target: pd.Series
) -> dict:
    """Extract patterns from high-cardinality text fields."""
    results = {}
    for col in feature_cols:
        series = df[col]
        if series.dtype not in (object, "string", "str") and not hasattr(series, "str"):
            continue
        if series.nunique() < 20:
            continue  # low cardinality, already covered

        clean = series.dropna().astype(str)

        # Check for extractable patterns
        patterns = {}

        # Common delimiter patterns
        if clean.str.contains(",").mean() > 0.5:
            patterns["has_comma_delimiter"] = True
            # Try extracting before-comma part
            prefix = clean.str.split(",").str[0]
            prefix_nunique = prefix.nunique()
            patterns["prefix_before_comma_unique"] = int(prefix_nunique)

        if clean.str.contains(r"\.", regex=True).mean() > 0.3:
            patterns["has_period"] = True

        # Check for title-like patterns (Mr., Mrs., etc.)
        import re
        title_matches = clean.apply(lambda x: bool(re.search(r" ([A-Za-z]+)\.", x)))
        if title_matches.mean() > 0.5:
            titles = clean.str.extract(r" ([A-Za-z]+)\.", expand=False)
            title_counts = titles.value_counts().head(10)
            patterns["extractable_titles"] = {
                str(k): int(v) for k, v in title_counts.items()
            }

            # Title x target rate
            title_target_rates = target.groupby(titles).mean()
            patterns["title_target_rates"] = {
                str(k): round(float(v), 4) for k, v in title_target_rates.items()
            }

        # Check for letter prefix (like cabin deck)
        first_chars = clean.str[0]
        if first_chars.nunique() <= 20:
            char_counts = first_chars.value_counts().head(10)
            patterns["first_char_distribution"] = {
                str(k): int(v) for k, v in char_counts.items()
            }
            # First char x target rate
            char_target = target[series.notna()].groupby(first_chars).mean()
            patterns["first_char_target_rates"] = {
                str(k): round(float(v), 4) for k, v in char_target.items()
            }

        if patterns:
            results[col] = patterns

    return results


def format_exploration_for_llm(findings: dict) -> str:
    """Format exploration findings as a readable string for the LLM."""
    lines = []

    # Target rates by category
    cat_rates = findings.get("target_rates_by_category", {})
    if cat_rates:
        lines.append("## Target Rate by Category")
        for col, groups in cat_rates.items():
            lines.append(f"\n  {col}:")
            for g in groups:
                bar = "#" * int(g["target_rate"] * 20)
                lines.append(
                    f"    {g['value']:<20} rate={g['target_rate']:.3f} n={g['count']:<5} {bar}"
                )

    # Target rates by bins
    bin_rates = findings.get("target_rates_by_bins", {})
    if bin_rates:
        lines.append("\n## Target Rate by Numerical Bins")
        for col, bins in bin_rates.items():
            lines.append(f"\n  {col}:")
            for b in bins:
                bar = "#" * int(b["target_rate"] * 20)
                lines.append(
                    f"    {b['bin']:<30} rate={b['target_rate']:.3f} n={b['count']:<5} {bar}"
                )

    # Missing patterns
    missing = findings.get("missing_patterns", {})
    if missing:
        lines.append("\n## Missing Value Analysis")
        for col, info in missing.items():
            predictive = "YES - predictive" if info["missingness_predictive"] else "no"
            lines.append(
                f"  {col}: {info['missing_rate']:.1%} missing — "
                f"target_rate_when_missing={info['target_rate_when_missing']}, "
                f"target_rate_when_present={info['target_rate_when_present']} "
                f"({predictive})"
            )

    # Interactions
    interactions = findings.get("feature_interactions", [])
    if interactions:
        lines.append("\n## Feature Interactions (top pairs by target rate spread)")
        for ix in interactions:
            lines.append(
                f"  {ix['features'][0]} x {ix['features'][1]}: "
                f"spread={ix['interaction_strength']:.3f} — "
                f"highest: {ix['highest_group']['key']} "
                f"(rate={ix['highest_group']['target_rate']:.3f}, n={ix['highest_group']['count']}), "
                f"lowest: {ix['lowest_group']['key']} "
                f"(rate={ix['lowest_group']['target_rate']:.3f}, n={ix['lowest_group']['count']})"
            )

    # Text patterns
    text = findings.get("text_patterns", {})
    if text:
        lines.append("\n## Text Field Patterns")
        for col, patterns in text.items():
            lines.append(f"\n  {col}:")
            if "extractable_titles" in patterns:
                lines.append("    Extractable titles found:")
                for title, count in patterns["extractable_titles"].items():
                    rate = patterns.get("title_target_rates", {}).get(title, "?")
                    lines.append(f"      {title:<15} count={count:<5} target_rate={rate}")
            if "first_char_distribution" in patterns:
                lines.append("    First character distribution:")
                for char, count in patterns["first_char_distribution"].items():
                    rate = patterns.get("first_char_target_rates", {}).get(char, "?")
                    lines.append(f"      {char}: count={count}, target_rate={rate}")

    # Outliers
    outliers = findings.get("outliers", {})
    if outliers:
        lines.append("\n## Outlier Analysis (IQR method)")
        for col, info in outliers.items():
            lines.append(
                f"  {col}: {info['n_outliers']} outliers ({info['outlier_rate']:.1%}) "
                f"outside [{info['lower_bound']:.2f}, {info['upper_bound']:.2f}]"
            )

    return "\n".join(lines)
