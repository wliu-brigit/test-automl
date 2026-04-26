"""Immutable data loading and schema extraction for LLM context."""

import json
from pathlib import Path

import pandas as pd

from automl.config import ProblemConfig


class DataManager:
    """
    IMMUTABLE data handler. Loads train/test data, provides schema info
    for the LLM, manages the fixed train/test split.
    """

    def __init__(self, config: ProblemConfig):
        self.config = config
        self._train_df: pd.DataFrame | None = None
        self._test_df: pd.DataFrame | None = None

    def _load_file(self, path: Path) -> pd.DataFrame:
        """Load a data file. Supports parquet and csv."""
        suffix = path.suffix.lower()
        if suffix == ".parquet":
            return pd.read_parquet(path)
        elif suffix == ".csv":
            return pd.read_csv(path)
        else:
            raise ValueError(f"Unsupported file format: {suffix}. Use .parquet or .csv")

    def _get_train_df(self) -> pd.DataFrame:
        if self._train_df is None:
            self._train_df = self._load_file(self.config.train_data_path)
        return self._train_df

    def _get_test_df(self) -> pd.DataFrame:
        if self._test_df is None:
            self._test_df = self._load_file(self.config.test_data_path)
        return self._test_df

    def load_train(self) -> tuple[pd.DataFrame, pd.Series]:
        """Load training data, split into X and y."""
        df = self._get_train_df()
        drop_cols = [self.config.target_column] + self.config.exclude_columns
        drop_cols = [c for c in drop_cols if c in df.columns]
        X = df.drop(columns=drop_cols)
        y = df[self.config.target_column]
        return X, y

    def load_test(self) -> tuple[pd.DataFrame, pd.Series]:
        """Load test data, split into X and y."""
        df = self._get_test_df()
        drop_cols = [self.config.target_column] + self.config.exclude_columns
        drop_cols = [c for c in drop_cols if c in df.columns]
        X = df.drop(columns=drop_cols)
        y = df[self.config.target_column]
        return X, y

    def get_schema(self) -> dict:
        """
        Extract data schema for LLM context. Includes column info,
        row counts, target distribution, and sample values.
        """
        train_df = self._get_train_df()
        test_df = self._get_test_df()

        drop_cols = [self.config.target_column] + self.config.exclude_columns
        feature_cols = [c for c in train_df.columns if c not in drop_cols]

        columns = []
        for col in feature_cols:
            series = train_df[col]
            col_info = {
                "name": col,
                "dtype": str(series.dtype),
                "nunique": int(series.nunique()),
                "null_pct": round(float(series.isnull().mean()), 4),
                "sample_values": series.dropna().head(5).tolist(),
            }
            if col in self.config.feature_descriptions:
                col_info["description"] = self.config.feature_descriptions[col]
            columns.append(col_info)

        target = train_df[self.config.target_column]
        if self.config.problem_type in ("classification", "binary_classification"):
            target_dist = target.value_counts().to_dict()
        else:
            target_dist = {
                "mean": round(float(target.mean()), 4),
                "std": round(float(target.std()), 4),
                "min": round(float(target.min()), 4),
                "max": round(float(target.max()), 4),
            }

        return {
            "columns": columns,
            "n_train_rows": len(train_df),
            "n_test_rows": len(test_df),
            "n_features": len(feature_cols),
            "target_column": self.config.target_column,
            "target_dtype": str(target.dtype),
            "target_distribution": target_dist,
            "problem_type": self.config.problem_type,
        }

    def get_head(self, n: int = 5) -> str:
        """Return first n rows of training data as a formatted string."""
        train_df = self._get_train_df()
        drop_cols = self.config.exclude_columns
        cols_to_show = [c for c in train_df.columns if c not in drop_cols]
        return train_df[cols_to_show].head(n).to_string(index=False)

    def format_schema_for_llm(self) -> str:
        """Format schema as a readable string for the LLM prompt."""
        schema = self.get_schema()

        lines = [
            f"Dataset: {schema['n_train_rows']} train rows, {schema['n_test_rows']} test rows, "
            f"{schema['n_features']} features",
            f"Target: '{schema['target_column']}' ({schema['target_dtype']})",
            f"Problem type: {schema['problem_type']}",
            "",
            "Target distribution:",
        ]

        for k, v in schema["target_distribution"].items():
            lines.append(f"  {k}: {v}")

        lines.append("")
        lines.append("Features:")
        lines.append(f"  {'Name':<30} {'Dtype':<12} {'Unique':<10} {'Null%':<10} Sample Values")
        lines.append("  " + "-" * 90)

        for col in schema["columns"]:
            samples = str(col["sample_values"][:3])
            if len(samples) > 40:
                samples = samples[:37] + "..."
            lines.append(
                f"  {col['name']:<30} {col['dtype']:<12} {col['nunique']:<10} "
                f"{col['null_pct']:<10} {samples}"
            )

        return "\n".join(lines)

    def load_data_card(self) -> dict | None:
        """Load data_card.json from the data directory if it exists."""
        card_path = self.config.train_data_path.parent / "data_card.json"
        if not card_path.exists():
            return None
        with open(card_path) as f:
            return json.load(f)

    def format_data_card_for_llm(self) -> str | None:
        """Format the data card as a readable string for the LLM prompt.

        Returns None if no data card exists (fall back to basic schema).
        """
        card = self.load_data_card()
        if not card:
            return None

        profile = card["profile"]
        lines = [
            f"Dataset: {profile['train_rows']} train rows, {profile['test_rows']} test rows, "
            f"{profile['n_features']} features",
            f"Target: '{profile['target_column']}' ({profile['target']['type']})",
        ]

        # Target distribution
        target = profile["target"]
        if target["type"] == "classification":
            lines.append(f"Class balance (imbalance ratio: {target.get('imbalance_ratio', 'N/A')}):")
            for cls, info in target["class_distribution"].items():
                lines.append(f"  {cls}: {info['count']} ({info['frequency']:.1%})")
        else:
            d = target["distribution"]
            lines.append(f"Target stats: mean={d['mean']}, std={d['std']}, skew={d['skewness']}")

        # Top correlations
        lines.append("")
        lines.append("Feature-target correlations (ranked by importance):")
        for fc in profile.get("feature_correlations_ranked", []):
            lines.append(f"  {fc['feature']:<25} corr={fc['correlation']:+.4f}")

        # Per-feature profiles
        lines.append("")
        lines.append("Feature profiles:")
        lines.append("-" * 100)

        for name, fp in profile["features"].items():
            role = fp["role"]
            missing = fp["missing_rate"]
            unique = fp["n_unique"]

            header = f"  {name} ({role}, {fp['dtype']}) — {unique} unique, {missing:.1%} missing"
            lines.append(header)

            if role == "numerical":
                d = fp.get("distribution", {})
                lines.append(
                    f"    Range: [{d.get('min')}, {d.get('max')}] "
                    f"Mean={d.get('mean')} Std={d.get('std')} Skew={d.get('skewness')}"
                )
                lines.append(
                    f"    Deciles: p10={d.get('p10')} p25={d.get('p25')} p50={d.get('p50')} "
                    f"p75={d.get('p75')} p90={d.get('p90')}"
                )
                if fp.get("zeros_rate", 0) > 0.01:
                    lines.append(f"    Zeros: {fp['zeros_rate']:.1%}")
                shift = fp.get("train_test_shift", {})
                if shift.get("shift_detected"):
                    lines.append(
                        f"    WARNING: train/test shift detected "
                        f"(train_mean={shift['train_mean']}, test_mean={shift['test_mean']})"
                    )

            elif role == "categorical":
                top = fp.get("top_values", [])[:5]
                vals = ", ".join(f"{v['value']}({v['frequency']:.0%})" for v in top)
                lines.append(f"    Top values: {vals}")
                if fp.get("rare_categories_count", 0) > 0:
                    lines.append(f"    Rare categories (<=5 samples): {fp['rare_categories_count']}")

            elif role == "text":
                lines.append(f"    Avg length: {fp.get('avg_length')} chars")
                samples = fp.get("sample_values", [])[:3]
                if samples:
                    lines.append(f"    Samples: {samples}")

        # LLM insights section if present
        insights = card.get("insights")
        if insights:
            lines.append("")
            lines.append("Data insights (LLM-generated):")
            lines.append("-" * 100)
            for name, note in insights.get("feature_notes", {}).items():
                lines.append(f"  {name}: {note}")
            findings = insights.get("key_findings", [])
            if findings:
                lines.append("")
                lines.append("  Key findings:")
                for f in findings:
                    lines.append(f"    - {f}")

        return "\n".join(lines)
