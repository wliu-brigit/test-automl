"""LLM data brain — interprets exploration findings and produces insights.

Reads the deterministic profile + exploration stats, sends them to Claude,
and gets back structured insights (feature notes, key findings, interactions).
Updates the data_card.json with an 'insights' section.
"""

import json
import logging
import subprocess
import sys
from pathlib import Path

import pandas as pd

from automl.config import ProblemConfig
from automl.profiler.data_explorer import explore_dataset, format_exploration_for_llm

logger = logging.getLogger("automl.data_brain")

SYSTEM_PROMPT = """You are a data scientist analyzing a dataset before building ML models.
You receive a statistical profile and exploratory analysis of the data.
Your job is to produce actionable insights that will help an ML engineer
build better models.

Be specific and data-driven. Reference actual numbers from the analysis.
Focus on what matters for prediction, not just interesting trivia.

Return your response as a JSON object with these keys:
{
  "feature_notes": {
    "feature_name": "One sentence insight about this feature and how it relates to the target"
  },
  "key_findings": [
    "Important finding #1 with specific numbers",
    "Important finding #2"
  ],
  "suggested_interactions": ["feature1 x feature2", "feature3 x feature4"],
  "data_quality_notes": [
    "Any data quality issues or warnings"
  ]
}

Return ONLY the JSON object. No markdown fencing, no explanation outside the JSON."""


def generate_insights(
    config: ProblemConfig,
    data_card_path: Path,
    code_gen_timeout: int = 180,
) -> dict | None:
    """Generate LLM insights for a dataset.

    Reads the existing data card profile, runs exploratory analysis,
    sends both to Claude, and returns structured insights.
    """
    # Load existing profile
    with open(data_card_path) as f:
        card = json.load(f)
    profile = card.get("profile", {})

    # Load training data for exploration
    train_df = _load(config.train_data_path)

    logger.info("Running exploratory analysis on %d rows, %d features",
                len(train_df), len(profile.get("features", {})))

    # Run deterministic exploration
    findings = explore_dataset(
        train_df, config.target_column, config.exclude_columns
    )
    exploration_text = format_exploration_for_llm(findings)

    # Format the profile for context
    profile_text = _format_profile_summary(profile)

    # Build the prompt
    user_prompt = f"""Analyze this dataset and produce insights for ML model building.

## Dataset Profile
{profile_text}

## Exploratory Analysis
{exploration_text}

## Problem
{config.problem_description}
Target: {config.target_column} ({config.problem_type})
Primary metric: {config.primary_metric}

Produce your analysis as a JSON object with feature_notes, key_findings,
suggested_interactions, and data_quality_notes."""

    logger.info("Calling LLM for data insights (prompt: %d chars)", len(user_prompt))

    # Call Claude CLI
    wrapper = str(Path(__file__).parent.parent / "intelligence" / "timeout_wrapper.py")
    cmd = [
        sys.executable, wrapper, str(code_gen_timeout),
        "claude", "-p",
        "--no-session-persistence",
        "--output-format", "text",
        "--system-prompt", SYSTEM_PROMPT,
        "--model", config.llm_model,
    ]

    try:
        result = subprocess.run(
            cmd, input=user_prompt,
            capture_output=True, text=True,
        )
    except Exception as e:
        logger.error("LLM call failed: %s", e)
        return None

    if result.returncode == 124:
        logger.warning("LLM timed out after %ds", code_gen_timeout)
        return None

    if result.returncode != 0:
        logger.error("LLM failed (exit %d): %s", result.returncode,
                      (result.stderr or result.stdout)[:500])
        return None

    response = (result.stdout or "").strip()
    if not response:
        logger.error("LLM returned empty response")
        return None

    logger.info("LLM response received (%d chars)", len(response))

    # Parse JSON from response
    import re
    json_match = re.search(r"\{[\s\S]*\}", response)
    if not json_match:
        logger.error("Could not extract JSON from response")
        return None

    try:
        insights = json.loads(json_match.group())
    except json.JSONDecodeError as e:
        logger.error("JSON parse error: %s", e)
        return None

    return insights


def update_data_card_with_insights(
    data_card_path: Path,
    insights: dict,
) -> None:
    """Merge LLM insights into existing data_card.json."""
    with open(data_card_path) as f:
        card = json.load(f)

    from datetime import datetime
    insights["generated_by"] = "automl.profiler.data_brain"
    insights["generated_at"] = datetime.now().isoformat()

    card["insights"] = insights

    with open(data_card_path, "w") as f:
        json.dump(card, f, indent=2)

    logger.info("Data card updated with insights: %s", data_card_path)


def _load(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix == ".parquet":
        return pd.read_parquet(path)
    return pd.read_csv(path)


def _format_profile_summary(profile: dict) -> str:
    """Format the profile section as concise text."""
    lines = [
        f"Rows: {profile['train_rows']} train, {profile['test_rows']} test",
        f"Features: {profile['n_features']}",
        f"Target: {profile['target_column']}",
    ]

    target = profile.get("target", {})
    if target.get("type") == "classification":
        for cls, info in target.get("class_distribution", {}).items():
            lines.append(f"  Class {cls}: {info['count']} ({info['frequency']:.1%})")

    lines.append("\nFeature summary:")
    for name, fp in profile.get("features", {}).items():
        corr = fp.get("correlation_with_target")
        corr_str = f"corr={corr:+.4f}" if corr is not None else "corr=N/A"
        lines.append(
            f"  {name} ({fp['role']}) — {fp['n_unique']} unique, "
            f"{fp['missing_rate']:.1%} missing, {corr_str}"
        )

    # Ranked correlations
    ranked = profile.get("feature_correlations_ranked", [])
    if ranked:
        lines.append("\nTop predictors:")
        for fc in ranked[:5]:
            lines.append(f"  {fc['feature']}: {fc['correlation']:+.4f}")

    return "\n".join(lines)
