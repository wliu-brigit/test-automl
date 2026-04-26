"""Problem configuration for an AutoML run."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import yaml


@dataclass
class ProblemConfig:
    """User-facing configuration. Defines data, metrics, and budget."""

    # Required fields (no defaults) — must come first
    train_data_path: Path
    test_data_path: Path
    target_column: str
    problem_type: Literal["classification", "regression", "binary_classification"]
    primary_metric: str  # e.g., "accuracy", "rmse", "auc"

    # Project identity
    project_name: str = "default"
    additional_metrics: list[str] = field(default_factory=list)
    higher_is_better: bool = True

    # Budget
    max_experiments: int = 20
    training_timeout: int = 180  # seconds — max time for model training per experiment
    code_gen_timeout: int = 180  # seconds — max time for LLM to generate model code

    # Paths
    experiment_dir: Path = field(default_factory=lambda: Path("experiments"))

    # Optional context for the LLM
    feature_descriptions: dict[str, str] = field(default_factory=dict)
    problem_description: str = ""
    exclude_columns: list[str] = field(default_factory=list)
    constraints: str = ""  # Optional user constraints for the LLM (free-text or code snippets)

    # LLM config
    llm_model: str = "sonnet"
    brain_mode: str = "default"  # "default" or "agentic"

    @classmethod
    def from_yaml(cls, path: str | Path) -> "ProblemConfig":
        """Load config from a YAML file."""
        with open(path) as f:
            raw = yaml.safe_load(f)

        problem = raw.get("problem", {})
        data = raw.get("data", {})
        evaluation = raw.get("evaluation", {})
        budget = raw.get("budget", {})
        llm = raw.get("llm", {})

        # Project name derived from config filename (e.g., titanic.yaml -> titanic)
        config_stem = Path(path).stem
        project_name = problem.get("name", config_stem)
        base_dir = Path(budget.get("experiment_dir", "experiments"))
        experiment_dir = base_dir / project_name

        return cls(
            project_name=project_name,
            train_data_path=Path(data["train_path"]),
            test_data_path=Path(data["test_path"]),
            target_column=problem["target_column"],
            problem_type=problem["problem_type"],
            primary_metric=evaluation["primary_metric"],
            additional_metrics=evaluation.get("additional_metrics", []),
            higher_is_better=evaluation.get("higher_is_better", True),
            max_experiments=budget.get("experiments", budget.get("max_experiments", 20)),
            training_timeout=budget.get("training_timeout", 180),
            code_gen_timeout=budget.get("code_gen_timeout", 180),
            experiment_dir=experiment_dir,
            feature_descriptions=data.get("feature_descriptions", {}),
            problem_description=problem.get("description", ""),
            exclude_columns=data.get("exclude_columns", []),
            constraints=problem.get("constraints", ""),
            llm_model=llm.get("model", "sonnet"),
            brain_mode=llm.get("brain_mode", "default"),
        )

    def all_metric_names(self) -> list[str]:
        """Return primary + additional metrics as a single list."""
        metrics = [self.primary_metric]
        for m in self.additional_metrics:
            if m != self.primary_metric:
                metrics.append(m)
        return metrics
