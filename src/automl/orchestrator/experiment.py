"""Experiment dataclass and folder management."""

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from pathlib import Path


class ExperimentStatus(Enum):
    PENDING = "pending"
    RUNNING = "running"
    SUCCESS = "success"
    FAILED = "failed"
    TIMEOUT = "timeout"


@dataclass
class ExperimentResult:
    """Structured result of one experiment run."""

    primary_metric_value: float | None
    all_metrics: dict[str, float]
    training_time_seconds: float
    status: ExperimentStatus
    error_message: str = ""
    val_metrics: dict[str, float] = field(default_factory=dict)
    train_metrics: dict[str, float] = field(default_factory=dict)
    training_history: list[dict[str, float]] | None = None


@dataclass
class Experiment:
    """One experiment iteration."""

    experiment_id: int
    name: str  # e.g., "xgboost_tuned"
    description: str  # What the model does (1-2 sentences)
    strategy: str  # "baseline", "hyperparameter_tuning", "feature_engineering", "new_model", "ensemble"
    hypothesis: str = ""  # Why this should improve over previous experiments
    parent_id: int | None = None

    folder: Path = field(default_factory=lambda: Path(""))
    created_at: datetime = field(default_factory=datetime.now)
    result: ExperimentResult | None = None

    model_code: str = ""

    def folder_name(self) -> str:
        safe_name = "".join(c if c.isalnum() or c == "_" else "_" for c in self.name.lower())
        return f"{self.experiment_id:03d}_{safe_name}"

    def create_folder(self, base_dir: Path) -> Path:
        """Create the experiment folder and return its path."""
        self.folder = base_dir / self.folder_name()
        self.folder.mkdir(parents=True, exist_ok=True)
        (self.folder / "model_artifact").mkdir(exist_ok=True)
        return self.folder
