"""Experiment registry: append-only TSV log and history reader."""

import csv
import json
from datetime import datetime
from pathlib import Path

from automl.orchestrator.experiment import Experiment, ExperimentResult, ExperimentStatus


TSV_COLUMNS = [
    "experiment_id",
    "name",
    "strategy",
    "primary_metric",
    "primary_metric_value",
    "all_metrics",
    "val_metrics",
    "train_metrics",
    "status",
    "training_time",
    "time_budget",
    "description",
    "parent_id",
    "timestamp",
]


class ExperimentRegistry:
    """Append-only TSV log + experiment history reader."""

    def __init__(self, experiment_dir: Path, primary_metric: str):
        self.experiment_dir = experiment_dir
        self.primary_metric = primary_metric
        self.log_path = experiment_dir / "experiment_log.tsv"

    def init_log(self) -> None:
        """Create the TSV log file with headers if it doesn't exist."""
        if not self.log_path.exists():
            self.experiment_dir.mkdir(parents=True, exist_ok=True)
            with open(self.log_path, "w", newline="") as f:
                writer = csv.writer(f, delimiter="\t")
                writer.writerow(TSV_COLUMNS)

    def append(self, experiment: Experiment, time_budget: int | None = None) -> None:
        """Append one experiment result to the TSV log."""
        result = experiment.result
        if result is None:
            return

        row = [
            experiment.experiment_id,
            experiment.name,
            experiment.strategy,
            self.primary_metric,
            f"{result.primary_metric_value:.6f}" if result.primary_metric_value is not None else "N/A",
            json.dumps(result.all_metrics),
            json.dumps(result.val_metrics),
            json.dumps(result.train_metrics),
            result.status.value,
            f"{result.training_time_seconds:.2f}",
            time_budget if time_budget is not None else "",
            experiment.description,
            experiment.parent_id if experiment.parent_id is not None else "",
            experiment.created_at.isoformat(),
        ]

        with open(self.log_path, "a", newline="") as f:
            writer = csv.writer(f, delimiter="\t")
            writer.writerow(row)

    def load_history(self) -> list[dict]:
        """Load all past experiments as list of dicts."""
        if not self.log_path.exists():
            return []

        rows = []
        with open(self.log_path, newline="") as f:
            reader = csv.DictReader(f, delimiter="\t")
            for row in reader:
                rows.append(row)
        return rows

    def get_best(self, higher_is_better: bool) -> dict | None:
        """Return the best experiment so far based on primary metric."""
        history = self.load_history()
        successful = [
            r for r in history
            if r["status"] == "success" and r["primary_metric_value"] != "N/A"
        ]
        if not successful:
            return None

        return sorted(
            successful,
            key=lambda r: float(r["primary_metric_value"]),
            reverse=higher_is_better,
        )[0]

    def format_history_for_llm(self) -> str:
        """Format experiment history as a readable table for the LLM prompt.

        Includes test metrics, val metrics, and training history summaries
        so the LLM can reason about overfitting and parameter tuning.
        """
        history = self.load_history()
        if not history:
            return "No experiments have been run yet."

        lines = [
            f"{'ID':<5} {'Name':<30} {'Strategy':<22} "
            f"train_{self.primary_metric:<8} val_{self.primary_metric:<10} test_{self.primary_metric:<10} "
            f"{'Status':<10} {'Time(s)':<10} {'Budget(s)':<10} Description"
        ]
        lines.append("-" * 155)

        for row in history:
            test_val = row["primary_metric_value"]

            # Parse val metrics
            val_val = "N/A"
            val_metrics_str = row.get("val_metrics", "{}")
            if val_metrics_str:
                try:
                    vm = json.loads(val_metrics_str)
                    if self.primary_metric in vm:
                        val_val = f"{vm[self.primary_metric]:.6f}"
                except (json.JSONDecodeError, TypeError):
                    pass

            # Parse train metrics
            train_val = "N/A"
            train_metrics_str = row.get("train_metrics", "{}")
            if train_metrics_str:
                try:
                    tm = json.loads(train_metrics_str)
                    if self.primary_metric in tm:
                        train_val = f"{tm[self.primary_metric]:.6f}"
                except (json.JSONDecodeError, TypeError):
                    pass

            time_budget = row.get("time_budget", "N/A")

            lines.append(
                f"{row['experiment_id']:<5} {row['name']:<30} {row['strategy']:<22} "
                f"{train_val:<12} {val_val:<14} {test_val:<14} "
                f"{row['status']:<10} {row['training_time']:<10} {str(time_budget):<10} "
                f"{row['description'][:50]}"
            )

            # Add training history summary if available
            history_summary = self._get_training_history_summary(int(row["experiment_id"]))
            if history_summary:
                lines.append(f"      Training curve: {history_summary}")

        return "\n".join(lines)

    def _get_training_history_summary(self, experiment_id: int) -> str | None:
        """Read training history from result.json and summarize it."""
        history = self.load_history()
        for row in history:
            if int(row["experiment_id"]) == experiment_id:
                name = row["name"]
                safe_name = "".join(
                    c if c.isalnum() or c == "_" else "_" for c in name.lower()
                )
                folder = self.experiment_dir / f"{experiment_id:03d}_{safe_name}"
                result_json = folder / "result.json"
                if result_json.exists():
                    try:
                        with open(result_json) as f:
                            data = json.load(f)
                        th = data.get("training_history")
                        if th and len(th) > 0:
                            # Summarize: first, best, last values
                            key = next(
                                (k for k in th[0] if "val" in k.lower()),
                                next((k for k in th[0] if k != "iteration"), None),
                            )
                            if key:
                                vals = [step[key] for step in th if key in step]
                                if vals:
                                    best_idx = max(range(len(vals)), key=lambda i: vals[i])
                                    return (
                                        f"{key}: start={vals[0]:.4f} "
                                        f"best={vals[best_idx]:.4f}@step{best_idx+1} "
                                        f"end={vals[-1]:.4f} ({len(vals)} steps)"
                                    )
                    except Exception:
                        pass
        return None

    def get_experiment_code(self, experiment_id: int) -> str | None:
        """Read the model.py code from an experiment folder."""
        history = self.load_history()
        for row in history:
            if int(row["experiment_id"]) == experiment_id:
                name = row["name"]
                # Reconstruct folder name
                safe_name = "".join(
                    c if c.isalnum() or c == "_" else "_" for c in name.lower()
                )
                folder = self.experiment_dir / f"{int(row['experiment_id']):03d}_{safe_name}"
                model_py = folder / "model.py"
                if model_py.exists():
                    return model_py.read_text()
        return None
