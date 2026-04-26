"""Subprocess sandbox for running experiments in isolation."""

import json
import logging
import re
import subprocess
from pathlib import Path

from automl.config import ProblemConfig

logger = logging.getLogger("automl.sandbox")
from automl.orchestrator.experiment import ExperimentResult, ExperimentStatus


class ExperimentSandbox:
    """
    Runs experiment code in an isolated subprocess.
    Each experiment folder contains a harness-generated run.py.
    Output is captured and parsed for grep-friendly key: value lines.
    """

    def __init__(self, config: ProblemConfig):
        self.config = config
        self.timeout = config.training_timeout

    def run_experiment(self, experiment_folder: Path) -> ExperimentResult:
        """
        Execute run.py inside the experiment folder via uv run.
        Returns parsed ExperimentResult.
        """
        run_py = experiment_folder / "run.py"
        log_path = experiment_folder / "run.log"

        logger.info("Running experiment: %s", experiment_folder.name)

        if not run_py.exists():
            return ExperimentResult(
                primary_metric_value=None,
                all_metrics={},
                training_time_seconds=-1,
                status=ExperimentStatus.FAILED,
                error_message=f"run.py not found in {experiment_folder}",
            )

        try:
            # Use absolute path for run.py so it works regardless of cwd
            result = subprocess.run(
                ["uv", "run", "--project", str(experiment_folder.resolve().parent.parent),
                 "python", str(run_py.resolve())],
                capture_output=True,
                text=True,
                timeout=self.timeout + 60,  # grace period beyond training budget
                cwd=str(experiment_folder.resolve()),
            )

            # Write full output to log
            stdout = result.stdout
            stderr = result.stderr
            with open(log_path, "w") as f:
                f.write("=== STDOUT ===\n")
                f.write(stdout)
                f.write("\n=== STDERR ===\n")
                f.write(stderr)

            logger.info("Experiment stdout:\n%s", stdout[:1000] if stdout else "(empty)")
            if stderr:
                logger.warning("Experiment stderr:\n%s", stderr[:1000])

            parsed = self._parse_output(stdout, stderr, result.returncode)

            # Enrich with val_metrics and training_history from result.json
            result_json_path = experiment_folder / "result.json"
            if result_json_path.exists():
                try:
                    with open(result_json_path) as f:
                        result_data = json.load(f)
                    parsed.val_metrics = result_data.get("val_metrics", {})
                    parsed.train_metrics = result_data.get("train_metrics", {})
                    parsed.training_history = result_data.get("training_history")
                except Exception:
                    pass

            return parsed

        except subprocess.TimeoutExpired:
            msg = f"training_timeout: experiment exceeded {self.timeout + 60}s limit"
            logger.error(msg)
            with open(log_path, "w") as f:
                f.write(f"TIMEOUT: {msg}\n")

            return ExperimentResult(
                primary_metric_value=None,
                all_metrics={},
                training_time_seconds=float(self.timeout),
                status=ExperimentStatus.TIMEOUT,
                error_message=msg,
            )

        except Exception as e:
            msg = f"Sandbox error: {e}"
            logger.error(msg, exc_info=True)
            with open(log_path, "w") as f:
                f.write(f"SANDBOX ERROR: {e}\n")

            return ExperimentResult(
                primary_metric_value=None,
                all_metrics={},
                training_time_seconds=-1,
                status=ExperimentStatus.FAILED,
                error_message=msg,
            )

    def _parse_output(
        self, stdout: str, stderr: str, returncode: int
    ) -> ExperimentResult:
        """Parse grep-friendly output from run.py stdout."""

        def _extract(key: str) -> str | None:
            pattern = rf"^{re.escape(key)}:\s*(.+)$"
            match = re.search(pattern, stdout, re.MULTILINE)
            return match.group(1).strip() if match else None

        status_str = _extract("status")
        training_time_str = _extract("training_time")
        primary_metric_str = _extract("primary_metric")
        error_str = _extract("error")

        # Parse all metric_ lines
        all_metrics: dict[str, float] = {}
        for match in re.finditer(r"^metric_(\w+):\s*(.+)$", stdout, re.MULTILINE):
            metric_name = match.group(1)
            metric_val = match.group(2).strip()
            if metric_val != "None":
                try:
                    all_metrics[metric_name] = float(metric_val)
                except ValueError:
                    pass

        # Determine status
        if status_str == "success" and returncode == 0:
            status = ExperimentStatus.SUCCESS
        elif status_str == "failed" or returncode != 0:
            status = ExperimentStatus.FAILED
        else:
            status = ExperimentStatus.FAILED

        # Parse primary metric
        primary_metric_value = None
        if primary_metric_str and primary_metric_str != "None":
            try:
                primary_metric_value = float(primary_metric_str)
            except ValueError:
                pass

        # Parse training time
        training_time = -1.0
        if training_time_str:
            try:
                training_time = float(training_time_str)
            except ValueError:
                pass

        return ExperimentResult(
            primary_metric_value=primary_metric_value,
            all_metrics=all_metrics,
            training_time_seconds=training_time,
            status=status,
            error_message=error_str or ("" if status == ExperimentStatus.SUCCESS else stderr[-500:] if stderr else "Unknown error"),
        )
