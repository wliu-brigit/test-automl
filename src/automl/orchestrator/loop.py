"""Main orchestration loop: the heart of the AutoML system."""

import json
import logging
import sys
from pathlib import Path

from automl.config import ProblemConfig
from automl.harness.data_manager import DataManager
from automl.harness.sandbox import ExperimentSandbox
from automl.logging_config import setup_logging
from automl.orchestrator.experiment import Experiment, ExperimentStatus
from automl.orchestrator.registry import ExperimentRegistry
from automl.templates.experiment_template import generate_run_py

logger = logging.getLogger("automl.loop")


class OrchestrationLoop:
    """
    Main loop: propose experiment -> create folder -> execute -> evaluate -> log -> repeat.

    Inspired by Karpathy's autoresearch loop, but with:
    - Folder-based isolation instead of git
    - LLM generates model.py only (run.py is harness-generated)
    - General-purpose (any tabular data, any metric)
    """

    def __init__(self, config: ProblemConfig):
        self.config = config
        setup_logging(log_dir=config.experiment_dir)
        self.data_manager = DataManager(config)
        self.registry = ExperimentRegistry(config.experiment_dir, config.primary_metric)
        self.sandbox = ExperimentSandbox(config)
        self.brain = self._create_brain(config)

    def _create_brain(self, config: ProblemConfig):
        """Factory: pick brain implementation based on config."""
        if config.brain_mode == "agentic":
            from automl.intelligence.brain_agentic import AgenticBrain
            logger.info("Using agentic brain (tool-use mode)")
            return AgenticBrain(config, self.data_manager, self.registry)
        else:
            from automl.intelligence.brain import Brain
            logger.info("Using default brain (one-shot mode)")
            return Brain(config, self.data_manager, self.registry)

    @classmethod
    def from_yaml(cls, config_path: str | Path) -> "OrchestrationLoop":
        config = ProblemConfig.from_yaml(config_path)
        return cls(config)

    def run(self) -> Experiment | None:
        """
        Run the full AutoML loop for max_experiments iterations.
        Returns the best experiment, or None if all failed.
        """
        self._setup()
        self._print_header()

        # Track all experiments
        experiments: list[Experiment] = []
        next_id = 1

        # Check for existing experiments (resume support)
        existing = self.registry.load_history()
        if existing:
            next_id = max(int(r["experiment_id"]) for r in existing) + 1
            msg = f"Resuming from experiment #{next_id} ({len(existing)} existing experiments)"
            print(f"\n{msg}")
            logger.info(msg)

        num_to_run = self.config.max_experiments
        total_after = (next_id - 1) + num_to_run  # for display only

        for turn in range(num_to_run):
            current_id = next_id + turn
            turn_number = current_id - 1  # 0-indexed for the brain

            print(f"\n{'='*60}")
            print(f"  Experiment #{current_id} (run {turn + 1}/{num_to_run})")
            print(f"{'='*60}")
            logger.info(f"Starting experiment #{current_id} (run {turn + 1}/{num_to_run})")

            # Step 1: Brain proposes
            try:
                if current_id == 1:
                    print("  Proposing baseline experiment...")
                    logger.info("Requesting baseline proposal from Brain")
                    proposal = self.brain.propose_baseline()
                else:
                    print("  Brain is analyzing history and proposing next experiment...")
                    logger.info("Requesting next proposal from Brain (turn %d/%d)", turn_number, total_after)
                    proposal = self.brain.propose_next_experiment(turn_number, total_after)
            except Exception as e:
                print(f"  ERROR: Brain failed to propose experiment: {e}")
                logger.error("Brain failed to propose experiment: %s", e, exc_info=True)
                exp = Experiment(
                    experiment_id=current_id,
                    name="brain_error",
                    description=f"Brain failed: {e}",
                    strategy="error",
                )
                exp.result = _failed_result(str(e))
                self.registry.append(exp, time_budget=self.config.training_timeout)
                experiments.append(exp)
                continue

            logger.info(
                "Brain proposed: name=%s strategy=%s description=%s",
                proposal["name"], proposal["strategy"], proposal["description"],
            )
            print(f"  Strategy: {proposal['strategy']}")
            print(f"  Name: {proposal['name']}")
            print(f"  Description: {proposal['description']}")
            if proposal.get("hypothesis"):
                print(f"  Hypothesis: {proposal['hypothesis']}")

            # Log agentic metadata if present
            agent_meta = proposal.get("_agent_meta")
            if agent_meta and agent_meta.get("num_turns", 0) > 0:
                print(f"  Agent: {agent_meta['num_turns']} turns, "
                      f"${agent_meta.get('total_cost_usd', 0):.4f}, "
                      f"{agent_meta.get('duration_ms', 0)/1000:.1f}s")
                logger.info(
                    "Agent meta: turns=%d cost=$%.4f duration=%dms",
                    agent_meta["num_turns"],
                    agent_meta.get("total_cost_usd", 0),
                    agent_meta.get("duration_ms", 0),
                )

            # Step 2: Create experiment
            exp = Experiment(
                experiment_id=current_id,
                name=proposal["name"],
                description=proposal["description"],
                strategy=proposal["strategy"],
                hypothesis=proposal.get("hypothesis", ""),
                parent_id=proposal.get("parent_id"),
                model_code=proposal["model_code"],
            )
            # Attach agentic brain metadata if present
            if proposal.get("_agent_meta"):
                exp._agent_meta = proposal["_agent_meta"]

            # Step 3: Create folder and write files
            folder = exp.create_folder(self.config.experiment_dir)
            self._write_experiment_files(exp, folder)
            print(f"  Folder: {folder}")
            logger.info("Experiment files written to %s", folder)

            # Step 4: Execute in sandbox
            print(f"  Running experiment (timeout: {self.config.training_timeout}s)...")
            logger.info("Executing experiment in sandbox")
            result = self.sandbox.run_experiment(folder)
            exp.result = result

            # Step 5: Log results
            self.registry.append(exp, time_budget=self.config.training_timeout)
            experiments.append(exp)
            logger.info(
                "Experiment #%d result: status=%s primary_metric=%s training_time=%.1fs",
                current_id, result.status.value, result.primary_metric_value,
                result.training_time_seconds,
            )

            # Step 6: Print result
            self._print_result(exp)

        # Final summary
        return self._print_summary()

    def _setup(self) -> None:
        """Validate data and initialize experiment directory."""
        if not self.config.train_data_path.exists():
            logger.error("Training data not found: %s", self.config.train_data_path)
            print(f"ERROR: Training data not found: {self.config.train_data_path}")
            sys.exit(1)
        if not self.config.test_data_path.exists():
            logger.error("Test data not found: %s", self.config.test_data_path)
            print(f"ERROR: Test data not found: {self.config.test_data_path}")
            sys.exit(1)

        self.registry.init_log()

        try:
            self.data_manager.load_train()
            self.data_manager.load_test()
            logger.info("Data loaded successfully")
        except Exception as e:
            logger.error("Failed to load data: %s", e, exc_info=True)
            print(f"ERROR: Failed to load data: {e}")
            sys.exit(1)

    def _print_header(self) -> None:
        """Print run configuration."""
        schema = self.data_manager.get_schema()
        direction = "higher" if self.config.higher_is_better else "lower"

        header = (
            f"Problem: {self.config.problem_description or self.config.problem_type} | "
            f"Target: {self.config.target_column} | "
            f"Metric: {self.config.primary_metric} ({direction} is better) | "
            f"Budget: {self.config.max_experiments} experiments, {self.config.training_timeout}s each | "
            f"Data: {schema['n_train_rows']} train / {schema['n_test_rows']} test, {schema['n_features']} features | "
            f"LLM: {self.config.llm_model}"
        )
        logger.info("AutoML run started: %s", header)

        print("\n" + "=" * 60)
        print("  AutoML — LLM-Powered Experiment Loop")
        print("=" * 60)
        print(f"  Project: {self.config.project_name}")
        print(f"  Problem: {self.config.problem_description or self.config.problem_type}")
        print(f"  Target: {self.config.target_column}")
        print(f"  Metric: {self.config.primary_metric} ({direction} is better)")
        print(f"  Budget: {self.config.max_experiments} experiments, "
              f"{self.config.training_timeout}s each")
        print(f"  Data: {schema['n_train_rows']} train / {schema['n_test_rows']} test rows, "
              f"{schema['n_features']} features")
        print(f"  LLM: {self.config.llm_model}")
        print("=" * 60)

    def _write_experiment_files(self, exp: Experiment, folder: Path) -> None:
        """Write model.py and run.py to the experiment folder."""
        (folder / "model.py").write_text(exp.model_code)

        run_code = generate_run_py(
            project_root=Path.cwd(),
            train_data_path=self.config.train_data_path.resolve(),
            test_data_path=self.config.test_data_path.resolve(),
            target_column=self.config.target_column,
            exclude_columns=self.config.exclude_columns,
            metric_names=self.config.all_metric_names(),
            primary_metric=self.config.primary_metric,
            time_budget=self.config.training_timeout,
        )
        (folder / "run.py").write_text(run_code)

        metadata = {
            "experiment_id": exp.experiment_id,
            "name": exp.name,
            "description": exp.description,
            "hypothesis": exp.hypothesis,
            "strategy": exp.strategy,
            "parent_id": exp.parent_id,
            "created_at": exp.created_at.isoformat(),
        }
        # Add agentic brain metadata if present
        agent_meta = getattr(exp, "_agent_meta", None)
        if agent_meta:
            metadata["agent_meta"] = agent_meta
        (folder / "metadata.json").write_text(json.dumps(metadata, indent=2))

    def _print_result(self, exp: Experiment) -> None:
        """Print experiment result to stdout."""
        result = exp.result
        if result is None:
            print("  Result: No result")
            return

        status_icon = {
            ExperimentStatus.SUCCESS: "OK",
            ExperimentStatus.FAILED: "FAIL",
            ExperimentStatus.TIMEOUT: "TIMEOUT",
        }.get(result.status, "??")

        print(f"  Status: [{status_icon}] {result.status.value}")

        if result.status == ExperimentStatus.SUCCESS:
            if result.train_metrics:
                train_primary = result.train_metrics.get(self.config.primary_metric)
                if train_primary is not None:
                    print(f"  train_{self.config.primary_metric}: {train_primary}")
            if result.val_metrics:
                val_primary = result.val_metrics.get(self.config.primary_metric)
                if val_primary is not None:
                    print(f"  val_{self.config.primary_metric}: {val_primary}")
            print(f"  test_{self.config.primary_metric}: {result.primary_metric_value}")
            for name, val in result.all_metrics.items():
                if name != self.config.primary_metric:
                    print(f"  {name}: {val}")
            print(f"  Training time: {result.training_time_seconds:.1f}s / {self.config.training_timeout}s budget")
            if result.training_history:
                print(f"  Training history: {len(result.training_history)} steps logged")

            best = self.registry.get_best(self.config.higher_is_better)
            if best and int(best["experiment_id"]) == exp.experiment_id:
                print(f"  *** NEW BEST ***")
        else:
            if result.error_message:
                err = result.error_message
                if len(err) > 300:
                    err = err[:300] + "..."
                print(f"  Error: {err}")

    def _print_summary(self) -> Experiment | None:
        """Print final summary and return the best experiment."""
        print("\n" + "=" * 60)
        print("  FINAL RESULTS")
        print("=" * 60)

        history = self.registry.load_history()
        successful = [r for r in history if r["status"] == "success"]
        failed = [r for r in history if r["status"] != "success"]

        print(f"  Total experiments: {len(history)}")
        print(f"  Successful: {len(successful)}")
        print(f"  Failed: {len(failed)}")

        best = self.registry.get_best(self.config.higher_is_better)
        if best:
            print(f"\n  Best experiment: #{best['experiment_id']} — {best['name']}")
            print(f"  {self.config.primary_metric}: {best['primary_metric_value']}")
            print(f"  Strategy: {best['strategy']}")
            print(f"  Description: {best['description']}")
            logger.info(
                "AutoML run complete. Best: #%s %s (%s: %s)",
                best["experiment_id"], best["name"],
                self.config.primary_metric, best["primary_metric_value"],
            )
            return Experiment(
                experiment_id=int(best["experiment_id"]),
                name=best["name"],
                description=best["description"],
                strategy=best["strategy"],
            )
        else:
            print("\n  No successful experiments.")
            logger.warning("AutoML run complete. No successful experiments.")
            return None


def _failed_result(error: str) -> "ExperimentResult":
    from automl.orchestrator.experiment import ExperimentResult
    return ExperimentResult(
        primary_metric_value=None,
        all_metrics={},
        training_time_seconds=-1,
        status=ExperimentStatus.FAILED,
        error_message=error,
    )
