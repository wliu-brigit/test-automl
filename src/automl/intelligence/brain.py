"""LLM intelligence layer: reads experiment history, proposes next experiment."""

import json
import logging
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

from automl.config import ProblemConfig

logger = logging.getLogger("automl.brain")
from automl.harness.data_manager import DataManager
from automl.intelligence.prompts import (
    build_baseline_prompt,
    build_system_prompt,
    build_user_prompt,
)
from automl.orchestrator.registry import ExperimentRegistry


class Brain:
    """
    LLM intelligence layer. Each call is stateless — the brain receives
    full context (schema, history, best code) and returns the next experiment.

    Uses Claude Code CLI (`claude -p`) as the backend — no API key needed,
    leverages the user's existing Claude Code authentication.

    V1: single Claude CLI call per turn.
    Future V2: agentic multi-turn exploration within a single turn.
    """

    def __init__(
        self,
        config: ProblemConfig,
        data_manager: DataManager,
        registry: ExperimentRegistry,
    ):
        self.config = config
        self.data_manager = data_manager
        self.registry = registry

        # Verify claude CLI is available
        if not shutil.which("claude"):
            raise RuntimeError(
                "Claude Code CLI not found. Install it or add it to PATH."
            )

    def propose_next_experiment(
        self,
        turn_number: int,
        max_turns: int,
    ) -> dict:
        """
        Ask the LLM to propose the next experiment.

        Returns:
            {
                "model_code": str,
                "name": str,
                "description": str,
                "strategy": str,
                "parent_id": int | None,
            }
        """
        # Gather context — use data card if available, fall back to basic schema
        data_card_text = self.data_manager.format_data_card_for_llm()
        schema_text = data_card_text or self.data_manager.format_schema_for_llm()
        head_text = self.data_manager.get_head(5)
        history_text = self.registry.format_history_for_llm()

        # Get best experiment code
        best = self.registry.get_best(self.config.higher_is_better)
        best_code = None
        best_id = None
        best_score = None
        if best:
            best_id = int(best["experiment_id"])
            best_score = float(best["primary_metric_value"])
            best_code = self.registry.get_experiment_code(best_id)

        # Get last experiment code
        history = self.registry.load_history()
        last_code = None
        last_id = None
        last_score = None
        last_status = None
        if history:
            last = history[-1]
            last_id = int(last["experiment_id"])
            last_score = last["primary_metric_value"]
            last_status = last["status"]
            last_code = self.registry.get_experiment_code(last_id)

        user_prompt = build_user_prompt(
            problem_description=self.config.problem_description,
            problem_type=self.config.problem_type,
            primary_metric=self.config.primary_metric,
            higher_is_better=self.config.higher_is_better,
            time_budget=self.config.training_timeout,
            schema_text=schema_text,
            head_text=head_text,
            history_text=history_text,
            best_code=best_code,
            best_id=best_id,
            best_score=best_score,
            last_code=last_code,
            last_id=last_id,
            last_score=last_score,
            last_status=last_status,
            turn_number=turn_number,
            max_turns=max_turns,
            constraints=self.config.constraints,
        )

        return self._call_llm(user_prompt)

    def propose_baseline(self) -> dict:
        """Generate the first baseline experiment."""
        data_card_text = self.data_manager.format_data_card_for_llm()
        schema_text = data_card_text or self.data_manager.format_schema_for_llm()
        head_text = self.data_manager.get_head(5)

        user_prompt = build_baseline_prompt(
            problem_type=self.config.problem_type,
            primary_metric=self.config.primary_metric,
            higher_is_better=self.config.higher_is_better,
            time_budget=self.config.training_timeout,
            schema_text=schema_text,
            head_text=head_text,
            constraints=self.config.constraints,
        )

        return self._call_llm(user_prompt)

    def _call_llm(self, user_prompt: str, max_retries: int = 3) -> dict:
        """Call Claude Code CLI in print mode and parse the response.

        Uses an external timeout_wrapper.py script that enforces wall-clock
        timeout via signal.alarm (kernel-level). This is the only reliable
        timeout mechanism — Python's subprocess.communicate(timeout=) and
        threading.Timer both fail in certain execution contexts.

        Exit code 124 from the wrapper = timeout (same as GNU coreutils timeout).
        """
        system_prompt = build_system_prompt()
        llm_timeout = self.config.code_gen_timeout

        wrapper = str(Path(__file__).parent / "timeout_wrapper.py")

        # The wrapper runs: python timeout_wrapper.py <seconds> claude -p ...
        # Use sys.executable so we use the same Python (uv venv) as the parent
        cmd = [
            sys.executable, wrapper, str(llm_timeout),
            "claude",
            "-p",
            "--no-session-persistence",
            "--output-format", "text",
            "--system-prompt", system_prompt,
            "--model", self.config.llm_model,
            "--max-budget-usd", "1.00",
        ]

        last_error = None
        for attempt in range(1, max_retries + 1):
            logger.info(
                "Calling Claude CLI (model=%s, attempt %d/%d, timeout=%ds)",
                self.config.llm_model, attempt, max_retries, llm_timeout,
            )

            try:
                result = subprocess.run(
                    cmd,
                    input=user_prompt,
                    capture_output=True,
                    text=True,
                )
            except Exception as e:
                last_error = f"subprocess error: {e}"
                logger.warning("Attempt %d/%d: %s", attempt, max_retries, last_error)
                if attempt < max_retries:
                    time.sleep(5)
                continue

            if result.returncode == 124:
                last_error = f"code_gen_timeout: LLM exceeded {llm_timeout}s limit"
                logger.warning("Attempt %d/%d: %s", attempt, max_retries, last_error)
                if attempt < max_retries:
                    time.sleep(5)
                continue

            if result.returncode != 0:
                err = (result.stderr or "").strip() or (result.stdout or "").strip()
                last_error = f"Claude CLI failed (exit {result.returncode}): {err[:500]}"
                logger.warning("Attempt %d/%d: %s", attempt, max_retries, last_error)
                if attempt < max_retries:
                    time.sleep(5)
                continue

            response_text = (result.stdout or "").strip()
            if not response_text:
                last_error = "Claude CLI returned empty response"
                logger.warning("Attempt %d/%d: %s", attempt, max_retries, last_error)
                if attempt < max_retries:
                    time.sleep(5)
                continue

            logger.info("Claude CLI response received (%d chars)", len(response_text))
            return self._parse_response(response_text)

        # All retries exhausted
        logger.error("All %d attempts failed. Last error: %s", max_retries, last_error)
        raise RuntimeError(last_error)

    def _parse_response(self, text: str) -> dict:
        """
        Parse LLM response. Expects:
        - A ```json metadata block with name, description, strategy, parent_id
        - A ```python model.py block with the model code
        """
        # Extract metadata JSON
        metadata = self._extract_metadata(text)

        # Extract model code
        model_code = self._extract_model_code(text)

        if not model_code:
            raise ValueError(
                "LLM response did not contain a Python code block. "
                f"Response preview: {text[:500]}"
            )

        return {
            "model_code": model_code,
            "name": metadata.get("name", "unnamed"),
            "description": metadata.get("description", "No description provided"),
            "hypothesis": metadata.get("hypothesis", ""),
            "strategy": metadata.get("strategy", "new_model"),
            "parent_id": metadata.get("parent_id"),
        }

    def _extract_metadata(self, text: str) -> dict:
        """Extract JSON metadata from the response."""
        # Try ```json metadata pattern first
        pattern = r"```json\s*metadata\s*\n(.*?)```"
        match = re.search(pattern, text, re.DOTALL)
        if match:
            try:
                return json.loads(match.group(1))
            except json.JSONDecodeError:
                pass

        # Try plain ```json pattern
        pattern = r"```json\s*\n(.*?)```"
        match = re.search(pattern, text, re.DOTALL)
        if match:
            try:
                return json.loads(match.group(1))
            except json.JSONDecodeError:
                pass

        return {}

    def _extract_model_code(self, text: str) -> str | None:
        """Extract Python model code from the response."""
        # Try ```python model.py pattern first
        pattern = r"```python\s*model\.py\s*\n(.*?)```"
        match = re.search(pattern, text, re.DOTALL)
        if match:
            return match.group(1).strip()

        # Try plain ```python pattern (take the longest one)
        pattern = r"```python\s*\n(.*?)```"
        matches = re.findall(pattern, text, re.DOTALL)
        if matches:
            # Return the longest Python block (likely the model code)
            return max(matches, key=len).strip()

        return None
