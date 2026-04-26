"""Agentic brain — uses Claude CLI with tool use to pull context on demand.

Unlike brain.py which stuffs everything into one prompt, this brain:
1. Starts with a compact context (problem + data card summary + history table)
2. Uses Bash/Read tools to explore experiment details as needed
3. Decides what context to load based on the history
4. Generates model code with only the context it chose

This solves the prompt bloat problem that causes timeouts after ~10 experiments.
"""

import json
import logging
import re
import subprocess
import sys
import time
from pathlib import Path

from automl.config import ProblemConfig
from automl.harness.data_manager import DataManager
from automl.intelligence.tools import get_best_experiments, get_data_card, get_history
from automl.orchestrator.registry import ExperimentRegistry

logger = logging.getLogger("automl.brain_agentic")


# System prompt for the agentic brain — focused on tool use
SYSTEM_PROMPT_TEMPLATE = """You are an expert ML engineer running an AutoML experiment loop.
You propose model code that implements the BaseModel interface.

## Tools Available
You have access to Bash and Read tools. Use them to explore experiment history:

- View experiment history: `uv run python -m automl.intelligence.tools history {experiment_dir}`
- Read a specific model's code: `uv run python -m automl.intelligence.tools experiment_code {experiment_dir} <ID>`
- Get detailed results: `uv run python -m automl.intelligence.tools experiment_result {experiment_dir} <ID>`
- Get top experiments: `uv run python -m automl.intelligence.tools best_experiments {experiment_dir} 5`
- View data card: `uv run python -m automl.intelligence.tools data_card {data_dir}`

## Workflow
1. First, review the experiment history and data card provided below
2. Use tools to read the code of experiments you want to build on
3. Then propose your model code

## The Interface You Must Implement
```python
class Model(BaseModel):
    def fit(self, X_train, y_train, X_val=None, y_val=None) -> "Model": ...
    def transform(self, X) -> pd.DataFrame: ...
    def transform_predict(self, X) -> np.ndarray: ...
    def transform_predict_proba(self, X) -> np.ndarray: ...  # optional but recommended
    def save(self, path) -> None: ...
    def load(cls, path) -> "Model": ...
    def get_training_history(self) -> list[dict] | None: ...  # optional
```

{program_rules}

## Output Format
After exploring, produce your final response with exactly these two fenced blocks:

````
```json metadata
{{
    "name": "short_slug_name",
    "description": "1-2 sentences on what this model does.",
    "hypothesis": "Why this should improve over previous experiments.",
    "strategy": "one of: baseline, new_model, hyperparameter_tuning, feature_engineering, ensemble",
    "parent_id": null
}}
```

```python model.py
# Your full model code here
```
````
"""

PROGRAM_RULES = """## Rules
1. Model class MUST be instantiable with Model() (no required args)
2. IMPORT: `from automl.interface import BaseModel` — NOT automl.models.base, NOT any other path
3. fit() receives pd.DataFrame X_train, pd.Series y_train, plus optional X_val, y_val
4. transform_predict() returns np.ndarray (class labels for classification)
5. Handle missing values, categorical features inside the model
6. Keep training time under the time budget
7. Available: scikit-learn, pytorch, pandas, numpy, scipy
8. NOT available: xgboost, lightgbm, catboost"""


class AgenticBrain:
    """
    Agentic brain that uses Claude CLI tool use to explore experiments
    before proposing code. Solves the context bloat problem.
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
        self.experiment_dir = str(config.experiment_dir)
        self.data_dir = str(config.train_data_path.parent)

    def propose_next_experiment(self, turn_number: int, max_turns: int) -> dict:
        """Ask the agentic brain to propose the next experiment."""
        # Build compact initial context
        user_prompt = self._build_compact_prompt(turn_number, max_turns)
        return self._call_agentic(user_prompt)

    def propose_baseline(self) -> dict:
        """Generate the first baseline experiment."""
        user_prompt = self._build_baseline_prompt()
        return self._call_agentic(user_prompt)

    def _build_compact_prompt(self, turn_number: int, max_turns: int) -> str:
        """Build a compact prompt — just history table + data card summary.

        The agent can use tools to pull specific experiment code as needed.
        """
        # Compact history (just the table, no code)
        history = get_history(self.experiment_dir)

        # Data card summary
        data_card = get_data_card(self.data_dir)

        # Best experiments summary
        best = get_best_experiments(self.experiment_dir, 3)

        direction = "higher" if self.config.higher_is_better else "lower"

        sections = [
            f"## Problem",
            self.config.problem_description or "No description.",
            f"Problem type: {self.config.problem_type}",
            f"Primary metric: {self.config.primary_metric} ({direction} is better)",
            f"Training timeout: {self.config.training_timeout}s",
            f"Turn: {turn_number + 1} of {max_turns}",
        ]

        if self.config.constraints:
            sections.extend([
                "",
                "## User Constraints (MUST follow)",
                self.config.constraints,
            ])

        sections.extend([
            "",
            "## Data Card",
            data_card,
            "",
            "## Experiment History",
            history,
            "",
            best,
            "",
            "## Your Task",
            f"Propose experiment #{turn_number + 1}.",
            "Use tools to read the code of experiments you want to build on.",
            "Then produce your model code in the output format specified above.",
        ])

        return "\n".join(sections)

    def _build_baseline_prompt(self) -> str:
        """Build prompt for the first experiment."""
        data_card = get_data_card(self.data_dir)
        head_text = self.data_manager.get_head(5)
        direction = "higher" if self.config.higher_is_better else "lower"

        sections = [
            "## First Experiment — Baseline",
            "Establish a baseline with a simple, reliable model.",
            f"Problem type: {self.config.problem_type}",
            f"Primary metric: {self.config.primary_metric} ({direction} is better)",
            f"Training timeout: {self.config.training_timeout}s",
        ]

        if self.config.constraints:
            sections.extend([
                "",
                "## User Constraints (MUST follow)",
                self.config.constraints,
            ])

        sections.extend([
            "",
            "## Data Card",
            data_card,
            "",
            "## Sample Data (first 5 rows)",
            head_text,
            "",
            "## Your Task",
            "Write a simple baseline model. Keep it simple — this is just the starting point.",
            'Set metadata name to "baseline", strategy to "baseline", parent_id to null.',
        ])

        return "\n".join(sections)

    def _call_agentic(self, user_prompt: str, max_retries: int = 3) -> dict:
        """Call Claude CLI in agentic mode with tool use."""
        system_prompt = SYSTEM_PROMPT_TEMPLATE.format(
            experiment_dir=self.experiment_dir,
            data_dir=self.data_dir,
            program_rules=PROGRAM_RULES,
        )

        # No timeout wrapper for agentic brain — multi-turn tool-use sessions
        # naturally take longer than single-shot calls. The --max-budget-usd
        # cap prevents runaway spending. code_gen_timeout only applies to
        # the one-shot brain where API stream stalls were the problem.
        #
        # Key differences from brain.py (one-shot):
        # 1. --tools "Bash,Read" — gives agent access to tools for exploration
        # 2. --allowedTools "Bash(uv run *) Read" — restricts Bash to our tool commands only
        # 3. --dangerously-skip-permissions — non-interactive, skip permission prompts
        # 4. --output-format json — captures turns, cost, duration metadata
        # 5. --max-budget-usd 2.00 — spending cap instead of wall-clock timeout
        # 6. No timeout wrapper — agent needs time for multi-turn exploration
        cmd = [
            "claude", "-p",
            "--output-format", "json",
            "--system-prompt", system_prompt,
            "--model", self.config.llm_model,
            "--tools", "Bash,Read",
            "--allowedTools", "Bash(uv run *) Read",
            "--dangerously-skip-permissions",
            "--no-session-persistence",
            "--max-budget-usd", "2.00",
        ]

        last_error = None
        for attempt in range(1, max_retries + 1):
            logger.info(
                "Calling agentic Claude CLI (model=%s, attempt %d/%d)",
                self.config.llm_model, attempt, max_retries,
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

            if result.returncode != 0:
                err = (result.stderr or "").strip() or (result.stdout or "").strip()
                last_error = f"Claude CLI failed (exit {result.returncode}): {err[:500]}"
                logger.warning("Attempt %d/%d: %s", attempt, max_retries, last_error)
                if attempt < max_retries:
                    time.sleep(5)
                continue

            raw_output = (result.stdout or "").strip()
            if not raw_output:
                last_error = "Claude CLI returned empty response"
                logger.warning("Attempt %d/%d: %s", attempt, max_retries, last_error)
                if attempt < max_retries:
                    time.sleep(5)
                continue

            # Parse JSON envelope to extract result text and metadata
            response_text, agent_meta = self._parse_json_output(raw_output)

            if agent_meta:
                logger.info(
                    "Agentic session: turns=%d, cost=$%.4f, duration=%dms",
                    agent_meta.get("num_turns", 0),
                    agent_meta.get("total_cost_usd", 0),
                    agent_meta.get("duration_ms", 0),
                )

            if not response_text:
                last_error = "Could not extract result from JSON output"
                logger.warning("Attempt %d/%d: %s", attempt, max_retries, last_error)
                if attempt < max_retries:
                    time.sleep(5)
                continue

            try:
                parsed = self._parse_response(response_text)
                # Attach agent metadata for logging
                parsed["_agent_meta"] = agent_meta
                return parsed
            except ValueError as e:
                last_error = f"Parse error: {e}"
                logger.warning("Attempt %d/%d: %s", attempt, max_retries, last_error)
                if attempt < max_retries:
                    time.sleep(5)
                continue

        logger.error("All %d attempts failed. Last error: %s", max_retries, last_error)
        raise RuntimeError(last_error)

    def _parse_json_output(self, raw: str) -> tuple[str | None, dict]:
        """Parse Claude CLI JSON output format.

        Returns (result_text, metadata_dict).
        """
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            # Not JSON — treat as raw text (fallback)
            return raw, {}

        result_text = data.get("result", "")
        meta = {
            "num_turns": data.get("num_turns", 0),
            "total_cost_usd": data.get("total_cost_usd", 0),
            "duration_ms": data.get("duration_ms", 0),
            "stop_reason": data.get("stop_reason", ""),
            "session_id": data.get("session_id", ""),
        }

        # Extract per-model usage
        model_usage = data.get("modelUsage", {})
        if model_usage:
            meta["model_usage"] = {
                model: {
                    "input_tokens": u.get("inputTokens", 0),
                    "output_tokens": u.get("outputTokens", 0),
                    "cost_usd": u.get("costUSD", 0),
                }
                for model, u in model_usage.items()
            }

        return result_text, meta

    def _parse_response(self, text: str) -> dict:
        """Parse the agentic brain's response — same format as brain.py."""
        metadata = self._extract_metadata(text)
        model_code = self._extract_model_code(text)

        if not model_code:
            raise ValueError(
                f"Response did not contain Python code block. Preview: {text[-500:]}"
            )

        return {
            "model_code": model_code,
            "name": metadata.get("name", "unnamed"),
            "description": metadata.get("description", "No description"),
            "hypothesis": metadata.get("hypothesis", ""),
            "strategy": metadata.get("strategy", "new_model"),
            "parent_id": metadata.get("parent_id"),
        }

    def _extract_metadata(self, text: str) -> dict:
        for pattern in [r"```json\s*metadata\s*\n(.*?)```", r"```json\s*\n(.*?)```"]:
            match = re.search(pattern, text, re.DOTALL)
            if match:
                try:
                    return json.loads(match.group(1))
                except json.JSONDecodeError:
                    pass
        return {}

    def _extract_model_code(self, text: str) -> str | None:
        pattern = r"```python\s*model\.py\s*\n(.*?)```"
        match = re.search(pattern, text, re.DOTALL)
        if match:
            return match.group(1).strip()

        pattern = r"```python\s*\n(.*?)```"
        matches = re.findall(pattern, text, re.DOTALL)
        if matches:
            return max(matches, key=len).strip()

        return None
