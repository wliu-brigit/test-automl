"""Prompt templates for the LLM intelligence layer (Jinja2-based)."""

from pathlib import Path

from jinja2 import Environment, FileSystemLoader

# Load templates from the templates/ directory next to this file
_TEMPLATE_DIR = Path(__file__).parent / "templates"
_env = Environment(
    loader=FileSystemLoader(str(_TEMPLATE_DIR)),
    keep_trailing_newline=True,
    trim_blocks=True,
    lstrip_blocks=True,
)

# System prompt is still loaded from program.md (not a jinja template)
_PROGRAM_MD = (Path(__file__).parent / "program.md").read_text()


def build_system_prompt() -> str:
    """Build the system prompt with program.md instructions."""
    return _PROGRAM_MD


def build_user_prompt(
    problem_description: str,
    problem_type: str,
    primary_metric: str,
    higher_is_better: bool,
    time_budget: int,
    schema_text: str,
    head_text: str,
    history_text: str,
    best_code: str | None,
    best_id: int | None,
    best_score: float | None,
    last_code: str | None,
    last_id: int | None,
    last_score: float | None,
    last_status: str | None,
    turn_number: int,
    max_turns: int,
    constraints: str = "",
) -> str:
    """Render the per-turn user prompt from Jinja2 template."""
    template = _env.get_template("user_prompt.j2")
    return template.render(
        problem_description=problem_description,
        problem_type=problem_type,
        primary_metric=primary_metric,
        higher_is_better=higher_is_better,
        time_budget=time_budget,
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
        constraints=constraints,
    )


def build_baseline_prompt(
    problem_type: str,
    primary_metric: str,
    higher_is_better: bool,
    time_budget: int,
    schema_text: str,
    head_text: str,
    constraints: str = "",
) -> str:
    """Render the baseline experiment prompt from Jinja2 template."""
    template = _env.get_template("baseline_prompt.j2")
    return template.render(
        problem_type=problem_type,
        primary_metric=primary_metric,
        higher_is_better=higher_is_better,
        time_budget=time_budget,
        schema_text=schema_text,
        head_text=head_text,
        constraints=constraints,
    )
