"""CLI entry point for the AutoML system."""

from pathlib import Path

import click


@click.group()
def main():
    """AutoML — LLM-powered experiment loop."""
    pass


@main.command()
@click.option("--config", "-c", required=True, help="Path to config YAML (e.g., configs/titanic.yaml)")
@click.option("--max-experiments", "-n", type=int, default=None, help="Number of experiments to run this session")
@click.option("--time-budget", "-t", type=int, default=None, help="Override time budget per experiment (seconds)")
@click.option("--guidance", "-g", type=str, default=None, help="One-time guidance for this run (e.g., 'try neural networks' or 'focus on feature selection')")
def run(config: str, max_experiments: int | None, time_budget: int | None, guidance: str | None):
    """Run the AutoML experiment loop."""
    from automl.config import ProblemConfig
    from automl.orchestrator.loop import OrchestrationLoop

    config_path = Path(config)
    if not config_path.exists():
        click.echo(f"Config file not found: {config_path}")
        click.echo("Create a config.yaml or specify path with --config")
        raise SystemExit(1)

    cfg = ProblemConfig.from_yaml(config_path)

    # Apply CLI overrides
    if max_experiments is not None:
        cfg.max_experiments = max_experiments
    if time_budget is not None:
        cfg.training_timeout = time_budget
    if guidance is not None:
        # Append runtime guidance to constraints
        if cfg.constraints:
            cfg.constraints = cfg.constraints + "\n\n## Runtime Guidance\n" + guidance
        else:
            cfg.constraints = "## Runtime Guidance\n" + guidance

    loop = OrchestrationLoop(cfg)
    loop.run()


@main.command()
@click.option("--config", "-c", required=True, help="Path to config YAML (e.g., configs/titanic.yaml)")
def status(config: str):
    """Show experiment leaderboard."""
    from automl.config import ProblemConfig
    from automl.orchestrator.registry import ExperimentRegistry

    config_path = Path(config)
    if not config_path.exists():
        click.echo(f"Config file not found: {config_path}")
        raise SystemExit(1)

    cfg = ProblemConfig.from_yaml(config_path)
    registry = ExperimentRegistry(cfg.experiment_dir, cfg.primary_metric)

    history = registry.load_history()
    if not history:
        click.echo("No experiments have been run yet.")
        return

    click.echo(f"\nExperiment Log ({len(history)} experiments)")
    click.echo("=" * 100)
    click.echo(registry.format_history_for_llm())

    best = registry.get_best(cfg.higher_is_better)
    if best:
        click.echo(f"\nBest: #{best['experiment_id']} — {best['name']} "
                    f"({cfg.primary_metric}: {best['primary_metric_value']})")


@main.command()
@click.option("--config", "-c", required=True, help="Path to config YAML (e.g., configs/titanic.yaml)")
def profile(config: str):
    """Generate data card (deterministic profiling)."""
    from automl.config import ProblemConfig
    from automl.profiler.data_profiler import generate_data_card

    config_path = Path(config)
    if not config_path.exists():
        click.echo(f"Config file not found: {config_path}")
        raise SystemExit(1)

    cfg = ProblemConfig.from_yaml(config_path)

    # Data card sits alongside the data
    data_dir = cfg.train_data_path.parent
    output_path = data_dir / "data_card.json"

    card_path = generate_data_card(
        train_path=cfg.train_data_path,
        test_path=cfg.test_data_path,
        target_column=cfg.target_column,
        output_path=output_path,
        exclude_columns=cfg.exclude_columns,
    )

    click.echo(f"Data card generated: {card_path}")

    # Print summary
    import json
    with open(card_path) as f:
        card = json.load(f)
    p = card["profile"]
    click.echo(f"  Features: {p['n_features']}")
    click.echo(f"  Train rows: {p['train_rows']}, Test rows: {p['test_rows']}")
    click.echo(f"  Target: {p['target_column']} ({p['target']['type']})")
    click.echo(f"\n  Top correlated features:")
    for fc in p["feature_correlations_ranked"][:5]:
        click.echo(f"    {fc['feature']:<25} {fc['abs_correlation']:.4f}")


@main.command()
@click.option("--config", "-c", required=True, help="Path to config YAML (e.g., configs/titanic.yaml)")
def explore(config: str):
    """Generate LLM insights for data card (requires profile first)."""
    from automl.config import ProblemConfig
    from automl.profiler.data_brain import generate_insights, update_data_card_with_insights

    config_path = Path(config)
    if not config_path.exists():
        click.echo(f"Config file not found: {config_path}")
        raise SystemExit(1)

    cfg = ProblemConfig.from_yaml(config_path)
    data_card_path = cfg.train_data_path.parent / "data_card.json"

    if not data_card_path.exists():
        click.echo(f"Data card not found: {data_card_path}")
        click.echo("Run 'automl profile' first to generate the data card.")
        raise SystemExit(1)

    click.echo("Running data exploration and LLM analysis...")
    insights = generate_insights(cfg, data_card_path, cfg.code_gen_timeout)

    if insights is None:
        click.echo("Failed to generate insights. Check logs.")
        raise SystemExit(1)

    update_data_card_with_insights(data_card_path, insights)

    click.echo(f"Insights added to: {data_card_path}")

    # Print summary
    notes = insights.get("feature_notes", {})
    click.echo(f"\n  Feature notes: {len(notes)} features analyzed")
    for name, note in list(notes.items())[:5]:
        click.echo(f"    {name}: {note[:80]}...")

    findings = insights.get("key_findings", [])
    if findings:
        click.echo(f"\n  Key findings:")
        for f in findings[:5]:
            click.echo(f"    - {f[:100]}")

    interactions = insights.get("suggested_interactions", [])
    if interactions:
        click.echo(f"\n  Suggested interactions: {', '.join(interactions[:5])}")


@main.command()
@click.argument("experiment_id", type=int)
@click.option("--config", "-c", required=True, help="Path to config YAML (e.g., configs/titanic.yaml)")
def rerun(experiment_id: int, config: str):
    """Re-run a specific experiment by ID."""
    import subprocess

    from automl.config import ProblemConfig

    config_path = Path(config)
    if not config_path.exists():
        click.echo(f"Config file not found: {config_path}")
        raise SystemExit(1)

    cfg = ProblemConfig.from_yaml(config_path)

    # Find the experiment folder
    matches = list(cfg.experiment_dir.glob(f"{experiment_id:03d}_*"))
    if not matches:
        click.echo(f"Experiment folder not found for ID {experiment_id}")
        raise SystemExit(1)

    folder = matches[0]
    run_py = folder / "run.py"
    if not run_py.exists():
        click.echo(f"run.py not found in {folder}")
        raise SystemExit(1)

    click.echo(f"Re-running experiment #{experiment_id} from {folder}")
    result = subprocess.run(
        ["uv", "run", "python", str(run_py)],
        cwd=str(folder),
    )
    raise SystemExit(result.returncode)


if __name__ == "__main__":
    main()
