"""Standalone tool functions for the agentic brain.

These are designed to be callable from any agent framework.
Each function takes simple arguments and returns a string result.
The agentic brain calls these via Claude CLI's Bash tool.

Usage from CLI:
    uv run python -m automl.intelligence.tools <command> <args...>

Commands:
    history <experiment_dir>
    experiment_code <experiment_dir> <experiment_id>
    experiment_result <experiment_dir> <experiment_id>
    best_experiments <experiment_dir> [top_n]
    data_card <data_dir>
    data_sample <train_path> <column> [group_by]
"""

import csv
import json
import sys
from pathlib import Path


def get_history(experiment_dir: str) -> str:
    """Get compact experiment history table."""
    tsv_path = Path(experiment_dir) / "experiment_log.tsv"
    if not tsv_path.exists():
        return "No experiments yet."

    with open(tsv_path, newline="") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))

    if not rows:
        return "No experiments yet."

    lines = [f"{'ID':<4} {'Name':<30} {'Strategy':<20} {'Test':<8} {'Val':<8} {'Train':<8} {'Status':<8} Description"]
    lines.append("-" * 120)

    for r in rows:
        test = r.get("primary_metric_value", "N/A")[:8]
        val = "N/A"
        train = "N/A"
        try:
            vm = json.loads(r.get("val_metrics", "{}") or "{}")
            for k, v in vm.items():
                val = f"{v:.4f}"
                break
        except (json.JSONDecodeError, TypeError):
            pass
        try:
            tm = json.loads(r.get("train_metrics", "{}") or "{}")
            for k, v in tm.items():
                train = f"{v:.4f}"
                break
        except (json.JSONDecodeError, TypeError):
            pass

        desc = r.get("description", "")[:50]
        lines.append(
            f"{r['experiment_id']:<4} {r['name']:<30} {r['strategy']:<20} "
            f"{test:<8} {val:<8} {train:<8} {r['status']:<8} {desc}"
        )

    return "\n".join(lines)


def get_experiment_code(experiment_dir: str, experiment_id: int) -> str:
    """Get the model.py code for a specific experiment."""
    exp_dir = Path(experiment_dir)
    matches = list(exp_dir.glob(f"{experiment_id:03d}_*"))
    if not matches:
        return f"Experiment {experiment_id} not found."

    model_py = matches[0] / "model.py"
    if not model_py.exists():
        return f"No model.py in {matches[0]}"

    return model_py.read_text()


def get_experiment_result(experiment_dir: str, experiment_id: int) -> str:
    """Get detailed result.json for a specific experiment."""
    exp_dir = Path(experiment_dir)
    matches = list(exp_dir.glob(f"{experiment_id:03d}_*"))
    if not matches:
        return f"Experiment {experiment_id} not found."

    result_json = matches[0] / "result.json"
    if not result_json.exists():
        return f"No result.json in {matches[0]}"

    with open(result_json) as f:
        data = json.load(f)

    # Format nicely
    lines = [f"Experiment #{experiment_id}: {matches[0].name}"]
    lines.append(f"Status: {data.get('status')}")
    lines.append(f"Training time: {data.get('training_time', -1):.1f}s")

    lines.append("\nTest metrics:")
    for k, v in data.get("metrics", {}).items():
        lines.append(f"  {k}: {v}")

    lines.append("\nValidation metrics:")
    for k, v in data.get("val_metrics", {}).items():
        lines.append(f"  {k}: {v}")

    lines.append("\nTrain metrics:")
    for k, v in data.get("train_metrics", {}).items():
        lines.append(f"  {k}: {v}")

    th = data.get("training_history")
    if th:
        lines.append(f"\nTraining history ({len(th)} steps):")
        # Show first, best, last
        if len(th) > 0:
            key = next((k for k in th[0] if "val" in k.lower()), None)
            if key:
                vals = [s[key] for s in th if key in s]
                best_i = max(range(len(vals)), key=lambda i: vals[i])
                lines.append(f"  {key}: start={vals[0]:.4f} best={vals[best_i]:.4f}@step{best_i+1} end={vals[-1]:.4f}")

    if data.get("error"):
        lines.append(f"\nError: {data['error'][:200]}")

    return "\n".join(lines)


def get_best_experiments(experiment_dir: str, top_n: int = 5) -> str:
    """Get the top N experiments by primary metric."""
    tsv_path = Path(experiment_dir) / "experiment_log.tsv"
    if not tsv_path.exists():
        return "No experiments yet."

    with open(tsv_path, newline="") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))

    successful = [
        r for r in rows
        if r.get("status") == "success" and r.get("primary_metric_value", "N/A") != "N/A"
    ]

    if not successful:
        return "No successful experiments."

    sorted_rows = sorted(
        successful,
        key=lambda r: float(r["primary_metric_value"]),
        reverse=True,
    )[:top_n]

    lines = [f"Top {min(top_n, len(sorted_rows))} experiments:"]
    for r in sorted_rows:
        lines.append(
            f"  #{r['experiment_id']} {r['name']} — "
            f"test={r['primary_metric_value']} strategy={r['strategy']}"
        )
        lines.append(f"    {r['description']}")

    return "\n".join(lines)


def get_data_card(data_dir: str) -> str:
    """Get the data card summary."""
    card_path = Path(data_dir) / "data_card.json"
    if not card_path.exists():
        return "No data card found."

    with open(card_path) as f:
        card = json.load(f)

    lines = []

    # Profile summary
    profile = card.get("profile", {})
    lines.append(f"Dataset: {profile.get('train_rows')} train, {profile.get('test_rows')} test, "
                 f"{profile.get('n_features')} features")
    lines.append(f"Target: {profile.get('target_column')}")

    # Correlations
    for fc in profile.get("feature_correlations_ranked", [])[:7]:
        lines.append(f"  {fc['feature']:<25} corr={fc['correlation']:+.4f}")

    # Insights
    insights = card.get("insights", {})
    if insights:
        lines.append("\nKey findings:")
        for f in insights.get("key_findings", [])[:5]:
            lines.append(f"  - {f[:100]}")

        notes = insights.get("feature_notes", {})
        if notes:
            lines.append("\nFeature notes:")
            for name, note in notes.items():
                lines.append(f"  {name}: {note[:80]}")

    return "\n".join(lines)


# CLI entrypoint
def main():
    if len(sys.argv) < 2:
        print("Usage: python -m automl.intelligence.tools <command> <args...>")
        print("Commands: history, experiment_code, experiment_result, best_experiments, data_card")
        sys.exit(1)

    cmd = sys.argv[1]

    if cmd == "history":
        print(get_history(sys.argv[2]))
    elif cmd == "experiment_code":
        print(get_experiment_code(sys.argv[2], int(sys.argv[3])))
    elif cmd == "experiment_result":
        print(get_experiment_result(sys.argv[2], int(sys.argv[3])))
    elif cmd == "best_experiments":
        top_n = int(sys.argv[3]) if len(sys.argv) > 3 else 5
        print(get_best_experiments(sys.argv[2], top_n))
    elif cmd == "data_card":
        print(get_data_card(sys.argv[2]))
    else:
        print(f"Unknown command: {cmd}")
        sys.exit(1)


if __name__ == "__main__":
    main()
