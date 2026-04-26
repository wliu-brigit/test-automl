"""Retroactively generate description + hypothesis for existing experiments.

Reads each experiment's model.py, sends it to Claude, and updates metadata.json.
Does NOT re-run experiments or modify the TSV — only enriches metadata.

Usage:
    uv run python retrospective.py experiments/titanic/
"""

import json
import subprocess
import sys
from pathlib import Path


def generate_description(model_code: str, experiment_id: int, name: str) -> dict:
    """Ask Claude to describe an existing model.py and hypothesize why it was proposed."""
    prompt = f"""Analyze this ML model code from experiment #{experiment_id} ("{name}") and provide:

1. **description**: 1-2 sentences describing what this model does at a high level — architecture, preprocessing approach, key design choices.
2. **hypothesis**: 1 sentence on why this approach was likely chosen — what signal or intuition it targets.

Return ONLY a JSON object with "description" and "hypothesis" keys. No markdown, no explanation.

```python
{model_code}
```"""

    result = subprocess.run(
        ["claude", "-p", "--no-session-persistence", "--output-format", "text", "--model", "sonnet"],
        input=prompt,
        capture_output=True,
        text=True,
        timeout=60,
    )

    if result.returncode != 0:
        return None

    text = result.stdout.strip()
    # Try to parse JSON from the response
    # Handle both raw JSON and fenced JSON
    import re
    json_match = re.search(r"\{[^{}]*\}", text, re.DOTALL)
    if json_match:
        try:
            return json.loads(json_match.group())
        except json.JSONDecodeError:
            pass
    return None


def main():
    if len(sys.argv) < 2:
        print("Usage: uv run python retrospective.py experiments/titanic/")
        sys.exit(1)

    experiments_dir = Path(sys.argv[1])
    if not experiments_dir.exists():
        print(f"Directory not found: {experiments_dir}")
        sys.exit(1)

    # Find all experiment folders
    folders = sorted(
        [d for d in experiments_dir.iterdir() if d.is_dir() and (d / "model.py").exists()],
        key=lambda d: d.name,
    )

    print(f"Found {len(folders)} experiment folders in {experiments_dir}")

    for folder in folders:
        model_py = folder / "model.py"
        metadata_path = folder / "metadata.json"

        if not metadata_path.exists():
            print(f"  SKIP {folder.name} — no metadata.json")
            continue

        with open(metadata_path) as f:
            metadata = json.load(f)

        # Skip if already has hypothesis
        if metadata.get("hypothesis"):
            print(f"  SKIP {folder.name} — already has hypothesis")
            continue

        experiment_id = metadata.get("experiment_id", "?")
        name = metadata.get("name", folder.name)
        model_code = model_py.read_text()

        print(f"  Generating for #{experiment_id} {name}...", end=" ", flush=True)

        result = generate_description(model_code, experiment_id, name)

        if result:
            metadata["description"] = result.get("description", metadata.get("description", ""))
            metadata["hypothesis"] = result.get("hypothesis", "")

            with open(metadata_path, "w") as f:
                json.dump(metadata, f, indent=2)

            print(f"OK")
            print(f"    Description: {result.get('description', '')[:100]}")
            print(f"    Hypothesis:  {result.get('hypothesis', '')[:100]}")
        else:
            print("FAILED (could not parse LLM response)")


if __name__ == "__main__":
    main()
