"""Print chronological experiment results table."""

import csv
import json
import sys
from pathlib import Path

tsv_path = sys.argv[1] if len(sys.argv) > 1 else "experiments/titanic/experiment_log.tsv"
# Derive experiments base dir from TSV path
experiments_dir = Path(tsv_path).parent

with open(tsv_path, newline="") as f:
    reader = csv.DictReader(f, delimiter="\t")
    rows = list(reader)

header = (
    f"{'#':<4} {'Name':<32} {'Strategy':<22} "
    f"{'Train AUC':<12} {'Val AUC':<12} {'Test AUC':<12} "
    f"{'Acc':<10} {'Time':<10} {'Budget':<8} Status"
)
print(header)
print("-" * len(header))

for r in rows:
    test_auc = r["primary_metric_value"]
    test_fmt = f"{float(test_auc):.4f}" if test_auc != "N/A" else "N/A"

    def parse_metric(col, key):
        try:
            d = json.loads(r.get(col, "{}") or "{}")
            return f"{d[key]:.4f}" if key in d else "N/A"
        except (json.JSONDecodeError, TypeError):
            return "N/A"

    train_auc = parse_metric("train_metrics", "auc")
    val_auc = parse_metric("val_metrics", "auc")
    acc = parse_metric("all_metrics", "accuracy")
    budget = r.get("time_budget", "N/A")

    print(
        f"{r['experiment_id']:<4} {r['name']:<32} {r['strategy']:<22} "
        f"{train_auc:<12} {val_auc:<12} {test_fmt:<12} "
        f"{acc:<10} {r['training_time']:<10} {budget:<8} {r['status']}"
    )

    # Training history
    eid = int(r["experiment_id"])
    safe_name = "".join(c if c.isalnum() or c == "_" else "_" for c in r["name"].lower())
    result_path = experiments_dir / f"{eid:03d}_{safe_name}" / "result.json"
    try:
        with open(result_path) as rf:
            rd = json.load(rf)
        th = rd.get("training_history")
        if th and len(th) > 1:
            key = next((k for k in th[0] if "val" in k.lower()), None)
            if key:
                vals = [s[key] for s in th if key in s]
                best_i = max(range(len(vals)), key=lambda i: vals[i])
                print(
                    f"     Training curve ({key}): "
                    f"start={vals[0]:.4f} -> best={vals[best_i]:.4f}@step{best_i+1} "
                    f"-> end={vals[-1]:.4f} ({len(vals)} steps)"
                )
    except (FileNotFoundError, json.JSONDecodeError, TypeError):
        pass

print()
successful = [r for r in rows if r["status"] == "success"]
if successful:
    best = max(successful, key=lambda r: float(r["primary_metric_value"]))
    print(f"Total: {len(rows)} experiments ({len(successful)} successful)")
    print(f"Best:  #{best['experiment_id']} {best['name']} — AUC {float(best['primary_metric_value']):.4f}")
    print(f"       {best['description']}")
else:
    print(f"Total: {len(rows)} experiments (0 successful)")
