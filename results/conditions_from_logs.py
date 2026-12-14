"""Mean conditions per rule in the top model, recovered from the Slurm .out logs of run_notebook_comparison.py runs.

usage: python results/conditions_from_logs.py LOG_DIR [LOG_DIR ...]

For each .out log: reads the "Top model rule set" block and the summary row at the end (config, fold, seed), and counts
each rule's conditions (one per "AND"-joined term, 0 for "(no conditions)"). Prints, per log folder and config, the
mean +/- std across runs of the per-run mean conditions per rule.
"""
import sys, glob, os, re
import numpy as np, pandas as pd

RULE = re.compile(r"^  (.*?)\s+-> class ")


def parse_log(path):
    lines = open(path, errors="replace").read().splitlines()
    try:
        start = next(i for i, l in enumerate(lines) if l.startswith("Top model rule set"))
    except StopIteration:
        return None  # run did not finish
    counts = []
    for l in lines[start + 1:]:
        m = RULE.match(l)
        if not m:
            break
        cond = m.group(1).strip()
        counts.append(0 if cond == "(no conditions)" else cond.count(" AND ") + 1)
    # summary row: header line starting with "config" followed by one data row per config
    hdr = max(i for i, l in enumerate(lines) if l.split()[:1] == ["config"])
    config, fold, seed = lines[hdr + 1].split()[:3]
    return dict(config=config, fold=int(fold), seed=int(seed), rules=len(counts),
                conditions_per_rule=np.mean(counts) if counts else np.nan, total_conditions=sum(counts))


for log_dir in sys.argv[1:]:
    rows = [r for f in sorted(glob.glob(os.path.join(log_dir, "*.out"))) if (r := parse_log(f))]
    if not rows:
        print(f"{log_dir}: no finished runs found")
        continue
    df = pd.DataFrame(rows)
    g = df.groupby("config")
    out = pd.DataFrame({"runs": g.size(),
                        "conditions per rule": g.conditions_per_rule.mean().round(2).astype(str) + " ± " + g.conditions_per_rule.std().round(2).astype(str),
                        "total conditions": g.total_conditions.mean().round(1).astype(str) + " ± " + g.total_conditions.std().round(1).astype(str)})
    print(f"\n## {os.path.basename(os.path.normpath(log_dir))}\n{out.to_string()}")
