# Interval-search optimization: what changed

Interval-search optimization sets the value ranges of a rule's quantitative conditions during HEROS rule training. This page covers how it works and every change on `dev-lyra` that supports it.

It was developed as `local_quantitative_optimization_v7`. Older commits, logs and result files call it `v7` or `local_quant_opt_v7`.

| Where | Name |
|---|---|
| HEROS parameter | `optimization_method='interval_search_optimization'` |
| `run_notebook_comparison.py` and HPC scripts | `interval_search` |
| Code | `src/skheros/methods/interval_search_optimization.py` |

## How it works

For each quantitative condition in a rule, taken in random order:

1. Find the training instances that match the rest of the rule.
2. Build candidate bounds from the feature's quantile cut points, plus -inf and +inf.
3. Score every [lower, upper] interval by how well it separates the classes inside it from those outside it (weighted Gini impurity). Ties go to the interval matching more instances.
4. Test the best interval with a chi-square test, Bonferroni corrected for the number of intervals tried.
5. If the split is significant, the interval replaces the condition. If not, the condition is dropped.

The pass repeats until the rule stops changing, up to 5 times, so each condition is judged against the final state of the others.

The optimizer runs at three points: on rules made by covering, on offspring from the genetic algorithm, and on rules from decision tree initialization. In the first two cases, only intervals containing the current training instance's value are considered, so the rule still matches that instance. If that instance is missing the feature's value, the condition is left alone.

**Limits:** class outcomes only. Categorical conditions are never changed.

## Parameters added to HEROS

| Parameter | Default | Effect |
|---|---|---|
| `grid_resolution` | 10 | Quantile bins per feature. An integer is a bin count; a decimal between 0 and 1 is a fraction of the training instances (0.05 with 1,000 instances gives 50 bins). |
| `significance_alpha` | 0.05 | Significance level for keeping a condition. Lower values drop more conditions; 1 turns the test off. |
| `min_interval_instances` | 10 | Fewest matching instances an interval may contain. |
| `vacuous_tolerance` | 0 | After any optimizer runs, drops quantitative conditions that exclude almost no training instances, while the total fraction excluded stays within this value. 0 drops only conditions that exclude nothing. |

## Files added

| File | Purpose |
|---|---|
| `src/skheros/methods/interval_search_optimization.py` | The optimizer and its helper functions. |
| `src/skheros/methods/lyra_project.py` | Earlier experimental optimizers (the original tree split and v2 to v6). The tree split is still used as a comparison method. v5 and v6 import shared helpers from the interval-search file. |
| `evaluation/run_notebook_comparison.py` | Compares baseline, tree split and interval search on the quantitative datasets. |
| `evaluation/summarize_replicates.py` | Combines replicate results and tests each method against the baseline. |
| `evaluation/hpc/run_replicates.sh` | Slurm array job: one task per fold and seed. |
| `evaluation/hpc/submit_replicates.sh` | Submits a whole experiment and its summary job. |
| `evaluation/datasets/make_quantitative.py` | Makes quantitative versions of the multiplexer and GAMETES datasets. |
| `evaluation/datasets/multiplexer_data_quant/`, `evaluation/datasets/gametes_data_quant/` | The 12 datasets it produced. |


## Files modified

### `src/skheros/heros.py`
- Added, checked and documented the four parameters above, and included them in the saved run parameters.
- Added `interval_search_optimization` to the allowed `optimization_method` values. The `optimization_method` setting itself came from Zadia's earlier work.

### `src/skheros/methods/rule_population.py`
- Calls the optimizer at the three points listed above, then removes vacuous conditions.
- Discards rules left with no conditions, since they would match every instance.
- Skips parent selection when no rule matches the current instance. This can now happen if covering's new rule is discarded.
- Stops a rule from subsuming itself, which the new subsumption rules would otherwise allow.
- Skips non-finite thresholds during tree initialization. scikit-learn uses them to split missing from observed values, which a HEROS condition cannot express.

### `src/skheros/methods/rule.py`
- Added `remove_vacuous_conditions`. It always keeps at least one condition.
- A rule can now subsume another with the same features if its ranges contain the other's. Before, it needed fewer features. This merges the near-duplicate rules that range optimization tends to create.
- Subsumption now also checks that categorical values match.
- For quantitative outcomes, a rule can now subsume one with an equal outcome range.

### `src/skheros/methods/rule_compaction.py`
- Applies the same subsumption rules during compaction. Every rule is now compared with every other rule, not only with more specific ones.

### `src/skheros/methods/data_mange.py`
- Stores each quantitative feature's sorted training values, used to count how many instances a range excludes.
- Also stores missing-value counts per feature, which nothing uses yet.


