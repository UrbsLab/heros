# Running the HEROS comparison, locally and on the HPC

`evaluation/run_notebook_comparison.py` trains HEROS on one dataset with up to three methods and reports accuracy, rule set size and run time:

| Config | Method |
|---|---|
| `baseline` | HEROS with no condition optimizer |
| `local_quant_opt_tree` | One decision tree split per quantitative condition |
| `interval_search` | Interval-search optimization ([how it works](interval_search_changes.md)) |

Run every command from the repo root.

## Run locally

**1. Install the requirements** (once):

```
pip install -r requirements.txt
```

**2. Do a quick test:**

```
python evaluation/run_notebook_comparison.py MUX6_QUANT --iterations 500
```

**3. Do a full run.** This runs all three configs for 50,000 iterations on a 75/25 train/test split:

```
python evaluation/run_notebook_comparison.py MUX6_QUANT --out results/mux6.csv
```

To run one cross-validation fold of one config, as each HPC task does:

```
python evaluation/run_notebook_comparison.py MUX6_QUANT --configs interval_search --cv 10 --fold 3 --seed 7 --out results/interval_search_fold3_seed7.csv
```

### Datasets

- **Multiplexer:** `MUX6_QUANT`, `MUX11_QUANT`, `MUX20_QUANT`, `MUX37_QUANT`, `MUX70_QUANT`, `MUX135_QUANT`
- **GAMETES:** `GAMETES_uni_4add_QUANT`, `GAMETES_univariate_QUANT`, `GAMETES_2way_epistasis_QUANT`, `GAMETES_2way_epi_2het_QUANT`, `GAMETES_uni_4het_QUANT`, `GAMETES_3way_epistasis_QUANT`

To add one, put a tab-separated file under `evaluation/datasets/` and add it to `QUANT_DATASETS` in the script. It needs a `Class` column coded 0/1, and every other column must be a quantitative feature, apart from `InstanceID`, `Group` and `Model`, which are ignored.

### Options

| Option | Default | Meaning |
|---|---|---|
| `--configs` | all three | Comma-separated configs to run |
| `--iterations` | 50000 | Rule-learning iterations |
| `--seed` | 42 | HEROS random seed. Data splits don't depend on it. |
| `--cv`, `--fold` | none | Number of folds, and which one to hold out (0 to cv - 1). Use both or neither. |
| `--out` | none | CSV file for the summary table |
| `--vacuous_tolerance` | 0 | Drops optimized conditions that exclude at most this fraction of instances (not used by `baseline`) |
| `--grid_resolution` | 10 | `interval_search`: quantile bins per feature |
| `--significance_alpha` | 0.05 | `interval_search`: significance level for keeping a condition; 1 turns the test off |
| `--min_interval_instances` | 10 | `interval_search`: fewest matching instances in an interval |

**Check `grid_resolution` before every run.** `10` means 10 bins, but `0.1` means 10% of the training instances: 45 bins for MUX6 in 10-fold CV, but 1,800 for MUX70. The number of intervals searched grows with the square of the bin count, so large values are slow and use much more memory.

### Expert knowledge scores

The first run on a dataset or fold computes MultiSWRFDB feature scores and saves them under `output/`. Later runs reuse them. If you change a dataset file, delete its folder in `output/` so the scores are recomputed.

## Run on the HPC

These steps are for the Cedars Slurm cluster. Each config runs as an array job with one task per fold and seed, so 10 folds x 20 seeds is 200 tasks per config. A final job combines the results.

### First-time setup

```
ssh <username>@esplhpccompbio-lv01.csmc.edu
cd ~/common
git clone -b dev-lyra https://github.com/UrbsLab/heros
cd heros
source ~/common/miniconda3/etc/profile.d/conda.sh
conda create -n heros python=3.12
conda activate heros
pip install -r requirements.txt
```

The job scripts expect Miniconda at `~/common/miniconda3` and an environment named `heros`. For a different environment name, put `CONDA_ENV=<name>` before the submit command. For a different Miniconda location, edit the `source` line in both HPC scripts.

### Submit an experiment

**1. Get the latest code.** Changes made on a laptop must be committed and pushed first.

```
cd ~/common/heros
git pull
```

**2. Copy the submit script,** so the original stays unchanged:

```
cp evaluation/hpc/submit_replicates.sh submit_<name>.sh
nano submit_<name>.sh
```

**3. Edit the settings at the top.** To compare all three methods:

```
RUN_NAME=mux6_comparison
CONFIGS="baseline local_quant_opt_tree interval_search"
TOLERANCES="0"
DATASET=MUX6_QUANT
ITERATIONS=50000
CV=10
SEEDS=20
TIME=4:00:00
GRID_RESOLUTION=10
ALPHA=0.05
MIN_INSTANCES=10
```

- **`RUN_NAME`** must be new each time. The script stops if `results/<RUN_NAME>` already exists.
- **`TOLERANCES`** runs every config once per value. Use a single value when `baseline` is included, because the baseline ignores it and would just be repeated.
- **`GRID_RESOLUTION`** is `0.1` in the original script, meaning 10% of the training instances. Set it on purpose (see above).
- **`TIME`** is the limit per task. Raise it for larger datasets or more iterations. Memory is 4 GB per task, set by `--mem` in `run_replicates.sh`.

**4. Try a small version first.** Use a test `RUN_NAME` with `ITERATIONS=500`, `CV=2` and `SEEDS=1`, and check that it finishes cleanly.

**5. Submit from the repo root:**

```
bash submit_<name>.sh
```

### Check progress

```
squeue -u $USER
cat logs/<RUN_NAME>/summary.out
```

Each task also writes its own `.out` and `.err` file in `logs/<RUN_NAME>/`.

### Get the results

| File in `results/<RUN_NAME>/` | Contents |
|---|---|
| `summary.csv` | Mean of each metric per config, plus smallest and largest rule set |
| `all_replicates.csv` | One row per fold and seed |

If `baseline` was included, `logs/<RUN_NAME>/summary.out` also has a Wilcoxon signed-rank test of each method against it, paired by seed.

To copy them to a laptop, run this from the repo root on the laptop:

```
scp -r <username>@hpc-transfer01.csmc.edu:/common/<username>/heros/results/<RUN_NAME> ./results/
```

### If some tasks fail

The summary job still runs. It warns that runs are missing and keeps the individual files in `results/<RUN_NAME>/runs`.

**1. Find the cause** in the failed task's `.err` file. The number at the end of the file name is the task number; fold = number % `CV` and seed = number / `CV`, rounded down.

**2. Rerun only those tasks,** with the same settings as the original run. For example, for tasks 12 and 57 of `interval_search`:

```
CV=10 ITERATIONS=50000 TOLERANCE=0 GRID_RESOLUTION=10 ALPHA=0.05 MIN_INSTANCES=10 \
  sbatch --array=12,57 -t 8:00:00 \
  -o "logs/<RUN_NAME>/%x_%A_%a.out" -e "logs/<RUN_NAME>/%x_%A_%a.err" \
  evaluation/hpc/run_replicates.sh interval_search MUX6_QUANT results/<RUN_NAME>/runs
```

**3. Redo the summary** once they finish. `--expected` is folds x seeds x configs x tolerances (600 in the example above):

```
source ~/common/miniconda3/etc/profile.d/conda.sh
conda activate heros
python evaluation/summarize_replicates.py results/<RUN_NAME>/runs --out-dir results/<RUN_NAME> --expected 600 --remove-runs
```

`--remove-runs` deletes the individual files only if all the expected runs are present.

## Common errors

| Message | Fix |
|---|---|
| `invalid choice` for the dataset | Use a name from the list above. The older `MUX6_QF_500` and `MIMIC` options were removed. |
| `unknown config(s)` | Use `interval_search`, not `local_quant_opt_v7`. Check old `submit_*.sh` copies. |
| `results/... already exists` | Choose a new `RUN_NAME`. |
| `No module named 'src'` or file not found | Run from the repo root. |

Older result files use the label `local_quant_opt_v7`. Rename it to `interval_search` before combining them with new runs.

The `num_quantiles` setting is now `grid_resolution`, including the column name in result files. **Old `submit_*.sh` copies that set `NUM_QUANTILES` will not give an error:** the setting is ignored and the default of 10 bins is used. Copy the current submit script again, or rename the setting to `GRID_RESOLUTION` in both places it appears.
