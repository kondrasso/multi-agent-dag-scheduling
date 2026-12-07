# Multi-Agent DAG Scheduling

Research code for heterogeneous DAG scheduling experiments. The repository
contains Python implementations for offline MARL-HDS, MCTS-NG, and NN+GA
experiments, plus a C++ simulator for online MLVP experiments.

The code models typed tasks and typed executors (`CPU`, `GPU`, `IO`),
communication delays, DAGGEN-generated workloads, heuristic baselines,
learned schedulers, and MILP reference solves.

## Contents

- `src/dag_scheduling/protocol.py` - shared experiment protocol: topology
  grids, workspace IDs, DAG sizes, seed offsets, and corpus builders.
- `src/dag_scheduling/baselines/` - DONF, CPOP, HCPT, HPS, and PETS.
- `src/dag_scheduling/algorithms/` - MARL-HDS, MCTS-NG, NN+GA, and GA helpers.
  See the [MARL-HDS scheduling cost](src/dag_scheduling/algorithms/marl/COMPLEXITY.md)
  and the [MCTS-NG search procedure and cost](src/dag_scheduling/algorithms/mcts/SEARCH.md).
- `src/dag_scheduling/milp/` - Pyomo MILP model and HiGHS/Gurobi solve wrappers.
- `src/dag_scheduling/evaluation/` - benchmark, training, data, and MILP-reference
  entrypoints.
- `cpp/mlvp/` - C++ MLVP simulator, tuning tools, and full-scale pipeline.
- `tests/` - Python smoke and regression tests.

Generated outputs such as `results/`, `cpp/mlvp/runs/`, build directories,
virtual environments, caches, and local manuscript/reference drops are ignored
by Git.

## Setup

Use Python 3.12 and `uv`.

```bash
git submodule update --init --recursive
uv sync
```

For optional Gurobi support:

```bash
uv sync --extra gurobi
```

Build DAGGEN:

```bash
make daggen
```

## Test

Run the normal smoke suite:

```bash
make test
```

Run the additional MLVP benchmark smoke:

```bash
make smoke
```

Run lightweight NN+GA, MCTS-NG, and MARL-HDS training smokes:

```bash
make smoke-training
```

Check a Linux/WSL machine for solver, CUDA, and build readiness:

```bash
make preflight
```

## Offline Python Experiments

Freeze a fresh small-scale corpus with an explicit DAGGEN raw cost mode (0–3):

```bash
uv run python -m dag_scheduling.evaluation.generate_data \
  --backend-mode 2 --ws 1 2 3 --n 30 60 90 --data_dir data
```

The manifests record the raw mode, topology labels, explicit task types, graph
hashes and ordered platform speeds. Training and evaluation load these saved
inputs. Supplied trusted pickle corpora can be imported with
`dag_scheduling.data.frozen.load_corpus` and `save_corpus`, specifying the family,
split, workspace and task count. Missing requested files fail explicitly.

Evaluate the saved small-scale cohort:

```bash
uv run python -m dag_scheduling.evaluation.benchmark \
  --ws 1 2 3 \
  --n 30 60 90 \
  --data-dir data --records-dir results/records \
  --summary_csv results/offline_summary.csv
```

Add a MILP reference prefix with HiGHS:

```bash
uv run python -m dag_scheduling.evaluation.benchmark \
  --ws 1 \
  --n 30 \
  --data-dir data --records-dir results/records \
  --milp_solver highs \
  --milp_limit 1 \
  --milp_time_limit 20 \
  --milp_gap 0.03 \
  --summary_csv results/offline_summary.csv \
  --milp_summary_csv results/offline_milp_summary.csv
```

Train NN+GA and MCTS-NG hyper-heuristics:

```bash
uv run python -m dag_scheduling.evaluation.train_all \
  --alg both \
  --ws 1 2 3 \
  --n 30 60 90 \
  --data_dir data \
  --out_dir results
```

Train MARL-HDS with RLlib:

```bash
CUDA_VISIBLE_DEVICES=0 uv run python -m dag_scheduling.algorithms.marl.train \
  --ws 1 \
  --n 30 \
  --corpus data/train_marl_ws1_n30.pkl \
  --iters 350000 \
  --gpus 1 \
  --out results/marl_ws1_n30
```

Evaluate a fixed MARL checkpoint on its separate test cohort:

```bash
uv run python -m dag_scheduling.evaluation.benchmark \
  --ws 1 --n 30 --data-dir data --family marl \
  --marl-checkpoint results/marl_ws1_n30 --records-dir results/marl-eval
```

NN+GA and MCTS-NG share 48×10 test graphs per small cell; MARL-HDS uses
24×20. Their training cohorts contain three graphs per class. Add `--nn_dir`
and `--mcts_dir` to the benchmark to evaluate saved scorers. Each `.npy` scorer
has a required `.json` sidecar identifying its 95 weights, training inputs and
`real-task-minmax-constant-half-v1` feature convention. Evaluation rejects
training/test overlap and mismatched metadata. `--reference-cache` reuses keyed
baseline and validated MILP rows from an earlier cell report.

For the six large NN+GA/DONF cells, generate with `--large`, train with
`train_all --alg nn --large --data_dir data`, then evaluate the matching
`--ws`/`--n` pair with `--family nn-large --nn_dir results --data-dir data`.
`generate_data --manifest-only` prints every cell and its expected counts.

Instance JSON, append-only `.jsonl` progress and `.summary.json` files record
completed/attempted counts, graph/platform identities, settings and solver
outcomes. Improvement is the mean of per-instance `100*(baseline-method)/baseline`;
MILP proximity is the mean of `100*reference/method`, with positive finite
denominators. The offline simulator reserves each receiver for the sum of remote
input transfers followed by computation. Online MLVP uses its event simulator
with sender serialization.

## MLVP C++ Experiments

Build MLVP tools:

```bash
make mlvp
```

Run a quick generated benchmark:

```bash
./cpp/mlvp/build/bin/mlvp_benchmark \
  --generate 2 \
  --n 20 \
  --workspace 1 \
  --assign-types alpha \
  --policies mlvp,donf,fifo,minmin,maxmin
```

Run the full-scale MLVP pipeline:

```bash
./cpp/mlvp/scripts/run_full_mlvp.sh \
  --jobs 24 \
  --backend-mode 2 \
  --population 100 \
  --generations 60
```

The pipeline writes:

- `reports/summary_eval.csv` - aggregate policy means.
- `reports/instances_eval.csv` - per-instance rows for plots and diagnostics.
- `reports/weights.txt` - one MLVP triple fitted on the pooled four-workspace training set.
- `reports/history.csv` - pooled tuning history.
- `reports/weights.txt.run.csv` - calibration inputs and settings.

See [cpp/mlvp/MLVP_FULL_RUN.md](cpp/mlvp/MLVP_FULL_RUN.md) for the longer
MLVP runbook.

## Cleaning

Remove Python caches and C++ build outputs:

```bash
make clean
```

Remove generated result directories and local run artifacts as well:

```bash
make distclean
```

`make distclean` intentionally does not remove `.venv/` or ignored local
manuscript/reference folders. Delete those manually only when you are sure you
no longer need them.

## Notes for Public Release

- This repository contains the implementation code for algorithms used in thesis
  experiments on heterogeneous DAG scheduling for "Heterogeneous Computational
  DAG Scheduling: Adaptive Learning and Search under Compatibility and
  Communication Constraints".
- Manuscript files are not part of this repository.

## License

The original code in this repository is released under the Zero-Clause BSD
License. Third-party dependencies and submodules retain their own licenses.
