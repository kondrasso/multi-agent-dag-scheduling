"""
Offline scheduling evaluation for the shared experimental protocol.

Test corpus (MCTS-NG/NN+GA): 48 topology classes x 10 instances = 480 DAGs
per (n, ws) combination.  Results reported as mean % improvement over DONF.

Usage (single cell):
  uv run python -m dag_scheduling.evaluation.benchmark --ws 1 --n 30

Usage (full 3×3 table, with trained weights):
  uv run python -m dag_scheduling.evaluation.benchmark \\
      --ws 1 2 3 --n 30 60 90 \\
      --nn_dir results/ --mcts_dir results/

Usage (with MILP reference on a tractable prefix of each test cell):
  uv run python -m dag_scheduling.evaluation.benchmark \\
      --ws 1 2 3 --n 30 60 90 \\
      --milp_solver highs --milp_limit 5 --milp_time_limit 900 --milp_gap 0.03

Weights are looked up as {dir}/nn_ws{ws}_n{n}.npy and {dir}/mcts_ws{ws}_n{n}.npy.
Requested weight files and their versioned metadata must exist for every cell.
"""

from __future__ import annotations
import argparse
import csv
import json
from dataclasses import asdict
import numpy as np
from pathlib import Path

from dag_scheduling.baselines.heuristics import run_all, BASELINES, donf
from dag_scheduling.data.frozen import load_corpus, corpus_path, pair_identity, digest
from dag_scheduling.core.validation import validate_schedule
from dag_scheduling.evaluation.metrics import improvement, proximity
from dag_scheduling.algorithms.nn.train import nn_schedule
from dag_scheduling.algorithms.nn.checkpoint import load_weights
from dag_scheduling.algorithms.mcts.search import (
    DEFAULT_MAX_TREE_DEPTH, MAX_ROLLOUTS_PER_DECISION, _warn_legacy_h,
    validate_rollout_budget,
)
from dag_scheduling.algorithms.mcts.train import mcts_schedule
from dag_scheduling.milp.solve import MilpSolverConfig, solve_milp
from dag_scheduling.protocol import (
    FULL_TOPOLOGIES,
    MCTS_DISPLAY_NAME,
    NN_DISPLAY_NAME,
    TEST_PER_CLASS,
    make_test_corpus as _make_test_corpus,
)

N_TEST_PER_CLASS = TEST_PER_CLASS   # 48 x 10 = 480 DAGs per (n, ws)
TEST_INSTANCES_PER_CELL = len(FULL_TOPOLOGIES) * N_TEST_PER_CLASS


def make_test_corpus(n: int, ws: int):
    """Generate the standard 480-DAG test corpus for one (n, ws) cell."""
    return _make_test_corpus(n=n, ws=ws, n_per_class=N_TEST_PER_CLASS)


def _pct_improvement(baseline: np.ndarray, method: np.ndarray) -> float:
    """Mean per-instance percent improvement over a baseline."""
    return improvement(baseline, method)


def evaluate_cell(
    n: int,
    ws: int,
    nn_weights: np.ndarray | None = None,
    mcts_weights: np.ndarray | None = None,
    mcts_k: int = 5,
    mcts_iter: int = MAX_ROLLOUTS_PER_DECISION,
    mcts_h: int | None = None,
    milp_solver: str | None = None,
    milp_limit: int = 0,
    milp_time_limit: float = 900.0,
    milp_gap: float = 0.03,
    milp_threads: int | None = None,
    milp_seed: int = 0,
    milp_tee: bool = False,
    *,
    mcts_max_tree_depth: int = DEFAULT_MAX_TREE_DEPTH,
    mcts_seed: int = 0,
    corpus=None,
    records_path: str | None = None,
    reference_cache: str | None = None,
    marl_checkpoint: str | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray] | None]:
    """Run all algorithms on the (n, ws) test corpus.

    Returns:
      - full results over the complete test corpus
      - optional MILP reference bundle over the solved tractable prefix
    """
    _warn_legacy_h(mcts_h)
    validate_rollout_budget(mcts_iter)
    if corpus is None:
        corpus = make_test_corpus(n, ws)
    rows = []
    cache = {}
    if reference_cache:
        for row in json.loads(Path(reference_cache).read_text()):
            if row.get("timing_convention") != "receiver-batched-v1":
                raise ValueError("Reference timing convention mismatch")
            key = (row["graph_id"], row["platform_id"])
            if key in cache:
                raise ValueError("Duplicate reference pair")
            cache[key] = row
    marl = None
    if marl_checkpoint:
        from dag_scheduling.algorithms.marl.train import load_checkpoint
        from dag_scheduling.algorithms.nn.checkpoint import assert_held_out
        assert_held_out(json.loads(Path(marl_checkpoint, "run.json").read_text()), corpus)
        marl = load_checkpoint(marl_checkpoint, ws=ws, n=n)


    alg_names = ["DONF"] if ws >= 4 else list(BASELINES.keys())
    if marl is not None:
        alg_names.append("MARL-HDS")
    if nn_weights is not None:
        alg_names.append(NN_DISPLAY_NAME)
    if mcts_weights is not None:
        alg_names.append(MCTS_DISPLAY_NAME)

    results: dict[str, list[float]] = {a: [] for a in alg_names}
    milp_bundle: dict[str, list[float]] | None = None
    milp_config: MilpSolverConfig | None = None
    if milp_solver is not None and milp_limit > 0:
        milp_bundle = {
            "MILP": [],
            "instance_idx": [],
        }
        for alg in alg_names:
            milp_bundle[alg] = []
        milp_config = MilpSolverConfig(
            solver=milp_solver,
            time_limit=milp_time_limit,
            mip_gap=milp_gap,
            threads=milp_threads,
            seed=milp_seed,
            tee=milp_tee,
        )
    milp_disabled = False

    last_journal = None
    if records_path:
        Path(records_path).parent.mkdir(parents=True, exist_ok=True)
        Path(records_path + ".jsonl").write_text("")

    def flush(final=False):
        nonlocal last_journal
        if records_path is None:
            return
        path = Path(records_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        if rows:
            event = json.dumps(rows[-1], allow_nan=False)
            if event != last_journal:
                with Path(records_path + ".jsonl").open("a") as journal:
                    journal.write(event + "\n")
                last_journal = event
        if final:
            temporary = path.with_suffix(path.suffix + ".tmp")
            temporary.write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n")
            temporary.replace(path)
        feasible = sum(bool(row.get("milp", {}).get("has_solution")) for row in rows)
        attempted = sum("milp" in row or "milp_error" in row for row in rows)
        completed = sum(row["status"] == "complete" for row in rows)
        summary = {"requested": len(corpus), "attempted": len(rows), "completed": completed,
                   "expected_instances": 10000 if ws >= 4 else 480,
                   "run_complete": completed == len(corpus),
                   "milp_attempted": attempted, "milp_feasible": feasible,
                   "milp_failed": attempted-feasible}
        Path(records_path + ".summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    flush()
    try:
        for instance_idx, (dag, platform) in enumerate(corpus):
            identity = pair_identity(dag, platform)
            key = (identity["graph_id"], identity["platform_id"])
            cached = cache.get(key)
            if reference_cache and cached is None:
                raise ValueError(f"Missing reference pair: {key}")
            row = dict(identity, workspace=ws, n=n, instance_idx=instance_idx,
                       timing_convention="receiver-batched-v1",
                       nn_weights=digest(nn_weights.tolist()) if nn_weights is not None else None,
                       mcts_weights=digest(mcts_weights.tolist()) if mcts_weights is not None else None,
                       marl_checkpoint=marl_checkpoint,
                       settings={"mcts_iter": mcts_iter, "mcts_k": mcts_k,
                                 "mcts_depth": mcts_max_tree_depth, "mcts_seed": mcts_seed + instance_idx},
                       makespans={}, status="started")
            rows.append(row)
            flush()
            ms = ({name: cached["makespans"][name] for name in BASELINES if name in alg_names}
                  if cached else ({"DONF": donf(dag, platform)} if ws >= 4 else run_all(dag, platform)))
            for alg, v in ms.items():
                results[alg].append(v)
            current: dict[str, float] = dict(ms)
            if marl is not None:
                from dag_scheduling.algorithms.marl.train import marl_schedule
                value = marl_schedule(dag, platform, marl)
                results["MARL-HDS"].append(value)
                current["MARL-HDS"] = value
            if nn_weights is not None:
                nn_ms = nn_schedule(dag, platform, nn_weights)
                results[NN_DISPLAY_NAME].append(nn_ms)
                current[NN_DISPLAY_NAME] = nn_ms
            if mcts_weights is not None:
                mcts_ms = mcts_schedule(
                    dag, platform, mcts_weights, k=mcts_k, n_iter=mcts_iter,
                    max_tree_depth=mcts_max_tree_depth, seed=mcts_seed + instance_idx,
                )
                results[MCTS_DISPLAY_NAME].append(mcts_ms)
                current[MCTS_DISPLAY_NAME] = mcts_ms

            row["makespans"] = current
            for value in current.values():
                improvement(value, value)
            if milp_disabled and instance_idx < milp_limit:
                row["milp_error"] = "Backend disabled after earlier failure"
            if (
                milp_bundle is not None
                and milp_config is not None
                and not milp_disabled
                and instance_idx < milp_limit
            ):
                try:
                    if cached is not None and "milp" in cached:
                        from dag_scheduling.milp.solve import MilpSolution
                        payload = dict(cached["milp"])
                        for field in ("assignment", "start_times", "reception_times", "finish_times"):
                            payload[field] = {int(k): v for k, v in payload.get(field, {}).items()}
                        solution = MilpSolution(**payload)
                        if solution.has_solution:
                            checked = validate_schedule(dag, platform, solution.assignment, solution.start_times, solution.makespan)
                            if not checked.valid:
                                raise ValueError(f"Invalid cached MILP: {checked.errors}")
                    else:
                        solution = solve_milp(dag, platform, milp_config)
                    row["milp"] = asdict(solution)
                except Exception as exc:
                    msg = str(exc)
                    row["milp_error"] = msg
                    print(
                        f"[warn] MILP solve failed in WS{ws} n={n} instance={instance_idx + 1}: {msg}"
                    )
                    if "size-limited license" in msg or "not available" in msg.lower():
                        milp_disabled = True
                    row["status"] = "complete"
                    flush()
                    continue

                if solution.has_solution and solution.makespan is not None:
                    milp_bundle["MILP"].append(solution.makespan)
                    milp_bundle["instance_idx"].append(instance_idx)
                    for alg in alg_names:
                        milp_bundle[alg].append(current[alg])

            row["status"] = "complete"
            flush()
    finally:
        flush(final=True)

    result_arrays = {a: np.array(v) for a, v in results.items()}
    if milp_bundle is None:
        return result_arrays, None
    return result_arrays, {a: np.array(v) for a, v in milp_bundle.items()}


def print_table(table: dict[tuple[int, int], dict[str, np.ndarray]],
                n_values: list[int], ws_values: list[int],
                alg_names: list[str]):
    """
    Print protocol summary table: rows = (ws, n), columns = improvement over DONF.
    """
    col_w = 8
    header_algs = [a for a in alg_names if a != "DONF"]
    print(f"\n{'':>12}" + "".join(f"  {a:>{col_w}}" for a in header_algs))
    print("-" * (12 + (col_w + 2) * len(header_algs)))

    for ws in ws_values:
        for n in n_values:
            key = (n, ws)
            if key not in table:
                continue
            res = table[key]
            donf = res["DONF"]
            row = f"WS{ws} n={n:>3}"
            for a in header_algs:
                if a in res:
                    pct = _pct_improvement(donf, res[a])
                    row += f"  {pct:>{col_w}.2f}%"
                else:
                    row += f"  {'N/A':>{col_w}}"
            print(row)
        if ws != ws_values[-1]:
            print()


def print_milp_proximity_table(
    table: dict[tuple[int, int], dict[str, np.ndarray]],
    n_values: list[int],
    ws_values: list[int],
    alg_names: list[str],
):
    """Print proximity-to-MILP table (higher is better)."""
    header_algs = [a for a in alg_names if a != "MILP"]
    col_w = 8
    print(f"\n{'':>12}" + "".join(f"  {a:>{col_w}}" for a in header_algs))
    print("-" * (12 + (col_w + 2) * len(header_algs)))

    for ws in ws_values:
        for n in n_values:
            key = (n, ws)
            if key not in table:
                continue
            res = table[key]
            milp = res["MILP"]
            count = len(milp)
            row = f"WS{ws} n={n:>3}"
            for a in header_algs:
                if a in res and count:
                    prox = proximity(milp, res[a])
                    row += f"  {prox:>{col_w}.2f}%"
                else:
                    row += f"  {'N/A':>{col_w}}"
            row += f"   (N={count})"
            print(row)
        if ws != ws_values[-1]:
            print()


def _build_improvement_rows(
    table: dict[tuple[int, int], dict[str, np.ndarray]],
    n_values: list[int],
    ws_values: list[int],
    alg_names: list[str],
) -> list[dict[str, str | int | float]]:
    rows: list[dict[str, str | int | float]] = []
    header_algs = [a for a in alg_names if a != "DONF"]
    for ws in ws_values:
        for n in n_values:
            key = (n, ws)
            if key not in table:
                continue
            res = table[key]
            donf = res["DONF"]
            for alg in header_algs:
                if alg not in res:
                    continue
                rows.append({
                    "workspace": ws,
                    "dag_size": n,
                    "metric": "improvement_over_donf_pct",
                    "algorithm": alg,
                    "value": _pct_improvement(donf, res[alg]),
                    "instances": int(len(donf)),
                })
    return rows


def _build_milp_rows(
    table: dict[tuple[int, int], dict[str, np.ndarray]],
    n_values: list[int],
    ws_values: list[int],
    alg_names: list[str],
) -> list[dict[str, str | int | float]]:
    rows: list[dict[str, str | int | float]] = []
    header_algs = [a for a in alg_names if a != "MILP"]
    for ws in ws_values:
        for n in n_values:
            key = (n, ws)
            if key not in table:
                continue
            res = table[key]
            milp = res["MILP"]
            count = int(len(milp))
            if count == 0:
                continue
            for alg in header_algs:
                if alg not in res:
                    continue
                prox = proximity(milp, res[alg])
                rows.append({
                    "workspace": ws,
                    "dag_size": n,
                    "metric": "proximity_to_milp_pct",
                    "algorithm": alg,
                    "value": prox,
                    "instances": count,
                })
    return rows


def _write_csv(path: str, rows: list[dict[str, str | int | float]]) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["workspace", "dag_size", "metric", "algorithm", "value", "instances"]
    with out.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"saved csv -> {out}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", required=True)
    p.add_argument("--family", choices=["shared", "marl", "nn-large"], default="shared")
    p.add_argument("--records-dir", default="results/records")
    p.add_argument("--reference-cache")
    p.add_argument("--marl-checkpoint")
    p.add_argument("--ws",       type=int,  nargs="+", default=[1])
    p.add_argument("--n",        type=int,  nargs="+", default=[30])
    p.add_argument("--nn_dir",   type=str,  default=None,
                   help="directory containing nn_ws{ws}_n{n}.npy files")
    p.add_argument("--mcts_dir", type=str,  default=None,
                   help="directory containing mcts_ws{ws}_n{n}.npy files")
    p.add_argument("--k",        type=int,  default=5)
    p.add_argument("--iter", type=int, default=MAX_ROLLOUTS_PER_DECISION,
                   help="rollouts per branching MCTS decision (1 to %(default)s, default: %(default)s)")
    p.add_argument("--max-tree-depth", type=int, default=DEFAULT_MAX_TREE_DEPTH,
                   help="maximum number of MCTS tree edges per decision (default: 30)")
    p.add_argument("--mcts-seed", type=int, default=0,
                   help="first rollout seed in each test cell (default: 0)")
    p.add_argument("--h",        type=int, help="deprecated rollout prefix (ignored)")
    p.add_argument("--milp_solver", choices=["highs", "gurobi"], default=None,
                   help="optional MILP reference backend")
    p.add_argument("--milp_limit", type=int, default=0,
                   help="solve MILP only on the first N test DAGs per cell")
    p.add_argument("--milp_time_limit", type=float, default=900.0)
    p.add_argument("--milp_gap", type=float, default=0.03)
    p.add_argument("--milp_threads", type=int, default=None)
    p.add_argument("--milp_seed", type=int, default=0)
    p.add_argument("--milp_tee", action="store_true")
    p.add_argument("--summary_csv", type=str, default=None,
                   help="optional CSV for the improvement-over-DONF summary table")
    p.add_argument("--milp_summary_csv", type=str, default=None,
                   help="optional CSV for the MILP proximity summary table")
    args = p.parse_args()

    table: dict[tuple[int, int], dict[str, np.ndarray]] = {}
    milp_table: dict[tuple[int, int], dict[str, np.ndarray]] = {}
    all_alg_names = list(BASELINES.keys())
    nn_seen = mcts_seen = False

    for ws in args.ws:
        for n in args.n:
            print(f"Evaluating WS{ws} n={n} …", flush=True)

            corpus = load_corpus(corpus_path(args.data_dir, "marl" if args.family == "marl" else "nn", "test", ws, n),
                                 family=args.family, split="test", workspace=ws, n=n)
            nn_w = mcts_w = None
            if args.nn_dir:
                path = Path(args.nn_dir) / f"nn_ws{ws}_n{n}.npy"
                nn_w = load_weights(path, method="nn", ws=ws, n=n, corpus=corpus)
                nn_seen = True
            if args.mcts_dir:
                path = Path(args.mcts_dir) / f"mcts_ws{ws}_n{n}.npy"
                mcts_w = load_weights(path, method="mcts", ws=ws, n=n, corpus=corpus)
                mcts_seen = True

            if args.marl_checkpoint and args.family != "marl":
                raise ValueError("MARL checkpoint requires the MARL test family")
            cell_results, cell_milp = evaluate_cell(
                n, ws, nn_w, mcts_w,
                mcts_k=args.k, mcts_iter=args.iter, mcts_h=args.h,
                mcts_max_tree_depth=args.max_tree_depth, mcts_seed=args.mcts_seed,
                milp_solver=args.milp_solver,
                milp_limit=args.milp_limit,
                milp_time_limit=args.milp_time_limit,
                milp_gap=args.milp_gap,
                milp_threads=args.milp_threads,
                milp_seed=args.milp_seed,
                milp_tee=args.milp_tee, corpus=corpus,
                records_path=str(Path(args.records_dir) / f"ws{ws}_n{n}.json") if args.records_dir else None,
                reference_cache=args.reference_cache, marl_checkpoint=args.marl_checkpoint,
            )
            table[(n, ws)] = cell_results
            if cell_milp is not None:
                milp_table[(n, ws)] = cell_milp

    if nn_seen and NN_DISPLAY_NAME not in all_alg_names:
        all_alg_names.append(NN_DISPLAY_NAME)
    if mcts_seen and MCTS_DISPLAY_NAME not in all_alg_names:
        all_alg_names.append(MCTS_DISPLAY_NAME)
    if args.marl_checkpoint:
        all_alg_names.append("MARL-HDS")

    print("\n=== Mean % improvement over DONF (positive = better than DONF) ===")
    print_table(table, args.n, args.ws, all_alg_names)
    if args.summary_csv:
        _write_csv(
            args.summary_csv,
            _build_improvement_rows(table, args.n, args.ws, all_alg_names),
        )

    if milp_table:
        milp_alg_names = ["MILP"] + all_alg_names
        print("\n=== Mean proximity to MILP reference (higher = closer to MILP) ===")
        print_milp_proximity_table(milp_table, args.n, args.ws, milp_alg_names)
        if args.milp_summary_csv:
            _write_csv(
                args.milp_summary_csv,
                _build_milp_rows(milp_table, args.n, args.ws, milp_alg_names),
            )
