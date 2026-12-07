"""Materialize typed training/test inputs and verify frozen split manifests."""
from __future__ import annotations
import argparse
import json
from pathlib import Path

from dag_scheduling.core.platform import LARGE_SCALE_N, make_workspace
from dag_scheduling.data.frozen import save_corpus, load_corpus, corpus_path, pair_identity
from dag_scheduling.protocol import (
    LARGE_TEST_SEED, LARGE_TRAIN_SEED, SMALL_WORKSPACES, OFFLINE_DAG_SIZES,
    make_large_random_corpus, make_marl_training_corpus, make_marl_test_corpus,
    make_nn_training_corpus, make_mcts_training_corpus, make_test_corpus, experiment_matrix,
)

load = load_corpus


def generate_all(ws_values=SMALL_WORKSPACES, n_values=OFFLINE_DAG_SIZES,
                 data_dir="data", large=False, overwrite=False, backend_mode=None):
    out = Path(data_dir)
    for n in n_values:
        for method, split, builder in (
            ("marl", "train", make_marl_training_corpus),
            ("marl", "test", make_marl_test_corpus),
            ("nn", "train", make_nn_training_corpus),
            ("mcts", "train", make_mcts_training_corpus),
            ("nn", "test", make_test_corpus),
        ):
            graphs = None
            family = "marl" if method == "marl" else "shared"
            if not overwrite:
                for ws in ws_values:
                    path = corpus_path(out, method, split, ws, n)
                    if path.exists():
                        saved = load_corpus(path, family=family, split=split, workspace=ws, n=n)
                        ids = [pair_identity(d, p)["graph_id"] for d, p in saved]
                        if graphs is not None and ids != saved_ids:
                            raise ValueError("Resumed workspaces contain different graph cohorts")
                        graphs, saved_ids = [dag for dag, _ in saved], ids
            # Reuse the same graph identities on each small platform, including resumes.
            for ws in ws_values:
                path = corpus_path(out, method, split, ws, n)
                if path.exists() and not overwrite:
                    continue
                if graphs is None:
                    graphs = [dag for dag, _ in builder(n=n, ws=ws, backend_mode=backend_mode)]
                pairs = [(dag, make_workspace(ws)) for dag in graphs]
                save_corpus(path, pairs, family=family, split=split, workspace=ws, n=n)
                print(f"saved {path}: {len(pairs)} graphs")
    if large:
        for ws, n in LARGE_SCALE_N.items():
            for split, count, seed in (("train", 3000, LARGE_TRAIN_SEED), ("test", 10000, LARGE_TEST_SEED)):
                path = corpus_path(out, "nn", split, ws, n)
                if path.exists() and not overwrite:
                    load_corpus(path, family="nn-large", split=split, workspace=ws, n=n)
                    continue
                pairs = make_large_random_corpus(ws, count, seed + ws*10000, backend_mode=backend_mode)
                save_corpus(path, pairs, family="nn-large", split=split, workspace=ws, n=n)
                print(f"saved {path}: {len(pairs)} graphs")


def generate_smoke(data_dir):
    """Write two distinct three-task fixtures per split for CLI smoke runs."""
    from dag_scheduling.core.dag import SchedulingDAG
    for offset, (method, split, family) in enumerate((
        ("nn", "train", "shared"), ("mcts", "train", "shared"),
        ("nn", "test", "shared"), ("marl", "train", "marl"),
        ("marl", "test", "marl"),
    )):
        pairs = []
        for sample in range(2):
            dag = SchedulingDAG()
            for i, kind in enumerate(("CPU", "GPU", "IO")):
                dag.add_task(i, (1 + 10*offset + sample + i) * 1e9, 0.1, kind)
            dag.add_dependency(0, 2, 1e8)
            dag.generation = {"profile": "constructed-three-task-smoke", "sample": sample}
            pairs.append((dag, make_workspace(1)))
        path = corpus_path(data_dir, method, split, 1, 3)
        save_corpus(path, pairs, family=family, split=split, workspace=1, n=3)
        print(f"saved {path}: {len(pairs)} graphs")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--ws", type=int, nargs="+", default=list(SMALL_WORKSPACES))
    parser.add_argument("--n", type=int, nargs="+", default=list(OFFLINE_DAG_SIZES))
    parser.add_argument("--data_dir", default="data")
    parser.add_argument("--large", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--backend-mode", type=int, choices=range(4))
    parser.add_argument("--manifest-only", action="store_true")
    parser.add_argument("--smoke", action="store_true", help="write tiny constructed WS1/n3 fixtures")
    args = parser.parse_args()
    if args.manifest_only:
        print(json.dumps(experiment_matrix(), indent=2))
    elif args.smoke:
        generate_smoke(args.data_dir)
    else:
        generate_all(args.ws, args.n, args.data_dir, args.large, args.overwrite, args.backend_mode)
