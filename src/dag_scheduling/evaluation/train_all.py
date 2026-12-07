"""
Train NN+GA and MCTS-NG hyper-heuristics for all (ws, n) combinations.

Full protocol:
  NN+GA:  n ∈ {30, 60, 90},  ws ∈ {1, 2, 3},  1000 GA generations, pop=150
  MCTS-NG: n ∈ {30, 60, 90}, ws ∈ {1, 2, 3},   150 GA generations, pop=150

Weights + training history saved to --out_dir:
  nn_ws{ws}_n{n}.npy
  nn_ws{ws}_n{n}_history.npy
  mcts_ws{ws}_n{n}.npy
  mcts_ws{ws}_n{n}_history.npy

If --data_dir is set, pre-generated corpora are loaded from there
(see generate_data.py). Otherwise, corpora are generated on the fly.

Usage:
  # train everything
  uv run python -m dag_scheduling.evaluation.train_all --out_dir results/

  # with pre-generated data (faster, reproducible)
  uv run python -m dag_scheduling.evaluation.train_all \\
      --data_dir data/ --out_dir results/

  # single cell
  uv run python -m dag_scheduling.evaluation.train_all \\
      --alg nn --ws 1 --n 30 --out_dir results/
"""

from __future__ import annotations
import argparse
from pathlib import Path
from dag_scheduling.core.platform import LARGE_SCALE_N
from dag_scheduling.data.frozen import corpus_path

from dag_scheduling.algorithms.nn.train   import train as train_nn
from dag_scheduling.algorithms.mcts.train import train as train_mcts
from dag_scheduling.algorithms.mcts.search import DEFAULT_MAX_TREE_DEPTH
from dag_scheduling.protocol import (
    MCTS_DISPLAY_NAME,
    NN_DISPLAY_NAME,
    OFFLINE_DAG_SIZES,
    SMALL_WORKSPACES,
)

_WS_VALUES = list(SMALL_WORKSPACES)
_N_VALUES = list(OFFLINE_DAG_SIZES)


def _load_corpus(data_dir: Path | None, filename: str):
    """Return pre-loaded corpus or None (train script generates it on the fly)."""
    if data_dir is None:
        return None
    path = data_dir / filename
    if not path.exists():
        raise FileNotFoundError(path)
    from dag_scheduling.evaluation.generate_data import load
    print(f"  loading corpus from {path}")
    import re
    match = re.fullmatch(r"train_(marl|nn|mcts)(_large)?_ws(\d+)(?:_n(\d+))?\.pkl", filename)
    if match is None:
        raise ValueError("Unrecognized training corpus filename")
    method, large, ws, n = match.groups()
    return load(path, family="nn-large" if large else ("marl" if method == "marl" else "shared"),
                split="train", workspace=int(ws), n=LARGE_SCALE_N[int(ws)] if large else int(n))


def train_all(
    alg: str = "both",
    ws_values: list[int] = _WS_VALUES,
    n_values: list[int] = _N_VALUES,
    out_dir: str = "results",
    data_dir: str | None = None,
    seed: int = 0,
    verbose: bool = True,
    *,
    mcts_max_tree_depth: int = DEFAULT_MAX_TREE_DEPTH,
    generations: int | None = None,
    population: int = 150,
    large: bool = False,
):
    out = Path(out_dir)
    data = Path(data_dir) if data_dir else None

    if large:
        ws_values = list(LARGE_SCALE_N)
        if alg != "nn" or data is None:
            raise ValueError("Large training requires --alg nn and --data_dir")
    for ws in ws_values:
        for n in ([LARGE_SCALE_N[ws]] if ws >= 4 else n_values):
            if alg in ("nn", "both"):
                corpus = _load_corpus(data, f"train_nn_large_ws{ws}.pkl" if ws >= 4 else f"train_nn_ws{ws}_n{n}.pkl")
                weights_path = str(out / f"nn_ws{ws}_n{n}.npy")
                print(f"\n{'='*60}")
                print(f"Training {NN_DISPLAY_NAME:<7} ws={ws}  n={n}  → {weights_path}")
                print(f"{'='*60}")
                train_nn(ws=ws, n=n, pop_size=population, n_gens=1000 if generations is None else generations,
                         seed=seed, out=weights_path,
                         corpus=corpus, verbose=verbose)

            if alg in ("mcts", "both"):
                corpus = _load_corpus(data, f"train_mcts_ws{ws}_n{n}.pkl")
                weights_path = str(out / f"mcts_ws{ws}_n{n}.npy")
                print(f"\n{'='*60}")
                print(f"Training {MCTS_DISPLAY_NAME:<7} ws={ws}  n={n}  → {weights_path}")
                print(f"{'='*60}")
                train_mcts(ws=ws, n=n, pop_size=population, n_gens=150 if generations is None else generations,
                           seed=seed, out=weights_path,
                           max_tree_depth=mcts_max_tree_depth,
                           corpus=corpus, verbose=verbose)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--alg",      choices=["nn", "mcts", "both"], default="both")
    p.add_argument("--ws",       type=int, nargs="+", default=_WS_VALUES)
    p.add_argument("--n",        type=int, nargs="+", default=_N_VALUES)
    p.add_argument("--out_dir",  type=str, default="results")
    p.add_argument("--data_dir", type=str, default=None,
                   help="directory with pre-generated .pkl corpora (generate_data.py)")
    p.add_argument("--seed",     type=int, default=0)
    p.add_argument("--max-tree-depth", type=int, default=DEFAULT_MAX_TREE_DEPTH,
                   help="maximum number of MCTS tree edges per decision (default: 30)")
    p.add_argument("--large", action="store_true")
    p.add_argument("--gens", type=int)
    p.add_argument("--pop", type=int, default=150)
    p.add_argument("--quiet",    action="store_true")
    args = p.parse_args()

    train_all(
        alg=args.alg,
        ws_values=args.ws,
        n_values=args.n,
        out_dir=args.out_dir,
        data_dir=args.data_dir,
        seed=args.seed,
        verbose=not args.quiet,
        mcts_max_tree_depth=args.max_tree_depth,
        generations=args.gens, population=args.pop, large=args.large,
    )
