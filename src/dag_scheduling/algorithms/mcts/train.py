"""
MCTS-NG training.

Same neural scoring model and GA family as NN+GA, but:
  - GA: 150 generations (not 1000)
  - Training corpus: fat={0.2, 0.5} → 48 topology classes × 3 = 144 DAGs per n
  - Fitness evaluated by running full MCTS-NG schedule (not plain NN+GA schedule)

Training and inference share the candidate cap, iteration budget and tree depth.

Usage:
  uv run python -m dag_scheduling.algorithms.mcts.train \
      --ws 1 --n 30 --gens 150 --out results/mcts_ws1_n30.npy
"""

from __future__ import annotations
import argparse
import numpy as np
from pathlib import Path
from dag_scheduling.algorithms.nn.checkpoint import save_metadata
from dag_scheduling.data.frozen import load_corpus, validate_pair

from dag_scheduling.core.platform import Platform
from dag_scheduling.core.simulator import ScheduleState
from dag_scheduling.core.metrics import compute_metrics, normalise
from dag_scheduling.algorithms.ga import run_ga
from dag_scheduling.algorithms.nn.model import CHROMOSOME_LEN
from dag_scheduling.algorithms.mcts.search import (
    DEFAULT_MAX_TREE_DEPTH, MAX_ROLLOUTS_PER_DECISION, _warn_legacy_h,
    mcts_select, validate_rollout_budget,
)
from dag_scheduling.protocol import (
    MCTS_DISPLAY_NAME,
    TRAIN_PER_CLASS,
    make_mcts_training_corpus,
)

N_TRAIN_PER_CLASS = TRAIN_PER_CLASS   # 48 x 3 = 144


def make_corpus(n: int, ws: int, n_per_class: int, seed_offset: int = 0):
    return make_mcts_training_corpus(
        n=n,
        ws=ws,
        n_per_class=n_per_class,
        seed_offset=seed_offset,
    )


def mcts_schedule(dag, platform: Platform, weights: np.ndarray,
                  k: int = 5, n_iter: int = MAX_ROLLOUTS_PER_DECISION, h: int | None = None, *,
                  max_tree_depth: int = DEFAULT_MAX_TREE_DEPTH, seed: int = 0) -> float:
    """Run one schedule with a seeded rollout stream shared by all decisions."""
    _warn_legacy_h(h)
    validate_rollout_budget(n_iter)
    rng = np.random.default_rng(seed)
    M = normalise(compute_metrics(dag, platform), dag.indices()).astype(np.float32)
    state = ScheduleState(dag, platform)
    while not state.is_done():
        ready = list(state.ready)
        task = mcts_select(state, ready, M, weights, n_iter=n_iter, k=k,
                           max_tree_depth=max_tree_depth, rng=rng)
        state.schedule_task(task)
    return state.makespan


def make_fitness_fn(corpus, k: int, n_iter: int, h: int | None = None, *,
                    max_tree_depth: int = DEFAULT_MAX_TREE_DEPTH, seed: int = 0):
    """Evaluate every chromosome with the same initial rollout seed per graph."""
    _warn_legacy_h(h)
    validate_rollout_budget(n_iter)
    def fitness(weights: np.ndarray) -> float:
        makespans = [
            mcts_schedule(dag, platform, weights, k=k, n_iter=n_iter,
                          max_tree_depth=max_tree_depth, seed=seed + instance_idx)
            for instance_idx, (dag, platform) in enumerate(corpus)
        ]
        return -float(np.mean(makespans))
    return fitness


def train(
    ws: int = 1,
    n: int = 30,
    pop_size: int = 150,
    n_gens: int = 150,
    k: int = 5,
    n_iter: int = MAX_ROLLOUTS_PER_DECISION,
    h: int | None = None,
    seed: int = 0,
    out: str = "results/mcts.npy",
    corpus=None,   # pre-loaded list of (dag, platform); generated if None
    verbose: bool = True,
    *,
    max_tree_depth: int = DEFAULT_MAX_TREE_DEPTH,
) -> np.ndarray:
    validate_rollout_budget(n_iter)
    if corpus is None:
        corpus = make_corpus(n, ws, N_TRAIN_PER_CLASS)
    if not corpus:
        raise ValueError("Training corpus is empty")
    for dag, platform in corpus:
        validate_pair(dag, platform, n=n)
    print(f"corpus: {len(corpus)} DAGs  |  chromosome_len={CHROMOSOME_LEN}")
    print(f"{MCTS_DISPLAY_NAME} params: k={k}, I={n_iter}, max_tree_depth={max_tree_depth}, seed={seed}")

    fitness_fn = make_fitness_fn(corpus, k=k, n_iter=n_iter, h=h,
                                 max_tree_depth=max_tree_depth, seed=seed)

    best_weights, history = run_ga(
        fitness_fn=fitness_fn,
        chromosome_len=CHROMOSOME_LEN,
        pop_size=pop_size,
        n_generations=n_gens,
        mutation_prob=0.8,
        seed=seed,
        verbose=verbose,
    )

    Path(out).parent.mkdir(parents=True, exist_ok=True)
    np.save(out, best_weights)
    save_metadata(out, method="mcts", ws=ws, n=n, corpus=corpus,
                  settings={"population": pop_size, "generation_cap": n_gens,
                            "generations_completed": len(history)-1, "seed": seed, "k": k, "simulations": n_iter, "tree_depth": max_tree_depth})
    log_path = out.replace(".npy", "_history.npy")
    np.save(log_path, np.array(history))
    print(f"saved weights → {out}  (best fitness={history[-1]:.4f})")
    print(f"saved history → {log_path}")
    return best_weights


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--ws",     type=int, default=1)
    p.add_argument("--n",      type=int, default=30)
    p.add_argument("--gens",   type=int, default=150)
    p.add_argument("--pop",    type=int, default=150)
    p.add_argument("--k",      type=int, default=5,  help="candidate cap")
    p.add_argument("--n_iter", type=int, default=MAX_ROLLOUTS_PER_DECISION,
                   help="rollouts per branching MCTS decision (1 to %(default)s, default: %(default)s)")
    p.add_argument("--max-tree-depth", type=int, default=DEFAULT_MAX_TREE_DEPTH,
                   help="maximum number of tree edges per decision (default: 30)")
    p.add_argument("--h",      type=int, help="deprecated rollout prefix (ignored)")
    p.add_argument("--seed",   type=int, default=0)
    p.add_argument("--out",    type=str, default="results/mcts.npy")
    p.add_argument("--corpus")
    args = p.parse_args()
    corpus = load_corpus(args.corpus, family="nn-large" if args.ws >= 4 else "shared",
                         split="train", workspace=args.ws, n=args.n) if args.corpus else None
    train(ws=args.ws, n=args.n, pop_size=args.pop, n_gens=args.gens,
          k=args.k, n_iter=args.n_iter, h=args.h, seed=args.seed, out=args.out, corpus=corpus,
          max_tree_depth=args.max_tree_depth)
