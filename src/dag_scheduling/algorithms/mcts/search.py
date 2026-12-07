"""
MCTS-NG task selection.

Each search expands a depth-limited tree and simulates complete schedules.

Tree nodes hold shallow copies of ScheduleState so the DAG graph
object itself is never copied (it's read-only).

UCB1 exploration constant C = sqrt(2) (standard MCTS-NG default).
"""

from __future__ import annotations
from collections.abc import Iterable
import math
import warnings
import numpy as np

from dag_scheduling.core.simulator import ScheduleState
from dag_scheduling.algorithms.nn.model import score_tasks

C_EXPLORE = 2.0
DEFAULT_MAX_TREE_DEPTH = 30
MAX_ROLLOUTS_PER_DECISION = 100


def validate_rollout_budget(n_iter: int) -> None:
    if not isinstance(n_iter, (int, np.integer)) or not 1 <= n_iter <= MAX_ROLLOUTS_PER_DECISION:
        raise ValueError(f"n_iter must be an integer between 1 and {MAX_ROLLOUTS_PER_DECISION}")


def _warn_legacy_h(h: int | None) -> None:
    if h is not None:
        warnings.warn(
            "The rollout prefix h is deprecated and ignored. "
            "All rollouts sample ready tasks uniformly until completion.",
            FutureWarning, stacklevel=3,
        )


class _Node:
    __slots__ = ("state", "parent", "task_idx",
                 "depth", "children", "untried", "Q", "N")

    def __init__(self, state: ScheduleState,
                 parent: "_Node | None",
                 task_idx: int | None,
                 candidates: list[int]):
        self.state = state
        self.parent = parent
        self.task_idx = task_idx        # task that led to this node
        self.depth = 0 if parent is None else parent.depth + 1
        self.children: dict[int, _Node] = {}
        self.untried: list[int] = list(reversed(candidates))  # pop highest priority first
        self.Q: float = 0.0
        self.N: int = 0

    def ucb1(self, parent_n: int) -> float:
        if self.N == 0:
            return math.inf
        return self.Q / self.N + C_EXPLORE * math.sqrt(math.log(parent_n) / self.N)

    def is_fully_expanded(self) -> bool:
        return len(self.untried) == 0

    def best_child(self) -> "_Node":
        return max(self.children.values(), key=lambda c: c.ucb1(self.N))


def _rank_candidates(tasks: Iterable[int], metrics: np.ndarray,
                     weights: np.ndarray, k: int) -> list[int]:
    """Top-k ready tasks by descending neural score, then ascending index."""
    ready = sorted(tasks)
    if len(ready) <= 1:
        return ready
    scores = score_tasks(ready, metrics, weights)
    order = np.argsort(-scores, kind="stable")
    return [ready[i] for i in order[:k]]


def _simulate(node: "_Node", rng: np.random.Generator) -> float:
    """Uniformly sample ready tasks through completion; return negative makespan."""
    state = node.state.shallow_copy()
    while not state.is_done():
        ready = sorted(state.ready)
        if not ready:
            raise ValueError("unfinished schedule has no ready task")
        state.schedule_task(ready[int(rng.integers(len(ready)))])
    return -state.makespan


def mcts_select(
    state: ScheduleState,
    candidates: list[int],
    metrics: np.ndarray,
    weights: np.ndarray,
    n_iter: int = MAX_ROLLOUTS_PER_DECISION,
    h: int | None = None,
    k: int = 5,
    *,
    max_tree_depth: int = DEFAULT_MAX_TREE_DEPTH,
    rng: np.random.Generator | None = None,
) -> int:
    """
    Run MCTS-NG and return the selected task index.

    state:      current (committed) ScheduleState — not modified
    candidates: eligible root tasks, ranked by the scorer before expansion
    metrics:    normalised (max_idx+1, 13) metric array
    weights:    NN+GA chromosome (95,)
    n_iter:     completed rollouts per decision with multiple ready tasks
    h:          deprecated rollout prefix, ignored
    k:          candidate cap for tree nodes
    max_tree_depth: maximum number of tree edges from the current decision
    rng:        generator shared across rollouts; defaults to seed 0
    """
    _warn_legacy_h(h)
    validate_rollout_budget(n_iter)
    if min(k, max_tree_depth) < 1:
        raise ValueError("k and max_tree_depth must each be at least 1")
    if not candidates:
        raise ValueError("a search decision requires at least one ready task")
    if len(candidates) == 1:
        return candidates[0]
    candidates = _rank_candidates(candidates, metrics, weights, k)
    if rng is None:
        rng = np.random.default_rng(0)

    root = _Node(state.shallow_copy(), parent=None,
                 task_idx=None, candidates=list(candidates))

    for _ in range(n_iter):
        # --- Selection ---
        node = root
        while node.depth < max_tree_depth and node.is_fully_expanded() and node.children:
            node = node.best_child()

        # --- Expansion ---
        if node.depth < max_tree_depth and node.untried:
            task = node.untried.pop()
            child_state = node.state.shallow_copy()
            child_state.schedule_task(task)
            child_cands = []
            if node.depth + 1 < max_tree_depth:
                child_cands = _rank_candidates(child_state.ready, metrics, weights, k)
            child = _Node(child_state, parent=node,
                          task_idx=task, candidates=child_cands)
            node.children[task] = child
            node = child

        # --- Simulation ---
        value = _simulate(node, rng)

        # --- Backpropagation ---
        while node is not None:
            node.N += 1
            node.Q += value
            node = node.parent

    if not root.children:
        return candidates[0]
    # Each expanded child has at least one rollout, and Q sums negative makespans.
    best = max(root.children.values(), key=lambda child: child.Q / child.N)
    return best.task_idx
