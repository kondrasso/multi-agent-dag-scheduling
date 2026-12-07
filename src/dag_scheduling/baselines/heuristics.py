"""
Offline DAG scheduling baselines.

All five heuristics follow the same schedule-construction loop:
  1. prioritise ready tasks using a method-specific rule
  2. select the top task
  3. assign to a compatible executor using the method-specific placement rule
  4. commit and update ready set

HPS and PETS use insertion-aware EFT placement: if an already-built executor
timeline has an idle gap large enough for the selected task after its data-ready
time, the task can be inserted into that gap.

Returns makespan (float).
"""

from __future__ import annotations
from dataclasses import dataclass
import math

from dag_scheduling.core.dag import SchedulingDAG
from dag_scheduling.core.platform import Platform, BANDWIDTH
from dag_scheduling.core.simulator import ScheduleState
from dag_scheduling.core.eft import input_timing


# ------------------------------------------------------------------
# shared helpers
# ------------------------------------------------------------------

PriorityValue = float | tuple[float, ...]


@dataclass(frozen=True)
class _Interval:
    start: float
    finish: float

def _avg_proc(dag: SchedulingDAG, idx: int, platform: Platform) -> float:
    """Average processing time over compatible executors (w_bar)."""
    execs = platform.compatible(dag.node_type(idx))
    if not execs:
        return 0.0
    return sum(e.processing_time(dag.compute_cost(idx)) for e in execs) / len(execs)


def _comm_time(volume: float) -> float:
    return volume / BANDWIDTH


def _upward_rank(dag: SchedulingDAG, platform: Platform) -> dict[int, float]:
    """rank_u(vi) = w_bar(vi) + max_{vj in succ}(b_bar(i,j) + rank_u(vj))"""
    topo = dag.topological_order()
    rank: dict[int, float] = {}
    for idx in reversed(topo):
        w = _avg_proc(dag, idx, platform)
        succs = dag.successors(idx)
        if not succs:
            rank[idx] = w
        else:
            rank[idx] = w + max(
                _comm_time(dag.comm_cost(idx, s)) + rank.get(s, 0.0)
                for s in succs
            )
    return rank


def _downward_rank(dag: SchedulingDAG, platform: Platform) -> dict[int, float]:
    """rank_d(vi) = max_{vj in pred}(rank_d(vj) + w_bar(vj) + b_bar(j,i))"""
    topo = dag.topological_order()
    rank: dict[int, float] = {}
    for idx in topo:
        preds = dag.predecessors(idx)
        if not preds:
            rank[idx] = 0.0
        else:
            rank[idx] = max(
                rank.get(p, 0.0) + _avg_proc(dag, p, platform)
                + _comm_time(dag.comm_cost(p, idx))
                for p in preds
            )
    return rank


def _data_ready_time(
    dag: SchedulingDAG,
    task_idx: int,
    executor_id: int,
    state: ScheduleState,
) -> float:
    """Earliest computation start on an otherwise empty executor."""
    latest, incoming = input_timing(task_idx, executor_id, dag, state.aft, state.assigned)
    return latest + incoming


def _find_insertion_slot(
    dag: SchedulingDAG,
    platform: Platform,
    task_idx: int,
    executor_id: int,
    state: ScheduleState,
    intervals: dict[int, list[_Interval]],
) -> tuple[float, float]:
    """Earliest feasible non-overlapping slot on an executor timeline."""
    exc = platform.by_id(executor_id)
    duration = exc.processing_time(dag.compute_cost(task_idx))
    start, incoming = input_timing(task_idx, executor_id, dag, state.aft, state.assigned)
    duration += incoming
    if not math.isfinite(start):
        return math.inf, math.inf

    for interval in intervals.get(executor_id, []):
        finish = start + duration
        if finish <= interval.start:
            return start + incoming, finish
        start = max(start, interval.finish)
    return start + incoming, start + duration


def _insertion_place(
    dag: SchedulingDAG,
    platform: Platform,
    task_idx: int,
    state: ScheduleState,
    intervals: dict[int, list[_Interval]],
) -> tuple[int, float, float]:
    """Insertion-based EFT placement over compatible executors."""
    candidates = platform.compatible(dag.node_type(task_idx))
    if not candidates:
        raise ValueError(f"No executor of type {dag.node_type(task_idx)!r} in platform")

    best: tuple[float, float, int] | None = None
    for exc in candidates:
        start, finish = _find_insertion_slot(dag, platform, task_idx, exc.id, state, intervals)
        candidate = (finish, exc.id, start)
        if best is None or candidate < best:
            best = candidate

    assert best is not None
    finish, executor_id, start = best
    return executor_id, start, finish


def _commit_with_interval(
    state: ScheduleState,
    intervals: dict[int, list[_Interval]],
    task_idx: int,
    executor_id: int,
    start: float,
    finish: float,
) -> None:
    """Commit an insertion placement while preserving executor tail time."""
    previous_tail = state.executor_available.get(executor_id, 0.0)
    state.commit(task_idx, executor_id, start, finish)
    state.executor_available[executor_id] = max(previous_tail, finish)
    intervals.setdefault(executor_id, []).append(_Interval(state.reception_times[task_idx], finish))
    intervals[executor_id].sort(key=lambda item: (item.start, item.finish))


def _schedule_greedy(
    dag: SchedulingDAG,
    platform: Platform,
    priority: dict[int, PriorityValue],
    *,
    insertion: bool = False,
) -> float:
    """Generic greedy scheduler: highest priority ready task, then placement."""
    state = ScheduleState(dag, platform)
    intervals: dict[int, list[_Interval]] = {e.id: [] for e in platform.executors}
    while not state.is_done():
        if not state.ready:
            break
        task = max(state.ready_queue, key=lambda t: priority[t])
        if insertion:
            exc_id, start, finish = _insertion_place(dag, platform, task, state, intervals)
            _commit_with_interval(state, intervals, task, exc_id, start, finish)
        else:
            state.schedule_task(task)
    return state.makespan


# ------------------------------------------------------------------
# DONF  (Degree of Node First)
# WOD priority, EFT placement.
# ------------------------------------------------------------------

def donf(dag: SchedulingDAG, platform: Platform) -> float:
    """
    DONF weighted-out-degree rule.
    WOD(vi) = sum_{vj in succ(vi)} 1/in_degree(vj)
    """
    priority = {}
    for idx in dag.indices():
        wod = sum(
            1.0 / dag.in_degree(s)
            for s in dag.successors(idx)
            if dag.in_degree(s) > 0
        )
        priority[idx] = wod
    return _schedule_greedy(dag, platform, priority)


# ------------------------------------------------------------------
# CPOP  (Critical Path on a Processor)
# priority = rank_u + rank_d; CP tasks → CP-processor, rest → EFT.
# ------------------------------------------------------------------

def cpop(dag: SchedulingDAG, platform: Platform) -> float:
    """
    CPOP — eqs. (cpop_rank_u), (cpop_rank_d), (cpop_priority).
    CP processor = executor minimising cumulative processing time of CP tasks.
    """
    rank_u = _upward_rank(dag, platform)
    rank_d = _downward_rank(dag, platform)
    priority = {idx: rank_u[idx] + rank_d[idx] for idx in dag.indices()}

    cp_tasks = set()
    if dag.entry_nodes():
        task = min(dag.entry_nodes(), key=lambda t: (-rank_u[t], dag.node_id(t)))
        while True:
            cp_tasks.add(task)
            successors = dag.successors(task)
            if not successors:
                break
            task = min(successors, key=lambda t: (
                -(_comm_time(dag.comm_cost(task, t)) + rank_u[t]), dag.node_id(t)))

    best_cp_exec: dict[str, int] = {}  # node_type -> best executor id
    for ntype in ("CPU", "GPU", "IO"):
        execs = platform.compatible(ntype)
        if not execs:
            continue
        cp_of_type = [t for t in cp_tasks if dag.node_type(t) == ntype]
        if not cp_of_type:
            continue
        best_e = min(
            execs,
            key=lambda e: (sum(e.processing_time(dag.compute_cost(t)) for t in cp_of_type), e.id),
        )
        best_cp_exec[ntype] = best_e.id

    state = ScheduleState(dag, platform)
    intervals = {e.id: [] for e in platform.executors}
    while not state.is_done():
        task = min(state.ready, key=lambda t: (-priority[t], dag.node_id(t)))
        ntype = dag.node_type(task)
        if task in cp_tasks and ntype in best_cp_exec:
            exc_id = best_cp_exec[ntype]
            start, finish = _find_insertion_slot(dag, platform, task, exc_id, state, intervals)
        else:
            exc_id, start, finish = _insertion_place(dag, platform, task, state, intervals)
        _commit_with_interval(state, intervals, task, exc_id, start, finish)

    return state.makespan


# ------------------------------------------------------------------
# HCPT  (Heterogeneous Critical Parent Trees)
# Critical tasks seed predecessor-first traversal, completed by a virtual exit.
# ------------------------------------------------------------------

def hcpt(dag: SchedulingDAG, platform: Platform) -> float:
    """List critical tasks and their unlisted ancestors, then place by EFT."""
    topo = dag.topological_order()
    avg_proc = {idx: _avg_proc(dag, idx, platform) for idx in dag.indices()}

    aest: dict[int, float] = {}
    critical_parent: dict[int, int | None] = {}
    for idx in topo:
        preds = dag.predecessors(idx)
        if not preds:
            aest[idx] = 0.0
            critical_parent[idx] = None
            continue
        parent = max(
            preds,
            key=lambda p: aest[p] + avg_proc[p] + _comm_time(dag.comm_cost(p, idx)),
        )
        critical_parent[idx] = parent
        aest[idx] = aest[parent] + avg_proc[parent] + _comm_time(dag.comm_cost(parent, idx))

    exits = list(dag.dummy_exit().predecessors)
    project_length = max((aest[idx] + avg_proc[idx] for idx in exits), default=0.0)

    alst: dict[int, float] = {}
    for idx in reversed(topo):
        succs = dag.successors(idx)
        if not succs:
            alst[idx] = project_length - avg_proc[idx]
        else:
            alst[idx] = min(
                alst[s] - _comm_time(dag.comm_cost(idx, s)) - avg_proc[idx]
                for s in succs
            )

    # A virtual zero-cost exit visits every real sink, including short branches.
    critical = [t for t in topo if math.isclose(aest[t], alst[t], rel_tol=1e-9)]
    listed, order = set(), []
    for root in critical + exits:
        stack = [(root, False)]
        while stack:
            task, expanded = stack.pop()
            if task in listed:
                continue
            if expanded:
                listed.add(task)
                order.append(task)
            else:
                stack.append((task, True))
                parents = sorted(dag.predecessors(task), key=lambda t: -aest[t])
                stack.extend((parent, False) for parent in reversed(parents))
    state = ScheduleState(dag, platform)
    for task in order:
        state.schedule_task(task)
    return state.makespan


# ------------------------------------------------------------------
# HPS  (High-Performance Task Scheduling)
# Level order, then recursive maximum incoming/outgoing Link Cost.
# Insertion-aware EFT placement.
# ------------------------------------------------------------------

def hps(dag: SchedulingDAG, platform: Platform) -> float:
    """
    HPS — link-based priority with insertion-aware EFT placement.
    """
    levels, links, priority = {}, {}, {}
    for idx in dag.topological_order():
        parents = dag.predecessors(idx)
        levels[idx] = 1 + max((levels[p] for p in parents), default=0)
        incoming = max((_comm_time(v) for _, v in dag.in_edges(idx)), default=0.0)
        outgoing = max((_comm_time(v) for _, v in dag.out_edges(idx)), default=0.0)
        links[idx] = incoming + outgoing + max((links[p] for p in parents), default=0.0)
        priority[idx] = (-levels[idx], links[idx])
    return _schedule_greedy(dag, platform, priority, insertion=True)


# ------------------------------------------------------------------
# PETS  (Performance Effective Task Scheduling)
# ------------------------------------------------------------------

def pets(dag: SchedulingDAG, platform: Platform) -> float:
    """Rank tasks within precedence levels using PETS Eq. (8), then place by insertion EFT."""
    levels: dict[int, int] = {}
    ranks: dict[int, int] = {}
    priority: dict[int, PriorityValue] = {}
    for idx in dag.topological_order():
        parents = dag.predecessors(idx)
        levels[idx] = 1 + max((levels[parent] for parent in parents), default=0)
        parent_rank = max((ranks[parent] for parent in parents), default=0)
        avg_time = _avg_proc(dag, idx, platform)
        transfer_time = sum(_comm_time(volume) for _, volume in dag.out_edges(idx))
        score = avg_time + transfer_time + parent_rank

        # Eq. (8) rounds the sum to the nearest integer, with halves rounded up.
        lower = math.floor(score)
        ranks[idx] = lower + int(score - lower >= 0.5)
        priority[idx] = (-levels[idx], ranks[idx], -avg_time)

    return _schedule_greedy(dag, platform, priority, insertion=True)


# ------------------------------------------------------------------
# convenience: run all baselines on one (dag, platform) pair
# ------------------------------------------------------------------

BASELINES: dict[str, callable] = {
    "DONF": donf,
    "CPOP": cpop,
    "HCPT": hcpt,
    "HPS":  hps,
    "PETS": pets,
}


def run_all(dag: SchedulingDAG, platform: Platform) -> dict[str, float]:
    return {name: fn(dag, platform) for name, fn in BASELINES.items()}
