"""Aggregate-input EFT with receiver occupancy throughout reception and compute.

P = max predecessor finish, A = sum remote input delays,
R = max(executor availability, P), S = R + A, F = S + processing time.
Placements return (executor, S, F); the occupied interval is [R, F).
"""

from __future__ import annotations

import math

from dag_scheduling.core.dag import SchedulingDAG
from dag_scheduling.core.platform import Platform, BANDWIDTH


def comm_time(data_volume: float) -> float:
    """Convert finite, nonnegative input volume to seconds."""
    if not math.isfinite(data_volume) or data_volume < 0:
        raise ValueError("Communication volume must be finite and nonnegative")
    return data_volume / BANDWIDTH


def input_timing(
    task_idx: int,
    executor_id: int,
    dag: SchedulingDAG,
    aft: dict[int, float],
    assigned: dict[int, int],
) -> tuple[float, float]:
    """Return latest predecessor completion P and aggregate remote input time A."""
    latest = 0.0
    incoming = 0.0
    for pred in dag.predecessors(task_idx):
        if pred not in aft or pred not in assigned:
            raise ValueError(f"Task {task_idx} has an unscheduled predecessor {pred}")
        finish = aft[pred]
        if not math.isfinite(finish) or finish < 0:
            raise ValueError("Predecessor finish times must be finite and nonnegative")
        latest = max(latest, finish)
        delay = comm_time(dag.comm_cost(pred, task_idx))
        if assigned[pred] != executor_id:
            incoming += delay
    if not math.isfinite(incoming):
        raise ValueError("Aggregate input time must be finite")
    return latest, incoming


def place_on_executor(
    task_idx: int,
    executor_id: int,
    dag: SchedulingDAG,
    platform: Platform,
    executor_available: dict[int, float],
    aft: dict[int, float],
    assigned: dict[int, int],
) -> tuple[int, float, float]:
    """Append on a specified compatible executor, returning computation start S."""
    exc = platform.by_id(executor_id)
    if dag.node_type(task_idx) != exc.executor_type:
        raise ValueError(f"Executor {executor_id} is incompatible with task {task_idx}")
    latest, incoming = input_timing(task_idx, executor_id, dag, aft, assigned)
    available = executor_available.get(executor_id, 0.0)
    if not math.isfinite(available) or available < 0:
        raise ValueError("Executor availability must be finite and nonnegative")
    start = max(available, latest) + incoming
    finish = start + exc.processing_time(dag.compute_cost(task_idx))
    if not math.isfinite(finish):
        raise ValueError("Finish time must be finite")
    return executor_id, start, finish


def eft_place(
    task_idx: int,
    dag: SchedulingDAG,
    platform: Platform,
    executor_available: dict[int, float],
    aft: dict[int, float],
    assigned: dict[int, int],
) -> tuple[int, float, float]:
    """Return (executor, S, F), retaining platform order to break EFT ties."""
    candidates = platform.compatible(dag.node_type(task_idx))
    if not candidates:
        raise ValueError(f"No compatible executor for task {task_idx}")
    placements = (
        place_on_executor(task_idx, exc.id, dag, platform, executor_available, aft, assigned)
        for exc in candidates
    )
    return min(placements, key=lambda placement: placement[2])
