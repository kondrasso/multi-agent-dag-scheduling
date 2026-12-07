"""Independent feasibility check of complete aggregate-input schedules.

This reconstructs reception and finish times from input data and assignments;
it does not use the scheduler's placement helpers or the MILP expressions.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
import math

from dag_scheduling.core.dag import SchedulingDAG
from dag_scheduling.core.platform import BANDWIDTH, Platform


@dataclass(frozen=True)
class ScheduleValidation:
    errors: tuple[str, ...]
    reception_times: dict[int, float]
    finish_times: dict[int, float]
    makespan: float | None

    @property
    def valid(self) -> bool:
        return not self.errors


def validate_schedule(
    dag: SchedulingDAG,
    platform: Platform,
    assignment: dict[int, int],
    start_times: dict[int, float],
    makespan: float | None = None,
    *,
    tolerance: float = 1e-6,
) -> ScheduleValidation:
    """Check [R,F) ordering, including zero-length events, within absolute tolerance.

    ``start_times`` denotes computation starts S. An optional reported makespan
    must equal max(F); a solver's possibly slack C_max is checked by its wrapper.
    """
    if not math.isfinite(tolerance) or tolerance < 0:
        raise ValueError("Validation tolerance must be finite and nonnegative")
    tasks = set(dag.indices())
    errors: list[str] = []
    reception: dict[int, float] = {}
    finish: dict[int, float] = {}
    if set(assignment) != tasks or set(start_times) != tasks:
        return ScheduleValidation(("Incomplete or extraneous schedule entries",), {}, {}, None)
    executors = {e.id: e for e in platform.executors}
    if len(executors) != len(platform.executors):
        return ScheduleValidation(("Duplicate executor IDs",), {}, {}, None)
    for task in tasks:
        exc = executors.get(assignment[task])
        if exc is None or exc.executor_type != dag.node_type(task):
            errors.append(f"Task {task}: incompatible executor")
            continue
        work = dag.compute_cost(task)
        start = start_times[task]
        if (not math.isfinite(start) or not math.isfinite(work) or work < 0
                or not math.isfinite(exc.gflops) or exc.gflops <= 0):
            errors.append(f"Task {task}: invalid time or processing input")
            continue
        incoming = 0.0
        for pred in dag.predecessors(task):
            volume = dag.comm_cost(pred, task)
            if not math.isfinite(volume) or volume < 0:
                errors.append(f"Edge {pred}->{task}: invalid communication input")
            elif assignment[pred] != assignment[task]:
                incoming += volume / BANDWIDTH
        reception[task] = start - incoming
        finish[task] = start + work / exc.gflops / 1e9
        if not math.isfinite(reception[task]) or not math.isfinite(finish[task]):
            errors.append(f"Task {task}: nonfinite derived time")
        elif reception[task] < -tolerance:
            errors.append(f"Task {task}: negative reception start")
    if errors:
        return ScheduleValidation(tuple(errors), reception, finish, None)
    for task in tasks:
        for pred in dag.predecessors(task):
            if reception[task] + tolerance < finish[pred]:
                errors.append(f"Edge {pred}->{task}: reception precedes predecessor finish")
    for left, right in combinations(sorted(tasks), 2):
        if assignment[left] != assignment[right]:
            continue
        # The disjunction also excludes a zero-length event inside an occupied block.
        if not (finish[left] <= reception[right] + tolerance
                or finish[right] <= reception[left] + tolerance):
            errors.append(f"Tasks {left},{right}: receiver occupancy overlaps")
    actual = max(finish.values(), default=0.0)
    if makespan is not None and (
        not math.isfinite(makespan) or abs(makespan - actual) > tolerance
    ):
        errors.append("Reported makespan differs from maximum finish time")
    return ScheduleValidation(tuple(errors), reception, finish, actual)
