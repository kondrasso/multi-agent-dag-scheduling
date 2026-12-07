from __future__ import annotations

from dataclasses import dataclass, field, asdict
from importlib.metadata import version, PackageNotFoundError
import math
from time import perf_counter
from typing import Any

import pyomo.environ as pyo
from pyomo.opt import SolverFactory

from dag_scheduling.core.dag import SchedulingDAG
from dag_scheduling.core.platform import Platform
from dag_scheduling.core.validation import validate_schedule
from dag_scheduling.milp._result import SolverValues
from dag_scheduling.milp.model import MilpInstance, build_instance, build_pyomo_model


MILP_SOLVERS = ("highs", "gurobi")


@dataclass(frozen=True)
class MilpSolverConfig:
    solver: str = "highs"
    time_limit: float | None = 900.0
    mip_gap: float | None = 0.03
    threads: int | None = None
    seed: int = 0
    tee: bool = False
    method: int = 4


@dataclass(frozen=True)
class MilpSolution:
    solver: str
    status: str
    termination_condition: str
    has_solution: bool
    makespan: float | None
    best_bound: float | None
    mip_gap: float | None
    runtime_sec: float | None
    start_times: dict[int, float]
    assignment: dict[int, int]
    reception_times: dict[int, float] = field(default_factory=dict)
    finish_times: dict[int, float] = field(default_factory=dict)
    solver_objective: float | None = None
    validation_errors: tuple[str, ...] = ()
    solver_version: str = "unknown"
    solver_settings: dict = field(default_factory=dict)


def _pyomo_solver_name(solver: str) -> str:
    lowered = solver.lower()
    if lowered == "highs":
        return "appsi_highs"
    if lowered == "gurobi":
        return "gurobi"
    raise ValueError(f"Unsupported MILP solver: {solver!r}")


def is_solver_available(solver: str) -> bool:
    pyomo_name = _pyomo_solver_name(solver)
    try:
        return bool(SolverFactory(pyomo_name).available(False))
    except Exception:
        return False


def _result_item(container: Any, key: str) -> Any:
    if len(container) == 0:
        return None
    item = container[0]
    return item[key] if key in item else None


def _finite_number(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _safe_value(obj: Any) -> float | None:
    return _finite_number(pyo.value(obj, exception=False))


def gurobi_options(config):
    options = {"Seed": config.seed, "Method": config.method}
    for name, value in (("TimeLimit", config.time_limit), ("MIPGap", config.mip_gap),
                        ("Threads", config.threads)):
        if value is not None:
            options[name] = value
    return options


def _solve_model(
    model: pyo.ConcreteModel,
    config: MilpSolverConfig,
):
    solver_name = _pyomo_solver_name(config.solver)
    solver = SolverFactory(solver_name)
    if not solver.available(False):
        raise RuntimeError(f"Solver {config.solver!r} is not available")

    if solver_name == "appsi_highs":
        if config.time_limit is not None:
            solver.config.time_limit = config.time_limit
        if config.mip_gap is not None:
            solver.config.mip_gap = config.mip_gap
        solver.config.stream_solver = config.tee
        solver.highs_options["random_seed"] = config.seed
        if config.threads is not None:
            solver.highs_options["threads"] = config.threads
        # Legacy Appsi overwrites config.time_limit with its timelimit argument.
        # Defer loading so a time limit without an incumbent is a normal result.
        results = solver.solve(
            model, tee=config.tee, timelimit=config.time_limit, load_solutions=False
        )
        if len(results.solution):
            model.solutions.load_from(results)
        return results

    results = solver.solve(model, tee=config.tee, options=gurobi_options(config), load_solutions=False)
    if len(results.solution):
        model.solutions.load_from(results)
    return results


def solve_milp(
    dag: SchedulingDAG,
    platform: Platform,
    config: MilpSolverConfig | None = None,
) -> MilpSolution:
    config = config or MilpSolverConfig()
    instance = build_instance(dag, platform)
    values = _solve_pyomo(instance, config)
    return _validated_solution(dag, platform, instance, config, values)


def _solve_pyomo(instance: MilpInstance, config: MilpSolverConfig) -> SolverValues:
    model = build_pyomo_model(instance)
    started = perf_counter()
    results = _solve_model(model, config)
    elapsed = perf_counter() - started

    status = str(_result_item(results.solver, "Status") or "unknown")
    termination = str(
        _result_item(results.solver, "Termination condition") or "unknown"
    )
    runtime_sec = _result_item(results.solver, "Wall time")
    if runtime_sec is None:
        runtime_sec = _result_item(results.solver, "Time")
    runtime = _finite_number(runtime_sec)
    if runtime is None:
        runtime = elapsed

    return SolverValues(
        status, termination, runtime,
        _finite_number(_result_item(results.problem, "Lower bound")),
        _safe_value(model.C_max),
        {j: _safe_value(model.S[j]) for j in instance.tasks},
        {(j, i): _safe_value(model.X[j, i]) for j in instance.tasks for i in instance.executors},
    )


def _validated_solution(
    dag: SchedulingDAG,
    platform: Platform,
    instance: MilpInstance,
    config: MilpSolverConfig,
    result: SolverValues,
) -> MilpSolution:
    best_bound = _finite_number(result.best_bound)
    # Keep the solver objective separate: C_max can be slack in a stopped solve.
    solver_objective = _finite_number(result.objective)
    start_times: dict[int, float] = {}
    assignment: dict[int, int] = {}
    extraction_errors: list[str] = []
    for task_idx in instance.tasks:
        start = _finite_number(result.starts.get(task_idx))
        if start is not None:
            start_times[task_idx] = start
        values = {i: _finite_number(result.assignments.get((task_idx, i))) for i in instance.executors}
        if any(v is None or min(abs(v), abs(v - 1.0)) > 1e-6 for v in values.values()):
            extraction_errors.append(f"Task {task_idx}: missing or nonbinary assignment")
            continue
        selected = [i for i, v in values.items() if v is not None and v > 0.5]
        if len(selected) == 1:
            assignment[task_idx] = selected[0]
        else:
            extraction_errors.append(f"Task {task_idx}: expected one executor")

    checked = validate_schedule(dag, platform, assignment, start_times)
    errors = extraction_errors + list(checked.errors)
    if solver_objective is None:
        errors.append("No finite solver incumbent objective")
    elif checked.makespan is not None and solver_objective + 1e-6 < checked.makespan:
        errors.append("Solver objective is below the schedule makespan")
    has_solution = not errors
    makespan = checked.makespan if has_solution else None

    # Gap describes the solver incumbent and bound, never the configured stop gap.
    # Missing/nonfinite bounds and inconsistent bounds cannot certify optimality.
    mip_gap = None
    if has_solution and solver_objective is not None and best_bound is not None:
        if best_bound <= makespan + 1e-6:
            difference = max(solver_objective - best_bound, 0.0)
            if solver_objective != 0:
                mip_gap = difference / abs(solver_objective)
            elif difference == 0:
                mip_gap = 0.0

    try:
        backend_version = version("highspy" if config.solver == "highs" else "gurobipy")
    except PackageNotFoundError:
        backend_version = "unavailable"
    return MilpSolution(
        solver=config.solver,
        solver_version=backend_version, solver_settings=asdict(config),
        status=result.status,
        termination_condition=result.termination,
        has_solution=has_solution,
        makespan=makespan,
        best_bound=best_bound,
        mip_gap=mip_gap,
        runtime_sec=result.runtime,
        start_times=start_times if has_solution else {},
        assignment=assignment if has_solution else {},
        reception_times=checked.reception_times if has_solution else {},
        finish_times=checked.finish_times if has_solution else {},
        solver_objective=solver_objective,
        validation_errors=tuple(errors),
    )
