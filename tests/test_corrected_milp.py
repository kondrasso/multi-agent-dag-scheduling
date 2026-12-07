"""Tiny MILPs, exhaustive enumeration and extraction failure cases."""
from itertools import permutations, product
import math
import unittest
from unittest.mock import patch, MagicMock

import pyomo.environ as pyo
from pyomo.opt import SolverResults, SolverStatus, TerminationCondition

from dag_scheduling.core.platform import BANDWIDTH, Executor, Platform
from dag_scheduling.core.validation import validate_schedule
from dag_scheduling.milp.model import build_instance, build_pyomo_model
from dag_scheduling.milp.solve import MilpSolverConfig, _solve_model, solve_milp
from test_corrected_timing import example, fan_in


def enumerate_optimum(dag, platform):
    """Enumerate assignments and all precedence-respecting orders, without EFT/MILP."""
    tasks = dag.indices()
    best = math.inf
    choices = [[e.id for e in platform.compatible(dag.node_type(j))] for j in tasks]
    for selected in product(*choices):
        assignment = dict(zip(tasks, selected, strict=True))
        for order in permutations(tasks):
            rank = {j: pos for pos, j in enumerate(order)}
            if any(rank[p] > rank[j] for j in tasks for p in dag.predecessors(j)):
                continue
            tails = {e.id: 0.0 for e in platform.executors}
            finishes = {}
            for j in order:
                executor = assignment[j]
                ready = max((finishes[p] for p in dag.predecessors(j)), default=0.0)
                duration = dag.compute_cost(j) / platform.by_id(executor).gflops / 1e9
                incoming = sum(dag.comm_cost(p, j) / BANDWIDTH for p in dag.predecessors(j)
                               if assignment[p] != executor)
                finishes[j] = max(ready, tails[executor]) + incoming + duration
                tails[executor] = finishes[j]
            best = min(best, max(finishes.values(), default=0.0))
    return best


def fake_results(bound=1.0):
    result = SolverResults()
    result.solver.status = SolverStatus.warning
    result.solver.termination_condition = TerminationCondition.maxTimeLimit
    result.problem.lower_bound = bound
    return result


class CorrectedMilpTests(unittest.TestCase):
    def test_fan_in_and_full_receiver_occupancy_against_known_optima(self):
        cases = [(*fan_in(), 4),
                 (*example(["GPU", "IO", "CPU", "CPU"], [1, 1, 1, 5],
                           [(0, 2, 1), (1, 2, 1)]), 8),
                 (*example(["CPU", "GPU", "CPU"], [4, 1, 1],
                           [(0, 2, 9), (1, 2, 1)]), 6)]
        for dag, platform, expected in cases:
            with self.subTest(expected=expected):
                self.assertEqual(enumerate_optimum(dag, platform), expected)
                solution = solve_milp(dag, platform, MilpSolverConfig(time_limit=10, mip_gap=0))
                self.assertTrue(solution.has_solution, solution.validation_errors)
                self.assertAlmostEqual(solution.makespan, expected)
                self.assertTrue(validate_schedule(dag, platform, solution.assignment,
                                                  solution.start_times, solution.makespan).valid)
                self.assertEqual(set(solution.reception_times), set(dag.indices()))
                self.assertEqual(set(solution.finish_times), set(dag.indices()))

    def test_tiny_assignment_and_order_cases_match_exhaustive_enumeration(self):
        platform = Platform([Executor(0, "CPU", 1), Executor(1, "CPU", 2), Executor(2, "GPU", 1)])
        cases = [example(["CPU", "CPU", "GPU", "CPU"], [2, 1, 1, 2],
                         [(0, 3, 2), (1, 3, 3), (2, 3, 1)], platform),
                 example(["CPU", "CPU", "CPU"], [0, 0, 0], [(0, 2, 0)], platform),
                 example(["CPU", "GPU"], [0, 0], [(0, 1, 2)], platform),
                 example(["CPU", "CPU"], [1, 2], (),
                         Platform([Executor(0, "CPU", 1), Executor(1, "CPU", 0.001)]))]
        for dag, executors in cases:
            with self.subTest(tasks=len(dag), horizon=build_instance(dag, executors).horizon):
                solution = solve_milp(dag, executors, MilpSolverConfig(time_limit=10, mip_gap=0))
                self.assertTrue(solution.has_solution, solution.validation_errors)
                self.assertAlmostEqual(solution.makespan, enumerate_optimum(dag, executors), places=6)

    def test_product_linearization_and_pair_coverage(self):
        dag, platform = example(["CPU"] * 4, [1] * 4, [(0, 1, 1), (1, 2, 1)],
                                Platform([Executor(0, "CPU", 1), Executor(1, "CPU", 1)]))
        instance = build_instance(dag, platform)
        self.assertEqual(set(instance.unrelated_pairs), {(0, 3), (1, 3), (2, 3)})
        self.assertEqual(len(instance.directed_order_pairs), 6)
        for same in (False, True):
            model = build_pyomo_model(instance)
            for j in instance.tasks:
                assigned = 1 if j == 1 and not same else 0
                for i in instance.executors:
                    model.X[j, i].fix(int(i == assigned))
            _solve_model(model, MilpSolverConfig(time_limit=10, mip_gap=0))
            self.assertAlmostEqual(pyo.value(model.Z[0, 1]), int(same))
            self.assertAlmostEqual(pyo.value(model.K[0, 1, 0]), int(same))

    def test_theta_zero_enforces_order_and_distinct_executors_can_overlap(self):
        dag, platform = example(["CPU", "CPU"], [1, 1], (),
                                Platform([Executor(0, "CPU", 1), Executor(1, "CPU", 1)]))
        for same in (True, False):
            model = build_pyomo_model(build_instance(dag, platform))
            for j in (0, 1):
                for i in (0, 1):
                    model.X[j, i].fix(int(i == (0 if same else j)))
            model.theta[0, 1].fix(0 if same else 1)
            model.theta[1, 0].fix(1)
            _solve_model(model, MilpSolverConfig(time_limit=10, mip_gap=0))
            self.assertAlmostEqual(pyo.value(model.C_max), 2 if same else 1)
            if same:
                self.assertGreaterEqual(pyo.value(model.R[1]) + 1e-6, pyo.value(model.F[0]))

    def test_zero_length_event_cannot_be_inside_an_occupied_interval(self):
        dag, platform = example(["CPU", "CPU"], [3, 0])
        model = build_pyomo_model(build_instance(dag, platform))
        model.S[0].fix(0)
        model.S[1].fix(1)
        results = _solve_model(model, MilpSolverConfig(time_limit=10, mip_gap=0))
        self.assertEqual(results.solver.termination_condition, TerminationCondition.infeasible)
        self.assertIsNone(pyo.value(model.C_max, exception=False))

    def test_horizon_uses_only_compatible_durations_and_covers_communication(self):
        dag, platform = fan_in()
        platform.executors.append(Executor(9, "OTHER", 0.000001))
        instance = build_instance(dag, platform)
        self.assertEqual(instance.horizon, 5)
        self.assertTrue(all(instance.processing_time[j, 9] == 0 for j in instance.tasks))
        dag, platform = example(["CPU"], [0])
        self.assertEqual(build_instance(dag, platform).horizon, 1)
        dag, platform = example(["CPU"], [-1])
        with self.assertRaises(ValueError):
            build_instance(dag, platform)


class SolverExtractionTests(unittest.TestCase):
    def setUp(self):
        self.dag, self.platform = example(["CPU"], [2])

    def solve_fake(self, starts, assignments, objective, bound=1.0):
        def fill(model, config):
            if objective is not None:
                model.C_max.set_value(objective)
            for task, value in starts.items():
                model.S[task].set_value(value)
            for key, value in assignments.items():
                model.X[key].set_value(value, skip_validation=True)
            return fake_results(bound)
        with patch("dag_scheduling.milp.solve._solve_model", side_effect=fill):
            return solve_milp(self.dag, self.platform)

    def test_complete_valid_time_limited_incumbent_and_slack_objective(self):
        self.platform.executors.append(Executor(1, "CPU", .5))
        result = self.solve_fake({0: 0}, {(0, 0): 1, (0, 1): 0}, 3)
        self.assertTrue(result.has_solution)
        self.assertEqual(result.makespan, 2)
        self.assertEqual(result.solver_objective, 3)
        self.assertAlmostEqual(result.mip_gap, 2 / 3)
        self.assertEqual(result.termination_condition, "maxTimeLimit")

    def test_partial_or_fractional_assignments_are_not_solutions(self):
        for starts, assignment, objective in (({}, {}, 2), ({0: 0}, {}, 2),
                                               ({0: 0}, {(0, 0): .6}, 2), ({}, {}, None),
                                               ({0: 0}, {(0, 0): 1}, 1)):
            result = self.solve_fake(starts, assignment, objective)
            self.assertFalse(result.has_solution)
            self.assertIsNone(result.makespan)
            self.assertEqual(result.assignment, {})
            self.assertTrue(result.validation_errors)

    def test_missing_nonfinite_or_inconsistent_bound_cannot_certify_gap(self):
        for bound in (None, -math.inf, math.inf, math.nan, 3):
            with self.subTest(bound=bound):
                result = self.solve_fake({0: 0}, {(0, 0): 1}, 2, bound)
                self.assertTrue(result.has_solution)
                self.assertIsNone(result.mip_gap)
                if bound != 3:
                    self.assertIsNone(result.best_bound)

    def test_time_limit_is_passed_to_appsi_and_no_incumbent_loading_is_safe(self):
        solver = MagicMock()
        solver.available.return_value = True
        solver.solve.return_value = fake_results()
        model = build_pyomo_model(build_instance(self.dag, self.platform))
        with patch("dag_scheduling.milp.solve.SolverFactory", return_value=solver):
            _solve_model(model, MilpSolverConfig(time_limit=7, mip_gap=.03))
        self.assertEqual(solver.solve.call_args.kwargs["timelimit"], 7)
        self.assertFalse(solver.solve.call_args.kwargs["load_solutions"])
        self.assertEqual(solver.config.mip_gap, .03)

    def test_real_zero_time_limit_returns_a_result_without_loading_failure(self):
        dag, platform = fan_in()
        result = solve_milp(dag, platform, MilpSolverConfig(time_limit=0, mip_gap=0))
        self.assertIn(result.termination_condition, ("maxTimeLimit", "optimal"))
        if result.has_solution:
            self.assertTrue(validate_schedule(dag, platform, result.assignment, result.start_times).valid)
        else:
            self.assertIsNone(result.makespan)


if __name__ == "__main__":
    unittest.main()
