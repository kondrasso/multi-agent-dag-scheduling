"""Small distinguishing examples for aggregate input and receiver occupancy."""
import unittest

import numpy as np

from dag_scheduling.algorithms.mcts.search import _Node, _simulate
from dag_scheduling.algorithms.mcts.train import mcts_schedule
from dag_scheduling.algorithms.nn.model import CHROMOSOME_LEN
from dag_scheduling.algorithms.nn.train import nn_schedule
from dag_scheduling.baselines.heuristics import (
    _Interval, _commit_with_interval, _find_insertion_slot, run_all,
)
from dag_scheduling.core.dag import SchedulingDAG
from dag_scheduling.core.eft import comm_time, input_timing, place_on_executor
from dag_scheduling.core.platform import BANDWIDTH, Executor, Platform
from dag_scheduling.core.simulator import ScheduleState
from dag_scheduling.core.validation import validate_schedule
from dag_scheduling.env.offline_env import OfflineSchedulingEnv


def example(types, durations, edges=(), platform=None):
    dag = SchedulingDAG()
    for idx, (kind, duration) in enumerate(zip(types, durations, strict=True)):
        dag.add_task(idx, duration * 1e9, 0.1, kind)
    for src, dst, delay in edges:
        dag.add_dependency(src, dst, delay * BANDWIDTH)
    if platform is None:
        platform = Platform([Executor(i, kind, 1.0) for i, kind in enumerate(dict.fromkeys(types))])
    return dag, platform


def fan_in():
    return example(["GPU", "IO", "CPU"], [1, 1, 1], [(0, 2, 1), (1, 2, 1)])


class CorrectedTimingTests(unittest.TestCase):
    def test_fan_in_sums_inputs_and_waits_for_receiver(self):
        dag, platform = fan_in()
        state = ScheduleState(dag, platform)
        state.schedule_task(0)
        state.schedule_task(1)
        self.assertEqual(input_timing(2, 2, dag, state.aft, state.assigned), (1, 2))
        self.assertEqual(state.eft_place(2), (2, 3, 4))
        state.executor_available[2] = 5
        self.assertEqual(state.eft_place(2), (2, 7, 8))

    def test_late_local_predecessor_blocks_reception(self):
        dag, platform = example(["CPU", "GPU", "CPU"], [4, 1, 1], [(0, 2, 9), (1, 2, 1)])
        state = ScheduleState(dag, platform)
        state.schedule_task(0)
        state.schedule_task(1)
        self.assertEqual(input_timing(2, 0, dag, state.aft, state.assigned), (4, 1))
        self.assertEqual(state.schedule_task(2), (0, 5, 6))
        self.assertTrue(validate_schedule(dag, platform, state.assigned, state.start_times, 6).valid)

    def test_entry_tasks_ties_and_unready_rejection(self):
        dag, platform = example(["CPU", "CPU"], [1, 1], [(0, 1, 5)],
                                Platform([Executor(7, "CPU", 1), Executor(3, "CPU", 1)]))
        state = ScheduleState(dag, platform)
        with self.assertRaisesRegex(ValueError, "unscheduled predecessor"):
            state.schedule_task(1)
        self.assertEqual(state.schedule_task(0), (7, 0, 1))
        self.assertEqual(state.schedule_task(1), (7, 1, 2))
        with self.assertRaises(ValueError):
            place_on_executor(0, 4, dag, Platform([Executor(4, "GPU", 1)]), {}, {}, {})

    def test_insertion_reserves_input_time_and_preserves_tail(self):
        dag, platform = example(["GPU", "IO", "CPU", "CPU", "CPU"],
                                [1, 1, 1, 3, 1], [(0, 2, 1), (1, 2, 1)])
        state = ScheduleState(dag, platform)
        state.schedule_task(0)
        state.schedule_task(1)
        intervals = {}
        _commit_with_interval(state, intervals, 4, 2, 5, 6)
        _commit_with_interval(state, intervals, 3, 2, 0, 3)
        self.assertEqual(state.executor_available[2], 6)
        # One second of compute fits [3,5), but reception plus compute needs three.
        self.assertEqual(_find_insertion_slot(dag, platform, 2, 2, state, intervals), (8, 9))
        _commit_with_interval(state, intervals, 2, 2, 8, 9)
        self.assertEqual(intervals[2][-1], _Interval(6, 9))
        self.assertTrue(validate_schedule(dag, platform, state.assigned, state.start_times, 9).valid)

    def test_existing_reception_is_not_an_insertion_gap(self):
        dag, platform = example(["GPU", "CPU", "CPU"], [1, 1, 3], [(0, 1, 4)])
        state = ScheduleState(dag, platform)
        state.schedule_task(0)
        intervals = {}
        _commit_with_interval(state, intervals, 1, 1, 5, 6)
        self.assertEqual(intervals[1], [_Interval(1, 6)])
        self.assertEqual(_find_insertion_slot(dag, platform, 2, 1, state, intervals), (6, 9))

    def test_copy_keeps_independent_start_records(self):
        dag, platform = fan_in()
        state = ScheduleState(dag, platform)
        state.schedule_task(0)
        copied = state.shallow_copy()
        self.assertEqual(copied.start_times, state.start_times)
        copied.start_times[0] = 99
        copied.schedule_task(1)
        self.assertEqual(state.start_times, {0: 0})
        self.assertNotIn(1, state.aft)

    def test_all_baselines_and_inference_paths_use_corrected_rule(self):
        dag, platform = fan_in()
        baseline_results = run_all(dag, platform)
        self.assertEqual(baseline_results, {name: 4 for name in baseline_results})
        weights = np.zeros(CHROMOSOME_LEN, dtype=np.float32)
        self.assertEqual(nn_schedule(dag, platform, weights), 4)
        self.assertEqual(mcts_schedule(dag, platform, weights, k=2, n_iter=2, h=1), 4)
        state = ScheduleState(dag, platform)
        node = _Node(state, None, None, list(state.ready))
        self.assertEqual(_simulate(node, np.random.default_rng(7)), -4)
        self.assertEqual(state.start_times, {})

    def test_marl_environment_uses_corrected_rule_without_training(self):
        dag, platform = fan_in()
        env = OfflineSchedulingEnv({"dag": dag, "platform": platform})
        observations, _ = env.reset()
        done = False
        for _ in range(3):
            observations, _, terminated, _, _ = env.step({agent: 0 for agent in observations})
            done = terminated["__all__"]
            if done:
                break
        self.assertTrue(done)
        self.assertEqual(env._state.makespan, 4)
        self.assertTrue(validate_schedule(dag, platform, env._state.assigned, env._state.start_times).valid)

    def test_invalid_numeric_inputs_fail_explicitly(self):
        for value in (-1, float("nan"), float("inf")):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    comm_time(value)
                with self.assertRaises(ValueError):
                    Executor(0, "CPU", 1).processing_time(value)
        with self.assertRaises(ValueError):
            Executor(0, "CPU", 0).processing_time(1)


class ScheduleValidationTests(unittest.TestCase):
    def test_communication_overlap_rejected_even_when_compute_does_not_overlap(self):
        dag, platform = example(["GPU", "CPU", "CPU"], [1, 1, 3], [(0, 1, 4)])
        checked = validate_schedule(dag, platform, {0: 0, 1: 1, 2: 1}, {0: 0, 1: 5, 2: 2})
        self.assertFalse(checked.valid)
        self.assertTrue(any("occupancy overlaps" in error for error in checked.errors))

    def test_precedence_checks_reception_including_local_predecessors(self):
        dag, platform = example(["CPU", "GPU", "CPU"], [4, 1, 1], [(0, 2, 9), (1, 2, 1)])
        checked = validate_schedule(dag, platform, {0: 0, 1: 1, 2: 0}, {0: 0, 1: 0, 2: 4})
        self.assertFalse(checked.valid)  # computation starts at F_local, but reception started earlier

    def test_zero_length_events_require_order_and_exact_adjacency_is_allowed(self):
        dag, platform = example(["CPU", "CPU"], [3, 0])
        for start, valid in ((0, True), (3, True), (1, False)):
            with self.subTest(start=start):
                self.assertEqual(validate_schedule(dag, platform, {0: 0, 1: 0}, {0: 0, 1: start}).valid, valid)
        dag, platform = example(["CPU", "CPU"], [3, 2])
        self.assertTrue(validate_schedule(dag, platform, {0: 0, 1: 0}, {0: 0, 1: 3}, 5).valid)
        self.assertFalse(validate_schedule(dag, platform, {0: 0, 1: 0}, {0: 0, 1: 3}, 4).valid)

    def test_different_executors_can_overlap_but_partial_or_invalid_schedules_fail(self):
        dag, platform = example(["CPU", "GPU"], [3, 2])
        self.assertTrue(validate_schedule(dag, platform, {0: 0, 1: 1}, {0: 0, 1: 0}, 3).valid)
        for assignments, starts in (({0: 0}, {0: 0}), ({0: 0, 1: 0}, {0: 0, 1: 0}),
                                    ({0: 0, 1: 1}, {0: float("nan"), 1: 0})):
            self.assertFalse(validate_schedule(dag, platform, assignments, starts).valid)


if __name__ == "__main__":
    unittest.main()
