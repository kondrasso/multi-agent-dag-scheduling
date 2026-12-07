import unittest
from unittest.mock import patch

import numpy as np

from dag_scheduling.algorithms.mcts import search, train
from dag_scheduling.algorithms.nn.model import CHROMOSOME_LEN
from dag_scheduling.core.dag import SchedulingDAG
from dag_scheduling.core.platform import Executor, Platform
from dag_scheduling.core.simulator import ScheduleState
from dag_scheduling.evaluation import benchmark
from dag_scheduling.protocol import MCTS_DISPLAY_NAME


def competing_tasks():
    dag = SchedulingDAG()
    dag.add_task(1, 1e9, 0.1, "CPU")
    dag.add_task(2, 4e9, 0.1, "CPU")
    dag.add_task(3, 10e9, 0.1, "GPU")
    dag.add_dependency(1, 3, 0.0)
    platform = Platform([Executor(1, "CPU", 1.0), Executor(2, "GPU", 1.0)])
    return dag, platform


class MCTSTests(unittest.TestCase):
    def test_default_budget_is_shared_by_candidates_and_resets_at_each_decision(self):
        dag = SchedulingDAG()
        for task in (1, 2, 3):
            dag.add_task(task, 1e9, 0.1, "CPU")
        state = ScheduleState(dag, Platform([Executor(1, "CPU", 1.0)]))
        metrics = np.zeros((len(dag), 13), dtype=np.float32)
        weights = np.zeros(CHROMOSOME_LEN, dtype=np.float32)

        for expected_rollouts in (100, 100, 0):
            with patch.object(search, "_simulate", wraps=search._simulate) as simulate:
                task = search.mcts_select(state, sorted(state.ready), metrics, weights)
            self.assertEqual(simulate.call_count, expected_rollouts)
            state.schedule_task(task)
        self.assertTrue(state.is_done())

    def test_rollout_budget_accepts_one_and_rejects_out_of_range_counts(self):
        dag, platform = competing_tasks()
        state = ScheduleState(dag, platform)
        ready = sorted(state.ready)
        metrics = np.zeros((len(dag), 13), dtype=np.float32)
        weights = np.zeros(CHROMOSOME_LEN, dtype=np.float32)

        with patch.object(search, "_simulate", wraps=search._simulate) as simulate:
            search.mcts_select(state, ready, metrics, weights, n_iter=1)
            self.assertEqual(simulate.call_count, 1)
            search.mcts_select(state, ready, metrics, weights, k=1)
            self.assertEqual(simulate.call_count, 101)

        for budget in (0, 101):
            with self.subTest(budget=budget), self.assertRaises(ValueError):
                search.mcts_select(state, ready, metrics, weights, n_iter=budget)

    def test_final_task_has_lowest_mean_simulated_makespan(self):
        dag = SchedulingDAG()
        for task in (1, 2, 3):
            dag.add_task(task, 1e9, 0.1, "CPU")
        state = ScheduleState(dag, Platform([Executor(1, "CPU", 1.0)]))
        a, b, c = sorted(state.ready)
        metrics = np.zeros((len(dag), 13), dtype=np.float32)
        weights = np.zeros(CHROMOSOME_LEN, dtype=np.float32)

        # A has the most visits and the shortest single rollout, C the smallest total.
        # B has the lowest mean makespan: (29 + 35) / 2 = 32 versus 35.25 and 40.
        rewards = [-30, -29, -40, -35, -26, -26, -59]
        with patch.object(search, "_simulate", side_effect=rewards) as simulate:
            selected = search.mcts_select(
                state, [a, b, c], metrics, weights, n_iter=len(rewards), max_tree_depth=1,
            )
        self.assertEqual([call.args[0].task_idx for call in simulate.call_args_list],
                         [a, b, c, b, a, a, a])
        self.assertEqual(selected, b)

    def test_neural_ranking_applies_again_after_a_task_unlocks_a_successor(self):
        dag, platform = competing_tasks()
        a, b, c = (dag.idx_from_id(i) for i in (1, 2, 3))
        state = ScheduleState(dag, platform)
        metrics = np.zeros((len(dag), 13), dtype=np.float32)
        metrics[[a, b, c], 0] = [0.7, 0.2, 1.0]
        weights = np.zeros(CHROMOSOME_LEN, dtype=np.float32)
        # Pass feature 0 through the first neuron of each layer.
        weights[[0, 54, 82, 92]] = 1.0

        with patch.object(search, "_simulate", wraps=search._simulate) as simulate:
            search.mcts_select(
                state, [b, a], metrics, weights, n_iter=3,
                max_tree_depth=2, rng=np.random.default_rng(1),
            )
        nodes = [call.args[0] for call in simulate.call_args_list]
        self.assertEqual([node.task_idx for node in nodes], [a, b, c])
        self.assertIs(nodes[2].parent, nodes[0])
        self.assertEqual(nodes[0].state.ready, {b, c})

    def test_default_candidate_cap_keeps_the_five_highest_ranked_ready_tasks(self):
        dag = SchedulingDAG()
        for task in range(1, 7):
            dag.add_task(task, 1e9, 0.1, "CPU")
        state = ScheduleState(dag, Platform([Executor(1, "CPU", 1.0)]))
        ready = sorted(state.ready)
        metrics = np.zeros((len(dag), 13), dtype=np.float32)
        metrics[ready, 0] = [0.5, 0.1, 0.2, 0.3, 0.4, 0.6]
        weights = np.zeros(CHROMOSOME_LEN, dtype=np.float32)
        weights[[0, 54, 82, 92]] = 1.0  # Rank by feature 0.

        with patch.object(search, "_simulate", wraps=search._simulate) as simulate:
            search.mcts_select(state, ready, metrics, weights, n_iter=6, max_tree_depth=1)
        explored = {call.args[0].task_idx for call in simulate.call_args_list}
        self.assertEqual(explored, set(ready) - {ready[1]})

    def test_random_rollout_finishes_on_a_copy_and_replays_from_seed(self):
        dag, platform = competing_tasks()
        state = ScheduleState(dag, platform)
        node = search._Node(state, parent=None, task_idx=None, candidates=list(state.ready))

        def rollouts(seed):
            rng = np.random.default_rng(seed)
            return [search._simulate(node, rng) for _ in range(16)]

        values = rollouts(42)
        # The GPU finishes at 11 if its predecessor starts first, otherwise at 15.
        self.assertEqual(set(values), {-11.0, -15.0})
        self.assertEqual(rollouts(42), values)
        self.assertFalse(state.scheduled)
        self.assertEqual(state.ready, set(dag.entry_nodes()))

    def test_depth_limits_tree_expansion_while_the_budget_counts_rollouts(self):
        dag = SchedulingDAG()
        for task in range(1, 37):
            dag.add_task(task, 1e9, 0.1, "CPU")
        dag.add_dependency(1, 3, 0.0)
        for task in range(2, 36):
            dag.add_dependency(task, task + 1, 0.0)
        platform = Platform([Executor(1, "CPU", 1.0)])
        state = ScheduleState(dag, platform)
        metrics = np.zeros((len(dag), 13), dtype=np.float32)
        weights = np.zeros(CHROMOSOME_LEN, dtype=np.float32)

        for depth in (2, 30):
            with self.subTest(depth=depth), patch.object(
                search, "_simulate", wraps=search._simulate
            ) as simulate:
                search.mcts_select(
                    state, sorted(state.ready), metrics, weights, n_iter=68,
                    max_tree_depth=depth, rng=np.random.default_rng(1),
                )
                nodes = [call.args[0] for call in simulate.call_args_list]
                self.assertEqual(len(nodes), 68)
                self.assertEqual(max(len(node.state.scheduled) for node in nodes), depth)
                root = nodes[0]
                while root.parent is not None:
                    root = root.parent
                self.assertEqual(root.N, 68)
                self.assertEqual(root.Q, -36.0 * 68)
                self.assertFalse(state.scheduled)

    def test_training_and_benchmark_replay_the_same_search_for_each_graph(self):
        corpus = [competing_tasks(), competing_tasks()]
        weights = np.zeros(CHROMOSOME_LEN, dtype=np.float32)
        settings = dict(k=2, n_iter=3, max_tree_depth=2)
        expected = [
            train.mcts_schedule(dag, platform, weights, **settings, seed=11 + index)
            for index, (dag, platform) in enumerate(corpus)
        ]
        with patch.object(train, "mcts_schedule", wraps=train.mcts_schedule) as schedules:
            fitness = train.make_fitness_fn(corpus, **settings, seed=11)
            self.assertEqual(fitness(weights), -np.mean(expected))
            self.assertEqual(fitness(weights), -np.mean(expected))
            training_settings = [call.kwargs for call in schedules.call_args_list]

        with patch.object(benchmark, "make_test_corpus", return_value=corpus), patch.object(
            benchmark, "mcts_schedule", wraps=benchmark.mcts_schedule
        ) as schedules:
            results, _ = benchmark.evaluate_cell(
                n=3, ws=1, mcts_weights=weights, mcts_k=2, mcts_iter=3,
                mcts_max_tree_depth=2, mcts_seed=11,
            )
            np.testing.assert_array_equal(results[MCTS_DISPLAY_NAME], expected)
            benchmark_settings = [call.kwargs for call in schedules.call_args_list]

        for run in (training_settings[:2], training_settings[2:], benchmark_settings):
            self.assertEqual([kwargs["seed"] for kwargs in run], [11, 12])
            for kwargs in run:
                for name, value in settings.items():
                    self.assertEqual(kwargs[name], value)
