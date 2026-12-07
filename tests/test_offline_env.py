import unittest

import numpy as np

from dag_scheduling.core.dag import SchedulingDAG
from dag_scheduling.core.metrics import NO_OP_ACTION, N_METRICS, compute_metrics, normalise
from dag_scheduling.core.platform import make_workspace
from dag_scheduling.env.offline_env import K, OfflineSchedulingEnv


def make_small_typed_dag() -> SchedulingDAG:
    dag = SchedulingDAG()
    dag.add_task(1, compute_cost=10.0, alpha=0.1, node_type="CPU")
    dag.add_task(2, compute_cost=10.0, alpha=0.1, node_type="GPU")
    dag.add_task(3, compute_cost=10.0, alpha=0.1, node_type="GPU")
    dag.add_dependency(1, 3, comm_cost=5.0)
    dag.add_dependency(2, 3, comm_cost=5.0)
    return dag


class OfflineEnvTests(unittest.TestCase):
    def test_topological_order_breaks_initial_ties_at_observation_cutoff(self):
        dag = SchedulingDAG()
        for task_id in range(1, K + 2):
            dag.add_task(task_id, compute_cost=float(task_id), alpha=0.1, node_type="CPU")
        platform = make_workspace(1)
        env = OfflineSchedulingEnv({"dag": dag, "platform": platform})
        metrics = normalise(compute_metrics(dag, platform)).astype(np.float32)
        order = list(dag.topological_order())

        obs, _ = env.reset()
        np.testing.assert_array_equal(obs["cpu"].reshape(K, N_METRICS), metrics[order[:K]])

        # Rule 0 ranks by successor weight. All tasks are leaves, so the first
        # queued task is placed and the previously hidden task enters the view.
        obs, *_ = env.step({"cpu": 0})
        np.testing.assert_array_equal(obs["cpu"].reshape(K, N_METRICS), metrics[order[1:]])

    def test_round_admissions_follow_waiting_tasks_in_encounter_order(self):
        dag = SchedulingDAG()
        for task_id in range(1, 9):
            dag.add_task(task_id, compute_cost=float(task_id), alpha=0.1, node_type="IO")
        dag.add_task(9, compute_cost=9.0, alpha=0.1, node_type="CPU")
        dag.add_task(10, compute_cost=10.0, alpha=0.1, node_type="GPU")
        for parent, child in [(9, 4), (10, 5), (9, 6), (10, 6), (9, 7), (10, 8)]:
            dag.add_dependency(parent, child, comm_cost=1.0)
        platform = make_workspace(1)
        env = OfflineSchedulingEnv({"dag": dag, "platform": platform})
        metrics = normalise(compute_metrics(dag, platform)).astype(np.float32)
        order = list(dag.topological_order())
        waiting = [t for t in order if dag.node_type(t) == "IO" and dag.in_degree(t) == 0]
        released = [dag.idx_from_id(t) for t in (7, 4, 8, 6, 5)]

        env.reset()
        env.step({"cpu": 0, "gpu": 0, "io": NO_OP_ACTION})
        obs, *_ = env.step({"io": 0})

        # Both parents' successors, including their common child, join behind
        # the waiting IO tasks as one batch. IO then places its first tied task.
        expected = waiting[1:] + released
        rows = obs["io"].reshape(K, N_METRICS)
        np.testing.assert_array_equal(rows[:len(expected)], metrics[expected])
        np.testing.assert_array_equal(rows[len(expected):], -1)

    def test_step_returns_only_active_agents_in_next_observation(self):
        env = OfflineSchedulingEnv(
            {"dag": make_small_typed_dag(), "platform": make_workspace(1)}
        )
        obs, _ = env.reset()
        self.assertEqual(sorted(obs), ["cpu", "gpu"])

        next_obs, reward, terminated, truncated, _ = env.step({"cpu": 0, "gpu": 0})

        self.assertTrue(terminated["cpu"])
        self.assertFalse(terminated["gpu"])
        self.assertFalse(terminated["__all__"])
        self.assertEqual(env.agents, ["gpu"])
        self.assertEqual(sorted(next_obs), ["gpu"])
        self.assertIn("gpu", reward)
        self.assertIn("gpu", truncated)


if __name__ == "__main__":
    unittest.main()
