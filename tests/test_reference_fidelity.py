import unittest

from dag_scheduling.baselines.heuristics import _schedule_greedy
from dag_scheduling.core.dag import SchedulingDAG
from dag_scheduling.core.platform import Executor, Platform
from dag_scheduling.protocol import (
    FULL_TOPOLOGIES,
    MARL_TOPOLOGIES,
    TEST_PER_CLASS, MARL_TEST_PER_CLASS,
    TRAIN_PER_CLASS,
)


class ReferenceFidelityTests(unittest.TestCase):
    def test_marl_and_shared_cohorts_have_distinct_membership(self):
        self.assertEqual(len(MARL_TOPOLOGIES), 24)
        self.assertEqual(len(FULL_TOPOLOGIES), 48)
        self.assertEqual(len(MARL_TOPOLOGIES) * TRAIN_PER_CLASS, 72)
        self.assertEqual(len(MARL_TOPOLOGIES) * MARL_TEST_PER_CLASS, 480)
        self.assertEqual({t.fat for t in MARL_TOPOLOGIES}, {0.5})
        self.assertEqual(len(FULL_TOPOLOGIES) * TEST_PER_CLASS, 480)

    def test_insertion_placement_fills_idle_gap_before_later_task(self):
        dag = SchedulingDAG()
        dag.add_task(1, 10_000_000_000.0, 0.1, "GPU")
        dag.add_task(2, 1_000_000_000.0, 0.1, "CPU")
        dag.add_task(3, 5_000_000_000.0, 0.1, "CPU")
        dag.add_dependency(1, 2, 0.0)
        platform = Platform(
            [
                Executor(id=1, executor_type="GPU", gflops=1.0),
                Executor(id=2, executor_type="CPU", gflops=1.0),
            ]
        )

        priority = {
            dag.idx_from_id(1): 3.0,
            dag.idx_from_id(2): 2.0,
            dag.idx_from_id(3): 1.0,
        }

        standard = _schedule_greedy(dag, platform, priority)
        insertion = _schedule_greedy(dag, platform, priority, insertion=True)

        self.assertAlmostEqual(standard, 16.0, places=6)
        self.assertAlmostEqual(insertion, 11.0, places=6)


if __name__ == "__main__":
    unittest.main()
