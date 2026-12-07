import unittest

from dag_scheduling.baselines.heuristics import BASELINES
from dag_scheduling.core.dag import SchedulingDAG
from dag_scheduling.core.platform import Executor, Platform


class PetsTests(unittest.TestCase):
    def setUp(self):
        self.platform = Platform([
            Executor(1, "CPU", 1.0),
            Executor(2, "GPU", 1.0),
            Executor(3, "IO", 1.0),
        ])

    def test_rounded_parent_rank_creates_a_tie_broken_by_computation_time(self):
        dag = SchedulingDAG()
        dag.add_task(1, 12.5e9, 0.0, "GPU")
        dag.add_task(2, 13e9, 0.0, "IO")
        dag.add_task(3, 1.51e9, 0.0, "CPU")
        dag.add_task(4, 1.8e9, 0.0, "CPU")
        dag.add_task(5, 10e9, 0.0, "GPU")
        dag.add_dependency(1, 3, 0.0)
        dag.add_dependency(2, 4, 0.0)
        dag.add_dependency(3, 5, 0.0)

        # Both parents pass rank 13. Both children rank 15, so task 3
        # takes the CPU first and releases task 5 at time 14.01.
        self.assertAlmostEqual(BASELINES["PETS"](dag, self.platform), 24.01)

    def test_ready_successor_waits_for_the_rest_of_the_entry_level(self):
        dag = SchedulingDAG()
        dag.add_task(1, 2e9, 0.0, "CPU")
        dag.add_task(2, 1e9, 0.0, "CPU")
        dag.add_task(3, 5e9, 0.0, "CPU")
        dag.add_task(4, 10e9, 0.0, "GPU")
        dag.add_dependency(1, 3, 0.0)
        dag.add_dependency(2, 4, 0.0)

        # Entry tasks 1 and 2 finish at 2 and 3. Task 4 can start at 3.
        self.assertAlmostEqual(BASELINES["PETS"](dag, self.platform), 13.0)
