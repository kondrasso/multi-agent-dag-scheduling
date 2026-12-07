import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np

from dag_scheduling.core.metrics import compute_metrics, normalise
from dag_scheduling.core.simulator import ScheduleState
from dag_scheduling.core.platform import LARGE_SCALE_N, make_workspace, Platform, Executor
from dag_scheduling.algorithms.ga import run_ga
from dag_scheduling.algorithms.nn.train import nn_schedule
from dag_scheduling.baselines.heuristics import donf, cpop, hcpt, hps, _find_insertion_slot, _Interval
from dag_scheduling.env.offline_env import OfflineSchedulingEnv
from dag_scheduling.data.frozen import save_corpus, load_corpus, pair_identity
from dag_scheduling.evaluation.metrics import improvement, proximity
from dag_scheduling.protocol import experiment_matrix, Topology
from dag_scheduling.data.generator import generate_dot
from test_corrected_timing import example


def trace(fn, dag, platform):
    seen = []
    original = ScheduleState.commit
    def record(state, task, executor, start, finish):
        seen.append((task, executor, start, finish))
        return original(state, task, executor, start, finish)
    with patch.object(ScheduleState, 'commit', record):
        fn(dag, platform)
    return seen


class AlignmentTests(unittest.TestCase):
    def test_resume_reuses_later_workspace_and_rejects_mismatched_cohorts(self):
        from dag_scheduling.evaluation.generate_data import generate_all
        from dag_scheduling.data.frozen import corpus_path
        families = [('marl','train','marl'),('marl','test','marl'),
                    ('nn','train','shared'),('mcts','train','shared'),('nn','test','shared')]
        with tempfile.TemporaryDirectory() as d:
            for i,(method,split,family) in enumerate(families):
                dag,_=example(['CPU','GPU','IO'],[i+1,i+2,i+3])
                save_corpus(corpus_path(d,method,split,2,3),[(dag,make_workspace(2))],
                            family=family,split=split,workspace=2,n=3)
            generate_all([1,2],[3],d)
            for method,split,family in families:
                a=load_corpus(corpus_path(d,method,split,1,3))
                b=load_corpus(corpus_path(d,method,split,2,3))
                self.assertEqual(pair_identity(*a[0])['graph_id'],pair_identity(*b[0])['graph_id'])
            dag,_=example(['CPU','GPU','IO'],[99,99,99])
            save_corpus(corpus_path(d,'marl','train',1,3),[(dag,make_workspace(1))],
                        family='marl',split='train',workspace=1,n=3)
            with self.assertRaises(ValueError):generate_all([1,2],[3],d)

    def test_asymmetric_95_parameter_model_and_checkpoint_identity(self):
        from dag_scheduling.algorithms.nn.model import forward
        from dag_scheduling.algorithms.nn.checkpoint import save_metadata, load_weights
        rng=np.random.default_rng(42)
        weights=rng.normal(0,.1,95);x=rng.random((3,8))
        # Scalar neuron evaluation independently checks flattening and all biases.
        h=x.copy();offset=0
        for width in (6,4,2,1):
            incoming=h.shape[1];old=h;h=np.zeros((len(x),width))
            for row in range(len(x)):
                for j in range(width):
                    h[row,j]=sum(old[row,k]*weights[offset+k*width+j] for k in range(incoming))
                    h[row,j]+=weights[offset+incoming*width+j]
            offset+=(incoming+1)*width
            h=np.maximum(h,0) if width!=1 else 1/(1+np.exp(-h))
        np.testing.assert_allclose(forward(x,weights),h[:,0])
        pair=example(['CPU'],[2]);other=example(['CPU'],[3])
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'nn.npy';np.save(path,weights)
            save_metadata(path,method='nn',ws=1,n=1,corpus=[pair],settings={})
            np.testing.assert_array_equal(load_weights(path,method='nn',ws=1,n=1,corpus=[other]),weights)
            with self.assertRaises(ValueError):load_weights(path,method='nn',ws=1,n=1,corpus=[pair])

    def test_gurobi_reference_settings(self):
        from dag_scheduling.milp.solve import gurobi_options, MilpSolverConfig
        self.assertEqual(gurobi_options(MilpSolverConfig(solver='gurobi',threads=2)),
                         {'Seed':0,'Method':4,'TimeLimit':900.0,'MIPGap':.03,'Threads':2})

    def test_feature_scaling_real_rows_and_tiny_ranges(self):
        matrix = np.array([[999., 9.], [7., 1e-12], [7., 2e-12]])
        np.testing.assert_array_equal(normalise(matrix, [1, 2])[1:], [[.5, 0], [.5, 1]])
        dag, platform = example(['CPU','GPU','IO'],[2,3,5],[(0,1,7),(0,2,11)])
        m = compute_metrics(dag, platform)
        self.assertEqual(m[0,0],2)
        self.assertEqual(m[0,2],18)
        self.assertEqual(m[0,1],2)

    def test_gap_counts_reception_and_exact_fit(self):
        for duration, expected in ((1,(4,5)),(2,(10,12))):
            dag,p=example(['GPU','CPU'],[2,duration],[(0,1,2)])
            state=ScheduleState(dag,p);state.schedule_task(0)
            self.assertEqual(_find_insertion_slot(dag,p,1,1,state,{1:[_Interval(0,2),_Interval(5,8)]}),expected)

    def test_donf_ties_use_arrival_not_id(self):
        dag,p=example(['CPU']*3,[1]*3,[(2,0,0)])
        order=[t[0] for t in trace(donf,dag,p)]
        self.assertEqual(order,[2,1,0])

    def test_cpop_chooses_one_connected_fork(self):
        dag,p=example(['GPU','CPU','CPU','IO'],[1,2,2,1],[(0,1,0),(0,2,0),(1,3,0),(2,3,0)],
                      Platform([Executor(3,'CPU',1),Executor(2,'CPU',1),Executor(1,'GPU',1),Executor(4,'IO',1)]))
        placements={t:e for t,e,_,_ in trace(cpop,dag,p)}
        self.assertEqual(placements[1],2)
        self.assertEqual(placements[2],3)

    def test_hcpt_covers_short_terminal_branch_once(self):
        dag,p=example(['CPU']*4,[1,7,1,1],[(0,1,0),(2,3,0)])
        order=[t[0] for t in trace(hcpt,dag,p)]
        self.assertEqual(set(order),set(range(4)));self.assertEqual(len(order),4)
        self.assertLess(order.index(0),order.index(1));self.assertLess(order.index(2),order.index(3))

    def test_hps_max_links_and_levels(self):
        dag,p=example(['CPU']*5,[1]*5,[(0,2,6),(0,3,6),(1,4,10)])
        order=[t[0] for t in trace(hps,dag,p)]
        self.assertEqual(order[:2],[1,0])

    def test_nn_equal_scores_use_encounter_and_platform_order(self):
        dag,p=example(['CPU']*2,[1]*2,platform=Platform([Executor(9,'CPU',1),Executor(1,'CPU',1)]))
        order=trace(lambda d,p:nn_schedule(d,p,np.zeros(95)),dag,p)
        self.assertEqual(order[0][:2],(0,9))

    def test_ga_initial_incumbent_per_generation_boundary_and_cap(self):
        for next_value, count in ((-9990,3),(-9991,2),(-10000,2)):
            calls=iter([-10000,next_value,next_value])
            _,history=run_ga(lambda _:next(calls),1,pop_size=1,n_generations=2,stop_improvement_pct=.1)
            self.assertEqual(len(history),count)
        _,history=run_ga(lambda _:-1,1,pop_size=1,n_generations=3)
        self.assertEqual(len(history),4)

    def test_marl_round_defers_new_type_and_all_skip_falls_back(self):
        dag,p=example(['CPU','GPU','IO'],[2,5,9],[(0,1,0)])
        env=OfflineSchedulingEnv({'dag':dag,'platform':p});env.reset()
        _,r,_,_,_=env.step({'cpu':0,'gpu':0,'io':9})
        self.assertEqual(env._state.scheduled,{0});self.assertEqual(r['cpu'],-2)
        env.step({'gpu':9,'io':9});self.assertEqual(env._state.scheduled,{0,1})
        _,r,t,_,_=env.step({'io':9});self.assertTrue(t['__all__']);self.assertEqual(r['io'],-9)
        self.assertEqual(env.sweeps,3)

    def test_marl_terminal_return_is_sum_of_type_maxima(self):
        dag,p=example(['CPU','GPU','IO'],[2,5,9])
        env=OfflineSchedulingEnv({'dag':dag,'platform':p});env.reset()
        _,r,t,_,_=env.step({'cpu':0,'gpu':0,'io':0})
        self.assertEqual(sum(r.values()),-16);self.assertEqual(env._state.makespan,9)

    def test_frozen_identity_reload_tamper_and_leakage(self):
        pair=example(['CPU'],[2])
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'train.pkl'
            save_corpus(p,[pair],family='shared',split='train',workspace=1,n=1)
            restored=load_corpus(p,split='train')
            self.assertEqual(pair_identity(*pair),pair_identity(*restored[0]))
            with self.assertRaises(ValueError):
                save_corpus(Path(d)/'test.pkl',[pair],family='shared',split='test',workspace=1,n=1)
            with self.assertRaises(ValueError):load_corpus(p,split='test')
            meta=json.loads(p.with_suffix('.manifest.json').read_text());meta['n']=2
            p.with_suffix('.manifest.json').write_text(json.dumps(meta))
            with self.assertRaises(ValueError):load_corpus(p)

    def test_matrix_and_large_platforms(self):
        rows=experiment_matrix()
        self.assertEqual(sum(r['train'] for r in rows if r['family']=='mlvp'),576)
        self.assertEqual(sum(r['test'] for r in rows if r['family']=='mlvp'),1920)
        self.assertEqual(sum(r['train']+r['test'] for r in rows if r['family']=='nn-large'),78000)
        self.assertEqual(LARGE_SCALE_N[5],144)
        for ws in range(4,10):
            p=make_workspace(ws);self.assertEqual(len(p.executors),3*2**(ws-4))
            self.assertTrue(all(10<=e.gflops<=300 for e in p.executors))
            self.assertEqual(p,make_workspace(ws))

    def test_percentage_domain_and_per_instance_aggregation(self):
        self.assertEqual(improvement([100,200],[80,220]),5)
        self.assertEqual(proximity([100,100],[80,125]),102.5)
        for bad in (0,-1,float('nan'),float('inf')):
            with self.assertRaises(ValueError):proximity([1],[bad])
            with self.assertRaises(ValueError):improvement([bad],[1])
        self.assertEqual(proximity(110,100),110)

    def test_raw_backend_guard_and_nominal_not_implicitly_converted(self):
        for value in (8,.2,.8):
            with self.assertRaises(ValueError):generate_dot(ccr=value)
        for value in (.2,.8):
            with self.assertRaises(ValueError):_ = Topology(.5,.4,.8,2,value).daggen_ccr

    def test_virtual_dummy_exit_preserves_features_count_and_reward(self):
        dag,p=example(['CPU','GPU','IO'],[2,5,9])
        before=normalise(compute_metrics(dag,p),dag.indices())
        dummy=dag.dummy_exit()
        env=OfflineSchedulingEnv({'dag':dag,'platform':p});env.reset()
        _,reward,_,_,_=env.step({'cpu':0,'gpu':0,'io':0})
        self.assertEqual(len(dag),3)
        self.assertEqual(dummy.finish(env._state.aft),9)
        self.assertEqual(sum(reward.values()),-16)
        np.testing.assert_array_equal(before,normalise(compute_metrics(dag,p),dag.indices()))

    def test_mcts_cap_one_still_simulates_contested_decision(self):
        from dag_scheduling.algorithms.mcts.search import mcts_select, _simulate, _Node
        dag,p=example(['CPU','GPU'],[2,5])
        state=ScheduleState(dag,p)
        with patch('dag_scheduling.algorithms.mcts.search._simulate', wraps=_simulate) as rollout:
            mcts_select(state,list(state.ready),np.zeros((2,13)),np.zeros(95),k=1,n_iter=100)
            self.assertEqual(rollout.call_count,100)
        node=_Node(state,None,None,[]);node.Q=-20;node.N=2
        self.assertAlmostEqual(node.ucb1(10),-10+2*np.sqrt(np.log(10)/2))

    def test_marl_rule_switch_can_choose_ninth_and_fallback_keeps_rule(self):
        dag,p=example(['CPU']*9,list(range(1,10)))
        env=OfflineSchedulingEnv({'dag':dag,'platform':p});env.reset()
        env._ready_queue=list(range(9))
        env.step({'cpu':3})
        self.assertIn(8,env._state.scheduled)
        env.step({'cpu':9})
        self.assertEqual(env._state.scheduled,{8,7})

    def test_benchmark_preserves_interrupted_rows(self):
        from dag_scheduling.evaluation.benchmark import evaluate_cell
        pair=example(['CPU'],[2])
        with tempfile.TemporaryDirectory() as directory:
            path=str(Path(directory)/'rows.json')
            with patch('dag_scheduling.evaluation.benchmark.run_all',side_effect=RuntimeError('injected')):
                with self.assertRaises(RuntimeError):evaluate_cell(1,1,corpus=[pair],records_path=path)
            self.assertEqual(json.loads(Path(path).read_text())[0]['status'],'started')
            summary=json.loads(Path(path+'.summary.json').read_text())
            self.assertFalse(summary['run_complete']);self.assertEqual(summary['completed'],0)

    def test_ppo_policy_coefficient_with_controlled_learner_terms(self):
        import torch
        from types import SimpleNamespace
        from dag_scheduling.algorithms.marl.train import TypePPOLearner
        from ray.rllib.core.columns import Columns
        from ray.rllib.evaluation.postprocessing import Postprocessing
        from unittest.mock import MagicMock
        class Distribution:
            @classmethod
            def from_logits(cls, logits):return cls()
            def logp(self, actions):return torch.zeros_like(actions,dtype=torch.float32)
            def entropy(self):return torch.zeros(1)
        module=MagicMock();module.unwrapped.return_value=module
        module.get_train_action_dist_cls.return_value=Distribution
        module.get_exploration_action_dist_cls.return_value=Distribution
        learner=object.__new__(TypePPOLearner)
        learner._module={'cpu':module}
        learner.metrics=MagicMock()
        learner.entropy_coeff_schedulers_per_module={'cpu':SimpleNamespace(get_current_value=lambda:0.01)}
        config=SimpleNamespace(use_kl_loss=False,use_critic=False,clip_param=.2,vf_loss_coeff=1)
        batch={Columns.ACTION_DIST_INPUTS:torch.zeros((1,10)),Columns.ACTIONS:torch.zeros(1,dtype=torch.long),
               Columns.ACTION_LOGP:torch.zeros(1),Postprocessing.ADVANTAGES:torch.tensor([-1.]),
               Postprocessing.VALUE_TARGETS:torch.zeros(1)}
        loss=learner.compute_loss_for_module(module_id='cpu',config=config,batch=batch,
                                            fwd_out={Columns.ACTION_DIST_INPUTS:torch.zeros((1,10))})
        self.assertEqual(float(loss),2.0)


if __name__=='__main__':unittest.main()
