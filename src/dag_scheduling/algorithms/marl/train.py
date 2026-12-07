"""Independent type policies trained by PPO on four complete DAG episodes/update."""
from __future__ import annotations
import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from ray.rllib.algorithms.ppo import PPO, PPOConfig
from ray.rllib.algorithms.ppo.torch.ppo_torch_learner import PPOTorchLearner
from ray.rllib.core.columns import Columns
from ray.rllib.evaluation.postprocessing import Postprocessing

from dag_scheduling.env.offline_env import OfflineSchedulingEnv, AGENT_IDS
from dag_scheduling.core.metrics import FEATURE_CONVENTION
from dag_scheduling.data.frozen import load_corpus, validate_pair, pair_identity
from dag_scheduling.protocol import TRAIN_PER_CLASS, make_marl_training_corpus

N_TRAIN_PER_CLASS = TRAIN_PER_CLASS


def make_corpus(n, ws, n_per_class, seed_offset=0):
    return make_marl_training_corpus(n, ws, n_per_class, seed_offset)


class CorpusEnv(OfflineSchedulingEnv):
    def __init__(self, env_config=None):
        super().__init__(env_config)
        self._corpus = (env_config or {}).get("corpus", [])
        self._rng = random.Random((env_config or {}).get("seed", 0))

    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self._rng.seed(seed)
        if self._corpus:
            dag, platform = self._rng.choice(self._corpus)
            options = {"dag": dag, "platform": platform}
        return super().reset(seed=seed, options=options)


class TypePPOLearner(PPOTorchLearner):
    def compute_loss_for_module(self, *, module_id, config, batch, fwd_out):
        # Positive scaling commutes with the clipped surrogate minimum.
        scaled = dict(batch)
        scaled[Postprocessing.ADVANTAGES] = 2.0 * batch[Postprocessing.ADVANTAGES]
        return super().compute_loss_for_module(module_id=module_id, config=config,
                                              batch=scaled, fwd_out=fwd_out)


class FourEpisodePPO(PPO):
    def training_step(self):
        episodes = self.env_runner.sample(num_episodes=4, explore=True)
        if len(episodes) != 4 or any(not ep.is_done for ep in episodes):
            raise RuntimeError("PPO update requires exactly four complete episodes")
        self.last_episode_lengths = [len(ep) for ep in episodes]
        self.last_episode_returns = [float(ep.get_return()) for ep in episodes]
        self.metrics.aggregate([self.env_runner.get_metrics()], key="env_runners")
        result = self.learner_group.update(episodes=episodes, num_epochs=1,
                                          minibatch_size=None, shuffle_batch_per_epoch=False)
        self.metrics.aggregate(result, key="learners")
        self.env_runner_group.sync_weights(from_worker_or_learner_group=self.learner_group,
                                           policies=set(AGENT_IDS), inference_only=True)


def build_config(ws, n, iters=350_000, num_gpus=0, corpus=None, seed=0):
    corpus = make_corpus(n, ws, N_TRAIN_PER_CLASS) if corpus is None else corpus
    for dag, platform in corpus:
        validate_pair(dag, platform, n=n, all_types=True)
    return (PPOConfig(algo_class=FourEpisodePPO)
        .environment(CorpusEnv, env_config={"corpus": corpus, "seed": seed},
                     disable_env_checking=True)
        .multi_agent(policies=set(AGENT_IDS),
                     policy_mapping_fn=lambda agent_id, *args, **kw: agent_id,
                     policies_to_train=AGENT_IDS)
        .rl_module(model_config={"fcnet_hiddens": [128, 64, 32], "fcnet_activation": "relu"})
        .learners(num_learners=0, num_gpus_per_learner=num_gpus, learner_class=TypePPOLearner)
        .training(gamma=1.0, lr=2e-5, num_epochs=1, clip_param=0.2,
                  vf_loss_coeff=1.0, entropy_coeff=0.01, use_kl_loss=False,
                  vf_clip_param=float("inf"), train_batch_size_per_learner=4, minibatch_size=4)
        .framework("torch")
        .env_runners(num_env_runners=0, num_envs_per_env_runner=1, batch_mode="complete_episodes")
        .debugging(seed=seed))


def train(ws=1, n=30, iters=350_000, out="results/marl", num_gpus=None,
          log_interval=1000, corpus=None, seed=0):
    corpus = make_corpus(n, ws, N_TRAIN_PER_CLASS) if corpus is None else corpus
    algo = build_config(ws, n, iters, num_gpus or 0, corpus, seed).build_algo()
    history = []
    try:
        for iteration in range(iters):
            algo.train()
            row = {"iteration": iteration + 1, "episodes": 4,
                   "sweeps": algo.last_episode_lengths, "returns": algo.last_episode_returns}
            history.append(row)
            if (iteration + 1) % log_interval == 0:
                print(json.dumps(row))
        path = algo.save_to_path(str(Path(out).resolve()))
        meta = {"workspace": ws, "n": n, "iterations": iters, "seed": seed,
                "feature_convention": FEATURE_CONVENTION, "policies": AGENT_IDS,
                "training_inputs": [pair_identity(d, p) for d, p in corpus], "history": history}
        Path(out, "run.json").write_text(json.dumps(meta, indent=2) + "\n")
        return path
    finally:
        algo.stop()


def load_checkpoint(path, ws=None, n=None):
    from ray.rllib.core.rl_module.multi_rl_module import MultiRLModule
    path = Path(path).resolve()
    meta = json.loads((path / "run.json").read_text())
    if meta["feature_convention"] != FEATURE_CONVENTION:
        raise ValueError("Checkpoint feature convention mismatch")
    if (ws is not None and meta["workspace"] != ws) or (n is not None and meta["n"] != n):
        raise ValueError("Checkpoint cell mismatch")
    modules = MultiRLModule.from_checkpoint(path / "learner_group" / "learner" / "rl_module")
    if set(modules.keys()) != set(AGENT_IDS):
        raise ValueError("Checkpoint requires three independent type policies")
    return modules


def marl_schedule(dag, platform, modules):
    env = OfflineSchedulingEnv({"dag": dag, "platform": platform})
    obs, _ = env.reset()
    while obs:
        actions = {}
        for agent, values in obs.items():
            with torch.no_grad():
                out = modules[agent].forward_inference({Columns.OBS: torch.tensor(values[None])})
                if Columns.ACTIONS in out:
                    action = out[Columns.ACTIONS]
                else:
                    action = out[Columns.ACTION_DIST_INPUTS].argmax(dim=-1)
                actions[agent] = int(action.item())
        obs, _, term, _, _ = env.step(actions)
        if term["__all__"]:
            break
    return env._state.makespan


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--ws", type=int, default=1)
    parser.add_argument("--n", type=int, default=30)
    parser.add_argument("--iters", type=int, default=350_000)
    parser.add_argument("--out", default="results/marl")
    parser.add_argument("--gpus", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--log_every", type=int, default=1000)
    parser.add_argument("--corpus")
    args = parser.parse_args()
    corpus = load_corpus(args.corpus, family="marl", split="train", workspace=args.ws, n=args.n) if args.corpus else None
    train(args.ws, args.n, args.iters, args.out, args.gpus, args.log_every, corpus, args.seed)
