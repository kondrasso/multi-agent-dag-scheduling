# MARL-HDS schedule construction cost

With fixed loaded policies, one sweep processes CPU, GPU and IO actions in order. New ready tasks enter the queues after the sweep. If no action places a task, the first nonempty type queue places one task using its stored rule. Every nonterminal sweep therefore places at least one task, so the number of sweeps is at most the number of real tasks $v$.

The 13 static features are computed once. Per-column min-max scaling uses only real task rows; constant columns map to 0.5. Each observation contains the top eight tasks under the stored rule, with missing rows padded by −1. A fixed-size heap selects these eight entries in linear time in the queue length. A new rule scans the full compatible queue to select its task. [Features](../../core/metrics.py) · [Environment](../../env/offline_env.py)

Let $p$ be the executor count and $\Delta$ the maximum task degree. Charge $O(1+\Delta)$ for an adjacency or edge query, $O(1)$ for scalar arithmetic, and expected amortized $O(1)$ for dictionary/set access. Assume the task-index range has size $O(v)$ and fixed policy architecture.

- Static features, including cached WOD values for WOD2, cost $O(vp+v(1+\Delta)^2)$.
- Observation preparation, full-queue rule selection, queue maintenance and per-type termination checks cost $O(v)$ per sweep, hence $O(v^2)$ overall. Fixed-size policy inference contributes $O(v)$.
- Each placement scans compatible executors and predecessor inputs. Cached remaining-parent counters release successors once. All placements cost $O(vp(1+\Delta)^2)$ under this access model.

A conservative bound for constructing one complete schedule is therefore

$$
O\!\left(v^2+vp(1+\Delta)^2\right).
$$

This covers reset and all successful placements and fallback sweeps. PPO training, checkpoint I/O and framework logging are separate. [EFT](../../core/eft.py) · [State](../../core/simulator.py)
