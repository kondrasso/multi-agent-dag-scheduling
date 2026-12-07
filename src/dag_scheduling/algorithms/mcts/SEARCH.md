# MCTS-NG schedule construction

`mcts_schedule` takes a typed DAG, a platform and trained neural weights. It builds the task order one placement at a time and assigns each selected task to a compatible executor by earliest finish time (EFT). It returns the makespan of the completed schedule. [Scheduler](train.py) · [Tree search](search.py) · [EFT placement](../../core/eft.py)

| Setting | Default | Role |
| --- | ---: | --- |
| Candidate cap $k$ (`k`) | 5 | Retain up to $k$ ready tasks at each tree node where expansion is possible. |
| Rollouts per decision $I$ (`n_iter`) | 100 | Run $I$ completed simulations in total across the retained candidates. Accepts 1–100. A sole ready task is placed directly. |
| Tree depth limit $d$ (`max_tree_depth`) | 30 | Count one edge per task placed in the tree, starting at depth zero for the current scheduling decision. |
| Rollout seed (`seed`) | 0 | Initialize one random-number generator per schedule. All its decisions and rollouts share that generator. |
| UCB1 exploration constant $C$ | $2$ | Balance estimated makespan and exploration during traversal of the tree. |

The rollout count starts afresh each time the scheduler chooses a task. The depth limit of 30 counts placements along one branch of the explicit tree. Each rollout continues from its tree node until all remaining tasks have been placed. The legacy rollout-prefix argument `h` is accepted with a deprecation warning and has no effect.

## Schedule and search

The scheduler computes the 13 static graph metrics once. For each nonconstant column it transforms a value $x$ to $(x-x_{\min})/(x_{\max}-x_{\min})$. A constant column maps to 0.5. Only real task rows participate in the column extrema. The neural scorer uses the first eight normalized features, from weighted out-degree through total outgoing edge volume. [Metric preparation](../../core/metrics.py) · [Neural scorer](../nn/model.py)

1. **Rank ready tasks.** Rank all ready tasks by descending neural score, breaking ties by ascending task index. Keep the first $k$, or all of them if fewer are ready. With the default $k=5$, two ready tasks both enter the search, regardless of their scores. If only one task is ready before pruning, commit it directly. Multiple ready tasks trigger the full simulation budget even when $k=1$. Otherwise start a fresh tree at a copy of the current state.
2. **Traverse and expand.** Starting at the root, follow the child with the largest UCB1 value while the node is fully expanded, has children and lies below depth $d$. At a node below the limit with untried tasks, expand its highest-ranked untried task by EFT. Rank its child's ready tasks by the same rule if the child lies below the limit.
3. **Simulate and backpropagate.** Copy the reached state. At each placement, sort the entire ready set by task index, draw a uniform random position in that list and place the selected task by EFT. On completion, add the negative makespan to the value sum and increment the visit count at every tree node from the reached node back to the root.
4. **Commit.** After $I$ iterations, compare each explored root task by the arithmetic mean makespan of the completed rollouts that began with it. Choose the task with the lowest mean, breaking ties in expansion order. Place that task by EFT in the committed schedule, update executor availability and the ready set, and begin the next decision.

For child visit count $N$, parent visit count $N_{\rm parent}$ and sum $Q$ of negative simulated makespans, the UCB1 traversal score is

$$
\frac{Q}{N}+C\sqrt{\frac{\ln N_{\rm parent}}{N}}.
$$

Shorter simulated schedules raise the mean $Q/N$ for the visited branch. The scorer determines expansion order. Simulation draws from the whole ready set, including tasks outside the top $k$. The DAG and platform are shared across state copies. Each copy owns its mutable assignments, finish times, executor availability and task sets. [Search and rollout](search.py) · [Scheduling state](../../core/simulator.py)

GA fitness and benchmark evaluation initialize the rollout seed for each graph as the base seed plus its zero-based position in the corpus. Each chromosome starts with the same per-graph seeds in training. Set the rollout count with `--n_iter` in training or `--iter` in benchmarking. Use `--seed` for training, `--mcts-seed` for benchmarking and `--max-tree-depth` for the tree depth in either entry point. [Fitness and training](train.py) · [Benchmark](../../evaluation/benchmark.py)

## Cost of constructing one schedule

Let $v\ge1$ be the number of tasks in a simple DAG, $p\ge1$ the number of executors and $\Delta$ the largest in-degree or out-degree. Take $I,k,d\ge1$, $\kappa=\min(k,v)$ and $D=\min(d,I,v)$. Assume a fixed-size scorer, a task-index range of size $O(v)$, constant-time scalar arithmetic and indexing, and expected amortized constant-time dictionary and set operations. Charge $O(1+\Delta)$ for an adjacency-list query, a degree query or an edge lookup by endpoints.

* **Preparation.** Feature computation and state initialization cost $O(vp+v(1+\Delta)^3)$. This conservative bound covers edge lookups and degree queries; WOD2 reuses cached WOD values.
* **Committed decisions.** With $r$ ready tasks, sorting the task indices, scoring the tasks and sorting their scores cost $O(r\log(r+1))$ in total. Across all $v$ roots, ranking costs $O(v^2\log(v+1))$. One EFT placement and eligibility update cost $O(p(1+\Delta)^2)$ for scanning executors, looking up predecessor edges and decrementing the remaining-parent counters of successors.
* **One search iteration.** Traversal and backpropagation cost $O(\kappa D)$. Creating the child and simulation states copies $O(v+p)$ entries in total. Ranking the ready tasks for one new child costs at most $O(v\log(v+1))$. Expansion and simulation together make at most $v$ placements. Sorting the ready set before each random draw costs up to $O(v^2\log(v+1))$ over the simulation. The placements and eligibility updates contribute $O(vp(1+\Delta)^2)$.

Thus an iteration costs

$$
O\!\left(\kappa D+v+p+v^2\log(v+1)+vp(1+\Delta)^2\right).
$$

Over at most $vI$ iterations, including preparation and committed decisions, a conservative upper bound for constructing one schedule is

$$
O\!\left(Iv^2\left[v\log(v+1)+p(1+\Delta)^2\right]\right).
$$

Here $\kappa D\le v^2$ and $1+\Delta\le v$. The bound counts full simulated completions even when the search tree is shallow.
