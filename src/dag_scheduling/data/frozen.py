"""Frozen typed DAGs, ordered platforms, split identities and run manifests."""
from __future__ import annotations

import hashlib
import json
import math
import pickle
from pathlib import Path

from dag_scheduling.core.platform import BANDWIDTH


def digest(value):
    return hashlib.sha256(json.dumps(value, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def graph_record(dag):
    return {"tasks": [[dag.node_id(i), dag.compute_cost(i), dag.alpha(i), dag.node_type(i)]
                      for i in dag.indices()],
            "edges": [[dag.node_id(i), dag.node_id(j), dag.comm_cost(i, j)]
                      for i in dag.indices() for j in dag.successors(i)]}


def platform_record(platform):
    return {"executors": [[e.id, e.executor_type, e.gflops] for e in platform.executors],
            "bandwidth": BANDWIDTH}


def pair_identity(dag, platform):
    return {"graph_id": digest(graph_record(dag)), "platform_id": digest(platform_record(platform))}


def validate_pair(dag, platform, n=None, all_types=False):
    if n is not None and len(dag) != n:
        raise ValueError(f"Expected {n} tasks, found {len(dag)}")
    if not len(dag) or len(set(platform.ids)) != len(platform.ids):
        raise ValueError("Empty graph or duplicate executor IDs")
    dag.topological_order()
    if len({dag.node_id(i) for i in dag.indices()}) != len(dag):
        raise ValueError("Duplicate task IDs")
    for i in dag.indices():
        work = dag.compute_cost(i)
        if not math.isfinite(work) or work < 0 or dag.node_type(i) not in ("CPU", "GPU", "IO"):
            raise ValueError("Invalid typed task")
        executors = platform.compatible(dag.node_type(i))
        if not executors:
            raise ValueError("Task has no compatible executor")
        for e in executors:
            e.processing_time(work)
        for j in dag.successors(i):
            if not math.isfinite(dag.comm_cost(i, j)) or dag.comm_cost(i, j) < 0:
                raise ValueError("Invalid edge volume")
    if sum(dag.compute_cost(i) for i in dag.indices()) <= 0:
        raise ValueError("Comparison graph requires positive total work")
    if all_types and {dag.node_type(i) for i in dag.indices()} != {"CPU", "GPU", "IO"}:
        raise ValueError("MARL training graph must contain all three types")


def manifest(corpus, *, family, split, workspace, n):
    records, seen = [], set()
    for dag, platform in corpus:
        validate_pair(dag, platform, n, family == "marl" and split == "train")
        row = pair_identity(dag, platform)
        if row["graph_id"] in seen:
            raise ValueError("Duplicate graph in split")
        seen.add(row["graph_id"])
        row["generation"] = getattr(dag, "generation", {"profile": "supplied-frozen"})
        row["platform"] = platform_record(platform)
        records.append(row)
    if not records:
        raise ValueError("Empty corpus")
    return dict(schema=1, family=family, split=split, workspace=workspace, n=n,
                count=len(records), records=records)


def save_corpus(path, corpus, *, family, split, workspace, n):
    path = Path(path)
    meta = manifest(corpus, family=family, split=split, workspace=workspace, n=n)
    ids = {row["graph_id"] for row in meta["records"]}
    for other in path.parent.glob("*.manifest.json"):
        previous = json.loads(other.read_text())
        if previous["family"] == family and previous["split"] != split:
            if ids.intersection(row["graph_id"] for row in previous["records"]):
                raise ValueError(f"Train/test graph leakage against {other}")
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = pickle.dumps(dict(manifest=meta, corpus=corpus), protocol=pickle.HIGHEST_PROTOCOL)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_bytes(payload)
    temporary.replace(path)
    path.with_suffix(".manifest.json").write_text(json.dumps(meta, indent=2) + "\n")
    return meta


def load_corpus(path, *, family=None, split=None, workspace=None, n=None):
    """Read trusted local pickle data and verify the recorded semantic identities."""
    path = Path(path)
    with path.open("rb") as handle:
        data = pickle.load(handle)
    if isinstance(data, list):
        if family is not None or split is not None:
            raise ValueError("Unversioned corpus: import with save_corpus and explicit family/split")
        corpus, meta = data, None
    else:
        corpus, meta = data["corpus"], data["manifest"]
        expected = manifest(corpus, **{k: meta[k] for k in ("family", "split", "workspace", "n")})
        if expected != meta:
            raise ValueError("Frozen corpus content differs from manifest")
        for key, value in (("family", family), ("split", split), ("workspace", workspace), ("n", n)):
            if value is not None and meta[key] != value:
                raise ValueError(f"Corpus {key} mismatch")
        sidecar = path.with_suffix(".manifest.json")
        if not sidecar.exists() or json.loads(sidecar.read_text()) != meta:
            raise ValueError("Frozen corpus sidecar mismatch or missing")
    for dag, platform in corpus:
        validate_pair(dag, platform, n, family == "marl" and split == "train")
    if not corpus:
        raise ValueError("Empty corpus")
    return corpus


def corpus_path(data_dir, method, split, ws, n):
    root = Path(data_dir)
    if ws >= 4:
        if method != "nn":
            raise ValueError("Large offline workspaces support NN+GA")
        return root / (f"train_nn_large_ws{ws}.pkl" if split == "train" else f"test_large_ws{ws}.pkl")
    if split == "train":
        return root / f"train_{method}_ws{ws}_n{n}.pkl"
    return root / (f"test_marl_ws{ws}_n{n}.pkl" if method == "marl" else f"test_ws{ws}_n{n}.pkl")
