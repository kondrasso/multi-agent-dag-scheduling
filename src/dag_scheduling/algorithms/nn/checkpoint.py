"""Versioned scorer weights tied to feature semantics and training inputs."""
import hashlib
import json
from pathlib import Path
import numpy as np
from dag_scheduling.core.metrics import FEATURE_CONVENTION
from dag_scheduling.data.frozen import pair_identity
from dag_scheduling.algorithms.nn.model import CHROMOSOME_LEN


def save_metadata(path, *, method, ws, n, corpus, settings):
    path = Path(path)
    payload = {"method": method, "workspace": ws, "n": n,
               "feature_convention": FEATURE_CONVENTION,
               "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
               "training_inputs": [pair_identity(d, p) for d, p in corpus], "settings": settings}
    path.with_suffix(".json").write_text(json.dumps(payload, indent=2) + "\n")


def assert_held_out(meta, corpus):
    training = {row["graph_id"] for row in meta["training_inputs"]}
    if training.intersection(pair_identity(d, p)["graph_id"] for d, p in corpus):
        raise ValueError("Evaluation graph also occurs in checkpoint training inputs")


def load_weights(path, *, method, ws, n, corpus=None):
    path = Path(path)
    meta = json.loads(path.with_suffix(".json").read_text())
    expected = {"method": method, "workspace": ws, "n": n,
                "feature_convention": FEATURE_CONVENTION,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    if any(meta.get(k) != v for k, v in expected.items()):
        raise ValueError("Scorer identity or feature convention mismatch")
    if corpus is not None:
        assert_held_out(meta, corpus)
    weights = np.load(path, allow_pickle=False)
    if weights.shape != (CHROMOSOME_LEN,) or not np.isfinite(weights).all():
        raise ValueError("Expected 95 finite scorer parameters")
    return weights
