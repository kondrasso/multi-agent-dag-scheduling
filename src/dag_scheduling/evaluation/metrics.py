"""Per-instance percentage metrics on finite positive paired makespans."""
import numpy as np


def positive_pairs(left, right):
    left, right = np.asarray(left, dtype=float), np.asarray(right, dtype=float)
    if left.shape != right.shape or left.size == 0:
        raise ValueError("Metrics require nonempty matching pairs")
    if not (np.isfinite(left).all() and np.isfinite(right).all()
            and (left > 0).all() and (right > 0).all()):
        raise ValueError("Makespans must be finite and positive")
    return left, right


def improvement(baseline, method):
    baseline, method = positive_pairs(baseline, method)
    return float(np.mean(100.0 * (baseline - method) / baseline))


def proximity(reference, method):
    reference, method = positive_pairs(reference, method)
    return float(np.mean(100.0 * reference / method))
