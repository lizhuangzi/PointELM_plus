"""Selection of the exemplar nodes and of the shared RBF radius."""
from __future__ import annotations

import math

import numpy as np
from sklearn.metrics import pairwise_distances


def balanced_order(labels: np.ndarray, count: int, seed: int = 0) -> np.ndarray:
    """Label-balanced round-robin order over the rows of ``labels``.

    The rows of every label are shuffled; each round visits the labels in random
    order and takes one unused row from every label that still has one. A label
    whose rows are used up drops out. The order is nested: its first H' entries
    are the selection for any smaller budget H'.
    """
    rng = np.random.RandomState(int(seed))
    classes = np.unique(labels)
    groups = {int(c): rng.permutation(np.flatnonzero(labels == c)) for c in classes}
    pos = {int(c): 0 for c in classes}
    out = []
    while len(out) < count:
        progressed = False
        for c in rng.permutation(classes):
            c = int(c)
            if pos[c] < len(groups[c]):
                out.append(int(groups[c][pos[c]]))
                pos[c] += 1
                progressed = True
                if len(out) == count:
                    break
        if not progressed:
            raise ValueError('the pool has fewer rows than requested nodes')
    return np.asarray(out, np.int64)


def balanced_exemplars(flat_labels: np.ndarray, count: int, pool_size: int = 16384,
                       pool_seed: int = 24571, order_seed: int = 0) -> np.ndarray:
    """Flat training-sample indices of ``count`` label-balanced exemplars.

    A pool of ``pool_size`` samples is drawn uniformly without replacement, and the
    budget is filled from it with :func:`balanced_order`.
    """
    pool = np.random.default_rng(pool_seed).choice(len(flat_labels), pool_size, replace=False)
    return pool[balanced_order(np.asarray(flat_labels)[pool], count, order_seed)]


def random_exemplars(n_samples: int, count: int, seed: int = 0) -> np.ndarray:
    """Exemplars drawn uniformly at random (the node rule of PointELM)."""
    return np.random.RandomState(int(seed)).permutation(n_samples - 1)[:count]


def reference_radius(reference: np.ndarray, count: int = 1024, seed: int = 0) -> float:
    """Shared RBF radius r = d_max / sqrt(2 H0) of the RBF-ELM package used by PointELM.

    ``count`` (H0) reference rows are drawn from ``reference`` exactly as that package
    draws its exemplars, and d_max is their largest pairwise distance. In part
    segmentation ``reference`` is the first 2,049 training points.
    """
    rows = random_exemplars(len(reference), count, seed)
    d_max = float(np.max(pairwise_distances(reference[rows])))
    return d_max / math.sqrt(2.0 * count)


def class_weights(counts, power: float = .5, clip: float = 20.) -> np.ndarray:
    """Inverse relative class frequency raised to ``power``, clipped, unit average weight."""
    counts = np.asarray(counts, np.float64)
    if np.any(counts <= 0):
        raise ValueError('every class must occur in the training data')
    w = np.minimum((counts.sum() / (len(counts) * counts)) ** float(power), clip)
    return w / (np.dot(w, counts) / counts.sum())
