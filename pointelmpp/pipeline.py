"""Fitting and evaluation of PointELM++ for part segmentation (one sample per point)."""
from __future__ import annotations

import time

import numpy as np
import torch

from .nodes import balanced_exemplars, reference_radius
from .readout import RBFLayer, SufficientStatistics, predict
from .shapenetpart import NUM_PARTS, legal_mask, part_miou


def select_nodes(encoder, points, labels, cats, count: int, reference_points: int = 2049):
    """Label-balanced exemplars and the shared radius from the given training shapes.

    Returns (centers (count, D) float32, radius, flat point indices of the centers).
    """
    n = labels.shape[1]
    flat = np.asarray(labels).reshape(-1)
    idx = balanced_exemplars(flat, count)
    ref_shapes = -(-reference_points // n)
    reference = np.concatenate([encoder.encode(points[i], cats[i]) for i in range(ref_shapes)])[:reference_points]
    radius = reference_radius(reference)
    shape_rows, point_rows = np.divmod(idx, n)
    centers = np.empty((count, encoder.dim), np.float32)
    for r in np.unique(shape_rows):
        m = shape_rows == r
        centers[m] = encoder.encode(points[r], cats[r])[point_rows[m]]
    return centers, radius, idx


def accumulate(encoder, layer: RBFLayer, points, labels, cats, stats: SufficientStatistics | None = None,
               batch: int = 4, log_every: int = 1024) -> SufficientStatistics:
    """One pass over the shapes: encode, evaluate the nodes, add to (G, B), discard."""
    stats = stats or SufficientStatistics(layer.size, NUM_PARTS, device=layer.device)
    for at in range(0, len(points), batch):
        sl = slice(at, at + batch)
        f = np.concatenate([encoder.encode(p, c) for p, c in zip(points[sl], cats[sl])])
        stats.add(layer(f), labels[sl])
        if log_every and (at + batch) % log_every < batch:
            print(f'  accumulated {min(at + batch, len(points))}/{len(points)} shapes', flush=True)
    return stats


@torch.inference_mode()
def evaluate(encoder, layer: RBFLayer, weights: dict, points, labels, cats):
    """Predictions and part mIoU for every readout in ``weights`` ({name: (nodes, W)})."""
    preds = {k: np.empty(labels.shape, np.int16) for k in weights}
    for i in range(len(points)):
        f = encoder.encode(points[i], cats[i])
        phi = layer(f)
        legal = legal_mask(cats[i])
        for k, (h, W) in weights.items():
            preds[k][i] = predict(phi[:, :h] @ W, legal)
    return preds, {k: part_miou(labels, p, cats) for k, p in preds.items()}


class Timer:
    def __init__(self):
        self.t = {}

    def __call__(self, name):
        timer = self

        class _T:
            def __enter__(self):
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                self.s = time.perf_counter()

            def __exit__(self, *a):
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                timer.t[name] = timer.t.get(name, 0.) + time.perf_counter() - self.s
        return _T()
