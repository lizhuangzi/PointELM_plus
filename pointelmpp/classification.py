"""Object classification with PointELM++ (one sample per cloud).

Classification keeps the readout of PointELM: random training clouds as exemplars,
the radius d_max / sqrt(2H) over the exemplars, gamma = 1e-3, and the output weights
of the pseudoinverse, here computed from the sufficient statistics with lambda = 1e-10
(Section IV-D of the paper), so that the same statistics can be updated exactly.

* ModelNet40: two EdgeConv layers with k = 80 and the default (reference DGCNN)
  initialisation, max and mean pooling (2,048 coordinates), 2,048 exemplars.
* ScanObjectNN: the four-layer encoder of PointELM with its per-variant k and
  initialisation, mean pooling (1,024 coordinates), standardized coordinates, three
  sampled views per training object, 1,024 exemplars.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np
import torch

from .encoder import FrozenEncoder
from .nodes import random_exemplars
from .readout import RBFLayer, SufficientStatistics


# ----------------------------------------------------------------------------- data
def load_modelnet40(root) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """ModelNet40 from the official ``modelnet40_ply_hdf5_2048`` folder.

    Returns (train_points (9840, 1024, 3), train_labels, test_points (2468, 1024, 3),
    test_labels): the first 1,024 points of every object at the native scale, with the
    files read in sorted order.
    """
    root = Path(root)

    def read(split):
        files = sorted(root.glob(f'ply_data_{split}*.h5'))
        if not files:
            raise FileNotFoundError(f'no ply_data_{split}*.h5 in {root}')
        xs, ys = [], []
        for f in files:
            with h5py.File(f, 'r') as d:
                xs.append(np.asarray(d['data'][:, :1024], np.float32))
                ys.append(np.asarray(d['label']).reshape(-1).astype(np.int64))
        return np.concatenate(xs), np.concatenate(ys)

    x, y = read('train')
    z, t = read('test')
    assert x.shape == (9840, 1024, 3) and z.shape == (2468, 1024, 3), (x.shape, z.shape)
    return x, y, z, t


@dataclass(frozen=True)
class ScanVariant:
    folder: str
    suffix: str
    k: int
    a: float


#: Folders and files of the official ScanObjectNN release (``h5_files``), and the
#: neighbourhood size and initialisation of PointELM's encoder for each variant.
SCANOBJECTNN = {
    'OBJ_BG': ScanVariant('main_split', '_objectdataset.h5', 40, .1),
    'OBJ_ONLY': ScanVariant('main_split_nobg', '_objectdataset.h5', 40, 0.),
    'PB_T50_RS': ScanVariant('main_split', '_objectdataset_augmentedrot_scale75.h5', 45, .1),
}


def load_scanobjectnn(root, variant: str, train: bool) -> tuple[np.ndarray, np.ndarray]:
    """All 2,048 points of every object, centred and scaled into the unit sphere."""
    v = SCANOBJECTNN[variant]
    f = Path(root) / v.folder / (('training' if train else 'test') + v.suffix)
    with h5py.File(f, 'r') as d:
        xyz = np.asarray(d['data'], np.float32)
        labels = np.asarray(d['label']).reshape(-1).astype(np.int64)
    xyz -= xyz.mean(axis=1, keepdims=True)
    xyz /= np.maximum(np.linalg.norm(xyz, axis=2).max(axis=1), 1e-12)[:, None, None]
    return xyz, labels


def sampled_view(xyz: np.ndarray, view: int, train: bool, points: int = 1024) -> np.ndarray:
    """A fixed random subset of ``points`` points of every object (one 'view')."""
    base = 38271 if train else 53291
    return np.stack([xyz[i, np.random.default_rng(np.random.SeedSequence([base, i, view]))
                         .permutation(xyz.shape[1])[:points]] for i in range(len(xyz))])


# ----------------------------------------------------------------------------- readout
def radius_over(centers: np.ndarray) -> float:
    """d_max / sqrt(2H) over the exemplars, the rule of the RBF-ELM package."""
    c = torch.as_tensor(centers, dtype=torch.float64)
    return float(torch.cdist(c, c).max()) / math.sqrt(2 * len(centers))


def fit(train: np.ndarray, labels: np.ndarray, centers: np.ndarray, classes: int,
        gamma: float = 1e-3, lam: float = 1e-10, batch: int = 4096, device: str = 'cuda'):
    """One pass of sufficient statistics and the ridge solve; returns (layer, W, stats)."""
    layer = RBFLayer(centers, radius_over(centers), gamma, device=device)
    stats = SufficientStatistics(len(centers), classes, device=device)
    for at in range(0, len(train), batch):
        stats.add(layer(train[at:at + batch]), labels[at:at + batch])
    return layer, stats.solve(lam, float32=False), stats


def predict(layer: RBFLayer, W: torch.Tensor, x: np.ndarray, batch: int = 4096) -> np.ndarray:
    return np.concatenate([(layer(x[at:at + batch]) @ W).argmax(1).cpu().numpy()
                           for at in range(0, len(x), batch)])


def accuracy(truth: np.ndarray, pred: np.ndarray, classes: int) -> dict:
    """Overall accuracy and mean per-class accuracy, in %."""
    per = [np.mean(pred[truth == c] == c) for c in range(classes) if np.any(truth == c)]
    return dict(OA=100 * float(np.mean(pred == truth)), AA=100 * float(np.mean(per)))


# ----------------------------------------------------------------------------- pipelines
def modelnet40(root, seed: int, device: str = 'cuda', nodes: int = 2048):
    """PointELM++ on ModelNet40; returns (metrics, predictions, extras)."""
    x, y, z, t = load_modelnet40(root)
    enc = FrozenEncoder(seed, layers=2, k=80, channels=1024, context=False, categories=0,
                        init='default').to(device)
    f, q = enc.global_features(x, 'maxmean', 4), enc.global_features(z, 'maxmean', 4)
    centers = f[random_exemplars(len(y), nodes, 0)]
    layer, W, _ = fit(f, y, centers, 40, device=device)
    pred = predict(layer, W, q)
    return accuracy(t, pred, 40), pred, dict(features=f, test_features=q, layer=layer, labels=y)


def scanobjectnn(root, variant: str, seed: int, views: int = 3, device: str = 'cuda', nodes: int = 1024):
    """PointELM++ on one ScanObjectNN variant; returns (metrics, predictions, extras)."""
    v = SCANOBJECTNN[variant]
    xyz, y = load_scanobjectnn(root, variant, True)
    zyz, t = load_scanobjectnn(root, variant, False)
    enc = FrozenEncoder(seed, layers=4, k=v.k, channels=1024, context=False, categories=0,
                        init='pointelm', a=v.a).to(device)
    f = np.stack([enc.global_features(sampled_view(xyz, i, True), 'mean') for i in range(views)])
    q = enc.global_features(sampled_view(zyz, 0, False), 'mean')
    mu = f[0].astype(np.float64).mean(0)
    sd = np.maximum(f[0].astype(np.float64).std(0), 1e-8)
    train = ((f - mu) / sd).reshape(-1, f.shape[-1])
    labels = np.tile(y, views)
    centers = (f[0, np.random.default_rng(26197).choice(len(y), nodes, replace=False)] - mu) / sd
    layer, W, _ = fit(train, labels, centers, 15, device=device)
    pred = predict(layer, W, (q - mu) / sd)
    return accuracy(t, pred, 15), pred, dict(features=train, test_features=(q - mu) / sd, layer=layer,
                                              labels=labels)
