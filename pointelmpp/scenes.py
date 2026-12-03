"""Scene segmentation on S3DIS and Toronto-3D: voxels, descriptors, random features, readout.

Every scene is reduced to one point per voxel and partitioned into small groups of
neighbouring voxels (tiles). Each voxel gets 46 coordinates computed from positions and
colours only: 9 raw inputs, its height, and 18 geometric descriptors at each of two radii.
Two optional sets of random features are appended to these 46 coordinates:

* ``graph``  : the two-layer frozen EdgeConv encoder on the tile and its spatial support,
  with the mean feature of the support (46 + 2048 coordinates);
* ``radius`` : frozen random networks on the neighbourhoods of three radii, with maximum and
  mean pooling (46 + 192 coordinates).

No row of the paper uses random features without the descriptors. Labels are used only to
choose the labelled training voxels and to fit the readout.
"""
from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree
from torch import nn

from .encoder import FrozenEncoder
from .nodes import balanced_order, class_weights, random_exemplars, reference_radius
from .readout import RBFLayer, SufficientStatistics

S3DIS_CLASSES = ('ceiling', 'floor', 'wall', 'beam', 'column', 'window', 'door', 'table', 'chair', 'sofa',
                 'bookcase', 'board', 'clutter')
TORONTO_CLASSES = ('road', 'road_marking', 'natural', 'building', 'utility_line', 'pole', 'car', 'fence')


# ----------------------------------------------------------------------------- voxels
@dataclass
class Voxels:
    """One representative point per voxel and the map from original points to voxels."""
    coord: np.ndarray            # (V, 3) float32
    color: np.ndarray            # (V, 3) float32 in [0, 1]
    inverse: np.ndarray          # (P,) voxel of every original point
    representatives: np.ndarray  # (V,) original point of every voxel
    labels: np.ndarray           # (P,) original labels, -1 = ignored


def stable_seed(base: int, key: str) -> int:
    return int.from_bytes(hashlib.sha256(f'{int(base)}:{key}'.encode()).digest()[:8], 'little')


def s3dis_rooms(root, areas) -> list[str]:
    """Names ``Area_x/room`` of the rooms, in the order used by the sampling plan."""
    return [f'Area_{a}/{p.name}' for a in sorted(areas) for p in sorted((Path(root) / f'Area_{a}').iterdir())
            if (p / 'coord.npy').is_file()]


def load_s3dis_room(root, name: str, grid: float = .02, seed: int = 1234) -> Voxels:
    """A room in the Pointcept layout (coord.npy, color.npy, segment.npy)."""
    folder = Path(root) / name
    xyz = np.asarray(np.load(folder / 'coord.npy'), np.float32)
    rgb = np.asarray(np.load(folder / 'color.npy'), np.float32) / 255.
    labels = np.load(folder / 'segment.npy').reshape(-1).astype(np.int64)
    labels[np.isin(labels, (-1, 255))] = -1
    lo, hi = xyz.min(0), xyz.max(0)
    xyz = xyz - np.array([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, lo[2]], np.float32)
    cells = np.floor(xyz.astype(np.float64) / grid).astype(np.int64)
    cells -= cells.min(0)
    _, inv = np.unique(cells, axis=0, return_inverse=True)
    inv = inv.reshape(-1)
    rng = np.random.default_rng(stable_seed(seed, 'voxel:' + name))
    order = np.lexsort((rng.random(len(xyz)), inv))
    reps = order[np.r_[0, np.flatnonzero(np.diff(inv[order])) + 1]]
    return Voxels(xyz[reps], rgb[reps], inv.astype(np.int64), reps.astype(np.int64), labels)


def _read_ply(path):
    """Memory-map the vertices of a binary little-endian PLY file."""
    types = dict(float='<f4', float32='<f4', double='<f8', float64='<f8', uchar='u1', uint8='u1', char='i1', int8='i1',
                 short='<i2', int16='<i2', ushort='<u2', uint16='<u2', int='<i4', int32='<i4', uint='<u4', uint32='<u4')
    fields, count = [], 0
    with open(path, 'rb') as f:
        if f.readline().strip() != b'ply':
            raise ValueError(f'{path} is not a PLY file')
        while True:
            w = f.readline().decode('ascii').split()
            if not w:
                continue
            if w[0] == 'format' and w[1] != 'binary_little_endian':
                raise ValueError('only binary little-endian PLY files are supported')
            if w[:2] == ['element', 'vertex']:
                count = int(w[2])
            elif w[0] == 'property':
                fields.append((w[2], types[w[1]]))
            elif w[0] == 'end_header':
                break
        offset = f.tell()
    return np.memmap(path, dtype=np.dtype(fields), mode='r', offset=offset, shape=(count,))


def load_toronto_tile(root, name: str, grid: float = .06) -> Voxels:
    """A Toronto-3D tile (``L001.ply`` ...); label 0 (unclassified) is ignored."""
    raw = _read_ply(Path(root) / f'{name}.ply')
    field = next(n for n in raw.dtype.names if 'label' in n.lower())
    offset = np.array([627285., 4841948., 0.])  # UTM offset, subtracted in double precision
    lo = np.array([raw[k].min() for k in 'xyz'], np.float64) - offset
    hi = np.array([raw[k].max() for k in 'xyz'], np.float64) - offset
    shift = np.array([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, lo[2]])
    xyz = (np.column_stack([raw[k] for k in 'xyz']).astype(np.float64) - offset - shift).astype(np.float32)
    labels = np.asarray(raw[field]).astype(np.int16) - 1
    qlo = np.floor(xyz.min(0).astype(np.float64) / grid).astype(np.int64)
    span = np.floor(xyz.max(0).astype(np.float64) / grid).astype(np.int64) - qlo + 1
    q = np.floor(xyz.astype(np.float64) / grid).astype(np.int64) - qlo
    key = (q[:, 0] + span[0] * (q[:, 1] + span[1] * q[:, 2])).astype(np.uint64)
    _, reps, inv = np.unique(key, return_index=True, return_inverse=True)
    rgb = np.column_stack([raw[k][reps] for k in ('red', 'green', 'blue')]).astype(np.float32) / 255.
    return Voxels(xyz[reps], rgb, inv.reshape(-1).astype(np.int64), reps, labels.astype(np.int64))


# ----------------------------------------------------------------------------- labelled voxels
def s3dis_plan(root, areas=(1, 2, 3, 4, 6), budget: int = 1_500_000, per_room: int = 16384, cell: float = .5,
               seed: int = 1234) -> dict:
    """Labelled training voxels: at most ``per_room`` per room, spread over 0.5 m cells without
    looking at the classes, then one global permutation. Smaller budgets (30k, 300k) are drawn by
    :func:`nested_budget`."""
    names = s3dis_rooms(root, areas)
    room, voxel, label = [], [], []
    for i, name in enumerate(names):
        v = load_s3dis_room(root, name, seed=seed)
        y = v.labels[v.representatives]
        rng = np.random.default_rng(stable_seed(seed, 'spread:' + name))
        keys = np.floor(v.coord.astype(np.float64) / cell).astype(np.int64)
        _, inv = np.unique(keys, axis=0, return_inverse=True)
        inv = inv.reshape(-1)
        order = np.argsort(inv, kind='stable')
        starts = np.r_[0, np.flatnonzero(np.diff(inv[order])) + 1, len(order)]
        buckets = []
        for a, b in zip(starts[:-1], starts[1:]):
            ids = order[a:b]
            ids = ids[y[ids] >= 0]
            if len(ids):
                buckets.append(rng.permutation(ids))
        quota, at, out = min(per_room, sum(map(len, buckets))), np.zeros(len(buckets), np.int64), []
        while len(out) < quota:
            for j in rng.permutation(len(buckets)):
                if at[j] < len(buckets[j]):
                    out.append(int(buckets[j][at[j]]))
                    at[j] += 1
                    if len(out) == quota:
                        break
        out = np.asarray(out, np.int64)
        room.append(np.full(len(out), i)), voxel.append(out), label.append(y[out])
    room, voxel, label = map(np.concatenate, (room, voxel, label))
    if len(label) < budget:
        raise ValueError(f'only {len(label)} labelled voxels for a budget of {budget}')
    p = np.random.default_rng(seed + 761).permutation(len(label))[:budget]
    return dict(rooms=names, room_ids=room[p], voxel_ids=voxel[p], labels=label[p])


def nested_budget(n: int, budget: int, seed: int = 86110) -> np.ndarray:
    """Rows of a smaller label budget; budgets are nested and ignore the labels."""
    return np.random.default_rng(seed).permutation(n)[:budget]


def toronto_plan(labels: dict, per_tile: int = 500_000) -> dict:
    """Labelled training voxels of the tiles L001, L003 and L004 (uniform, without stratification).

    ``labels`` maps a tile to the labels of its voxel representatives.
    """
    return {name: np.random.RandomState(1234 + i).choice(np.flatnonzero(labels[name] >= 0), per_tile, replace=False)
            for i, name in enumerate(('L001', 'L003', 'L004'))}


# ----------------------------------------------------------------------------- tiles and their support
def tiles(xyz: np.ndarray, size: int) -> list[np.ndarray]:
    """Median splits along the longest axis until every group has at most ``size`` voxels."""
    stack, leaves = [np.arange(len(xyz), dtype=np.int64)], []
    while stack:
        ids = stack.pop()
        if len(ids) <= size:
            leaves.append(ids)
            continue
        axis = int(np.ptp(xyz[ids], axis=0).argmax())
        ids = ids[np.lexsort((ids, xyz[ids, axis]))]
        mid = len(ids) // 2
        stack.append(ids[mid:]), stack.append(ids[:mid])
    return leaves


def tile_supports(xyz: np.ndarray, core: int, block: int):
    """Yield (core voxels, core + nearest other voxels) with ``block`` entries."""
    tree, n = cKDTree(xyz), len(xyz)
    for c in tiles(xyz, core):
        need = block - len(c)
        if need:
            _, near = tree.query(xyz[c].mean(0), k=min(n, block + len(c)))
            near = np.atleast_1d(near).astype(np.int64)
            ids = np.concatenate((c, near[~np.isin(near, c)][:need]))
            if len(ids) < block:
                ids = np.r_[ids, np.resize(ids, block - len(ids))]
        else:
            ids = c
        yield c, ids


# ----------------------------------------------------------------------------- 46 descriptors
class Descriptors:
    """9 raw inputs, the height, and 18 descriptors at each of two radii.

    Per radius r, from at most 64 neighbours on a support thinned to r/4: linearity, planarity,
    scattering, surface variation, vertical component of the normal, height span and standard
    deviation, height above the mean and the minimum, RMS distance, support size, validity, and
    the mean and standard deviation of the colour.
    """

    def __init__(self, v: Voxels, radii, grid: float, neighbors: int = 64):
        self.v, self.k, self.levels = v, neighbors, []
        self.lo = v.coord.min(0)
        self.span = np.maximum(np.ptp(v.coord, axis=0), 1e-6)
        for r in radii:
            cells = np.floor(v.coord.astype(np.float64) / max(grid, r / 4.)).astype(np.int64)
            ids = np.unique(cells, axis=0, return_index=True)[1]
            p = v.coord[ids].astype(np.float64)
            self.levels.append((r, p, v.color[ids].astype(np.float64), cKDTree(p)))

    def raw(self, core, ids) -> np.ndarray:
        """Position relative to the tile, position in the scene, and colour."""
        local = self.v.coord[ids] - self.v.coord[core].mean(0, keepdims=True)
        return np.ascontiguousarray(np.c_[local, (self.v.coord[ids] - self.lo) / self.span, self.v.color[ids]], np.float32)

    def __call__(self, core, ids) -> np.ndarray:
        """Descriptors (n, 46) of the voxels ``ids`` of the tile ``core``."""
        return np.c_[self.raw(core, ids), self.v.coord[ids, 2], self.geometry(ids)].astype(np.float32)

    def geometry(self, ids) -> np.ndarray:
        q, out = self.v.coord[ids].astype(np.float64), []
        for r, p, color, tree in self.levels:
            dist, near = tree.query(q, k=self.k + 1, distance_upper_bound=r, workers=1)
            dist, near = dist[:, :-1], near[:, :-1]
            ok = np.isfinite(dist)
            count, m = ok.sum(1), ok[..., None]
            den = np.maximum(count, 1)[:, None]
            near = np.minimum(near, len(p) - 1)
            x, c = p[near], color[near]
            mean = (x * m).sum(1) / den
            d = (x - mean[:, None, :]) * m
            cov = np.einsum('nki,nkj->nij', d, d) / den[:, :, None]
            ev, vec = np.linalg.eigh(cov)
            ev = np.maximum(ev, 0)
            l3, l2, l1 = ev.T
            top, total = np.maximum(l1, 1e-12), np.maximum(ev.sum(1), 1e-12)
            valid = (count >= 3) & (l1 > 1e-12)
            shape = np.c_[(l1 - l2) / top, (l2 - l3) / top, l3 / top, l3 / total, np.abs(vec[:, 2, 0])]
            shape[~valid] = 0
            z, empty = x[:, :, 2], count == 0
            zmin, zmax, zmean = np.where(ok, z, np.inf).min(1), np.where(ok, z, -np.inf).max(1), mean[:, 2]
            zmin[empty] = zmax[empty] = zmean[empty] = q[empty, 2]
            zstd = np.sqrt(np.maximum(cov[:, 2, 2], 0))
            rms = np.sqrt((np.where(ok, dist, 0) ** 2).sum(1) / den[:, 0]) / r
            cm = (c * m).sum(1) / den
            cs = np.sqrt(np.maximum((((c - cm[:, None, :]) * m) ** 2).sum(1) / den, 0))
            out.append(np.c_[shape, (zmax - zmin) / r, zstd / r, (q[:, 2] - zmean) / r, (q[:, 2] - zmin) / r, rms,
                             count / self.k, valid.astype(float), cm, cs].astype(np.float32))
        return np.concatenate(out, 1)


# ----------------------------------------------------------------------------- random features
class RadiusBanks(nn.Module):
    """Three frozen random networks (13 -> 32 -> 32), one per radius, with max and mean pooling."""

    def __init__(self, seed: int):
        super().__init__()

        def bank(i, o):
            return nn.Sequential(nn.Linear(i, o, bias=False), nn.LayerNorm(o, elementwise_affine=False), nn.LeakyReLU(.2),
                                 nn.Linear(o, o, bias=False), nn.LayerNorm(o, elementwise_affine=False), nn.LeakyReLU(.2))
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(int(seed))
            # The unused layers keep the random stream of the encoder used in the paper.
            unused = [nn.Linear(18, 64), nn.Linear(256, 64), nn.Linear(256, 192)]
            self.banks = nn.ModuleList([bank(13, 32) for _ in range(3)])
            bank(46, 46)
            for m in unused + [m for m in self.banks.modules() if isinstance(m, nn.Linear)]:
                nn.init.kaiming_normal_(m.weight, a=.2, nonlinearity='leaky_relu')
        self.eval().requires_grad_(False)

    @staticmethod
    def edges(v: Voxels, tree, ids, radius: float, pos: np.ndarray, cap: int = 48):
        """Edge inputs (n, 48, 13): neighbours sorted by distance and thinned evenly to 48."""
        xyz, rgb = v.coord.astype(np.float64), v.color.astype(np.float64)
        q, chosen = xyz[ids], np.zeros((len(ids), cap), np.int64)
        valid = np.zeros_like(chosen, bool)
        for i, near in enumerate(tree.query_ball_point(q, radius, workers=1)):
            near = np.asarray(near if len(near) else [ids[i]], np.int64)
            near = near[np.lexsort((near, ((xyz[near] - q[i]) ** 2).sum(1)))]
            if len(near) > cap:
                near = near[np.linspace(0, len(near) - 1, cap).round().astype(np.int64)]
            chosen[i, :len(near)], valid[i, :len(near)] = near, True
        d = xyz[chosen] - q[:, None]
        qc = rgb[ids][:, None]
        e = np.concatenate((d / radius, np.linalg.norm(d, axis=-1)[..., None] / radius, rgb[chosen] - qc,
                            np.broadcast_to(qc, d.shape), np.broadcast_to(pos[:, None], d.shape)), -1).astype(np.float32)
        e[~valid] = 0
        return e, valid

    @torch.inference_mode()
    def forward(self, v: Voxels, tree, ids, pos, radii) -> np.ndarray:
        device, out = self.banks[0][0].weight.device, []
        for bank, r in zip(self.banks, radii):
            e, valid = self.edges(v, tree, ids, r, pos)
            h, m = bank(torch.from_numpy(e).to(device)), torch.from_numpy(valid).to(device)[..., None]
            out.append(torch.cat((h.masked_fill(~m, -torch.inf).amax(1), (h * m).sum(1) / m.sum(1)), 1).cpu().numpy())
        return np.concatenate(out, 1)


@dataclass(frozen=True)
class SceneSettings:
    """Voxel size, descriptor radii and tiles of a dataset, and the radii of the random banks."""
    classes: int
    grid: float
    radii: tuple
    core: int
    block: int
    bank_radii: tuple
    graph_k: int


S3DIS = SceneSettings(13, .02, (.1, .4), 384, 512, (.05, .1, .4), 40)
TORONTO = SceneSettings(8, .06, (.2, .8), 2048, 2048, (.1, .2, .8), 80)
#: tiles of the graph encoder, the same on both datasets
GRAPH_CORE, GRAPH_BLOCK = 384, 512


def scene_features(v: Voxels, cfg: SceneSettings, kind: str = 'desc', seed: int = 0, wanted=None, device: str = 'cuda'):
    """Yield (voxel ids, features) until every voxel (or every voxel in ``wanted``) is covered once.

    ``kind``: 'desc' (46), 'graph' (46 + 2048) or 'radius' (46 + 192).
    """
    desc = Descriptors(v, cfg.radii, cfg.grid)
    need = np.ones(len(v.coord), bool)
    if wanted is not None:
        need[:] = False
        need[wanted] = True
    if kind in ('desc', 'radius'):
        bank = tree = None
        if kind == 'radius':
            bank, tree = RadiusBanks(seed).to(device), cKDTree(v.coord.astype(np.float64))
        for core in tiles(v.coord, cfg.core):
            ids = core[need[core]]
            if not len(ids):
                continue
            x = desc(core, ids)
            if bank is not None:
                x = np.c_[x, bank(v, tree, ids, x[:, 3:6], cfg.bank_radii)]
            yield ids, x
        return
    if kind != 'graph':
        raise ValueError("kind must be 'desc', 'graph' or 'radius'")
    enc = FrozenEncoder(seed, layers=2, k=cfg.graph_k, context=False, categories=0).to(device)
    same = (cfg.core, cfg.block) == (GRAPH_CORE, GRAPH_BLOCK)
    table = None
    if not same:  # the descriptors of Toronto-3D use larger tiles than the graph encoder
        table = np.zeros((len(v.coord), 46), np.float32)
        for core in tiles(v.coord, cfg.core):
            ids = core[need[core]]
            if len(ids):
                table[ids] = desc(core, ids)
    for core, support in tile_supports(v.coord, GRAPH_CORE, GRAPH_BLOCK):
        at = np.flatnonzero(need[core])
        if not len(at):
            continue
        ids = core[at]
        with torch.inference_mode():
            x = torch.from_numpy(desc.raw(core, support)[None, :, :3].copy()).to(device).transpose(1, 2).contiguous()
            h = enc.spatial(x)[0].T
            unique = np.unique(support, return_index=True)[1]
            f = torch.cat((h[at], h[unique].mean(0).expand(len(at), -1)), 1).cpu().numpy()
        yield ids, np.c_[desc(core, ids) if same else table[ids], f]


# ----------------------------------------------------------------------------- readout
class SceneReadout:
    """Exemplar nodes, statistics per class and class-weighted ridge solve for streamed features.

    Args:
        scale: None (raw) or 'rms': standardize every coordinate, then divide the descriptors by the
            square root of their number and the random features by twice the square root of theirs.
        nodes: 'balanced' (label-balanced exemplars) or 'random' (rule of PointELM).
        weight_power: exponent of the inverse class frequency; 0 disables the class weights.
    """

    def __init__(self, classes: int, hidden: int = 1024, gamma: float = 1e-3, scale: str | None = 'rms',
                 nodes: str = 'balanced', weight_power: float = .5, lam: float = 1e-4, device: str = 'cuda'):
        self.classes, self.hidden, self.gamma, self.scale = classes, hidden, gamma, scale
        self.nodes, self.weight_power, self.lam, self.device = nodes, weight_power, lam, device

    def _transform(self, x):
        x = np.asarray(x)
        if self.scale is None:
            return x.astype(np.float32)
        return np.concatenate([((x[:, a:b].astype(np.float64) - m) / s).astype(np.float32) * f
                               for a, b, m, s, f in self.parts], 1).astype(np.float32)

    def fit(self, stream, labels) -> 'SceneReadout':
        """``stream()`` yields (rows, features) over all training rows; it is called twice."""
        y = np.asarray(labels).astype(np.int64)
        n, refs = len(y), min(2049, len(y))
        counts = np.bincount(y, minlength=self.classes)
        ids = balanced_order(y, self.hidden, 0) if self.nodes == 'balanced' else random_exemplars(refs, self.hidden, 0)
        want = np.unique(np.r_[np.arange(refs), ids])
        slot = np.full(n, -1, np.int64)
        slot[want] = np.arange(len(want))
        kept = total = squares = None
        seen = np.zeros(n, bool)
        for rows, x in stream():
            if kept is None:
                kept, total, squares = np.empty((len(want), x.shape[1]), np.float32), 0., 0.
            hit = slot[rows] >= 0
            kept[slot[rows[hit]]] = x[hit]
            xd = x.astype(np.float64)
            total, squares = total + xd.sum(0), squares + (xd * xd).sum(0)
            seen[rows] = True
        if not seen.all():
            raise RuntimeError('the stream does not cover all training rows')
        self.parts = []
        if self.scale is not None:
            for a, b, amp in ((0, 46, 1.), (46, len(total), .5)):
                if a < b:
                    m = total[a:b] / n
                    s = np.sqrt(np.maximum(squares[a:b] / n - m * m, 0))
                    self.parts.append((a, b, m, np.maximum(s, 1e-6), amp / math.sqrt(max(1, int((s >= 1e-6).sum())))))
        radius = reference_radius(self._transform(kept[slot[np.arange(refs)]]), self.hidden)
        self.layer = RBFLayer(self._transform(kept[slot[ids]]), radius, self.gamma, self.device)
        weighted = self.weight_power > 0
        stats = SufficientStatistics(self.hidden, self.classes, per_class=weighted, device=self.device)
        for rows, x in stream():
            stats.add(self.layer(self._transform(x)), y[rows])
        self.W = stats.solve(self.lam, weights=class_weights(counts, self.weight_power) if weighted else None, float32=False)
        return self

    def predict(self, x, batch: int = 8192) -> np.ndarray:
        return np.concatenate([(self.layer(self._transform(x[a:a + batch])) @ self.W).argmax(1).cpu().numpy()
                               for a in range(0, len(x), batch)]).astype(np.int16)


def confusion(truth, pred, classes: int) -> np.ndarray:
    t, p = np.asarray(truth).reshape(-1), np.asarray(pred).reshape(-1)
    keep = t >= 0
    return np.bincount(t[keep].astype(np.int64) * classes + p[keep], minlength=classes ** 2).reshape(classes, classes)


def scene_metrics(cm: np.ndarray) -> dict:
    """Mean IoU over the classes, overall accuracy and per-class IoU, in %."""
    d = cm.diagonal()
    iou = d / np.maximum(cm.sum(0) + cm.sum(1) - d, 1)
    return dict(mIoU=100 * float(iou.mean()), OA=100 * float(d.sum() / cm.sum()), IoU=(100 * iou).round(2).tolist())


#: Readout settings of the paper (selected on Area 6 and on L004).
READOUTS = {
    ('s3dis', 'desc'): dict(gamma=.01, scale=None, weight_power=.5),
    ('s3dis', 'graph'): dict(gamma=.001, scale='rms', weight_power=.5),
    ('s3dis', 'radius'): dict(gamma=.001, scale='rms', weight_power=.5),
    ('toronto3d', 'desc'): dict(gamma=.001, scale='rms', weight_power=0.),
    ('toronto3d', 'graph'): dict(gamma=.001, scale='rms', weight_power=0.),
    ('toronto3d', 'radius'): dict(gamma=.001, scale='rms', weight_power=0.),
}
