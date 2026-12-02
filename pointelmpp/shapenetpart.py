"""ShapeNetPart data (shapenetcore_partanno_segmentation_benchmark_v0_normal) and metrics.

Shapes are read in the order of ``synsetoffset2category.txt`` and, within a
category, of their file names. Every shape is reduced to 2,048 points with a fixed
per-shape random generator (1,024 points, then 1,024 further distinct points where
the shape has them) and normalised to the unit sphere.

Splits:
    ``test``        fit on the published training and validation lists without the
                    26 shapes whose files are also in the test list (13,972 shapes);
                    evaluate on all 2,874 test shapes (the overlap-filtered split).
    ``validation``  fit on the training list (12,128 shapes); evaluate on the
                    validation list (1,870 shapes).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

POINTS = 2048
CATEGORIES = ('Airplane', 'Bag', 'Cap', 'Car', 'Chair', 'Earphone', 'Guitar', 'Knife', 'Lamp',
              'Laptop', 'Motorbike', 'Mug', 'Pistol', 'Rocket', 'Skateboard', 'Table')
PARTS = {'Airplane': [0, 1, 2, 3], 'Bag': [4, 5], 'Cap': [6, 7], 'Car': [8, 9, 10, 11],
         'Chair': [12, 13, 14, 15], 'Earphone': [16, 17, 18], 'Guitar': [19, 20, 21],
         'Knife': [22, 23], 'Lamp': [24, 25, 26, 27], 'Laptop': [28, 29],
         'Motorbike': [30, 31, 32, 33, 34, 35], 'Mug': [36, 37], 'Pistol': [38, 39, 40],
         'Rocket': [41, 42, 43], 'Skateboard': [44, 45, 46], 'Table': [47, 48, 49]}
NUM_PARTS = 50
_SEEDS = {'trainval': (1234, 101234), 'test': (101234, 201234)}


def legal_mask(category: int) -> np.ndarray:
    """Boolean mask of the parts of a category."""
    m = np.zeros(NUM_PARTS, bool)
    m[PARTS[CATEGORIES[int(category)]]] = True
    return m


def _list_ids(root: Path, name: str) -> set:
    return {v.split('/')[-1] for v in json.loads((root / 'train_test_split' / f'shuffled_{name}_file_list.json').read_text())}


def _files(root: Path, ids: set):
    rows = []
    for c, line in enumerate(l for l in (root / 'synsetoffset2category.txt').read_text().splitlines() if l.strip()):
        name, folder = line.split()
        assert name == CATEGORIES[c]
        rows += [(p, c) for p in sorted((root / folder).glob('*.txt')) if p.stem in ids]
    return rows


def _sample(n: int, first_seed: int, second_seed: int) -> np.ndarray:
    first = np.random.default_rng(first_seed).choice(n, 1024, replace=n < 1024)
    rest = np.setdiff1d(np.arange(n), np.unique(first))
    rng = np.random.default_rng(second_seed)
    if len(rest) >= 1024:
        second = rng.choice(rest, 1024, replace=False)
    else:
        second = np.concatenate([rng.permutation(rest), rng.choice(n, 1024 - len(rest), replace=True)])
    return np.concatenate([first, second])


def _load(rows, part: str):
    pts = np.empty((len(rows), POINTS, 3), np.float32)
    lab = np.empty((len(rows), POINTS), np.int32)
    for i, (path, _) in enumerate(rows):
        raw = np.loadtxt(path).astype(np.float32)
        idx = _sample(len(raw), _SEEDS[part][0] + i, _SEEDS[part][1] + i)
        xyz = raw[idx, :3].copy()
        xyz -= xyz.mean(0)
        xyz /= max(float(np.linalg.norm(xyz, axis=1).max()), 1e-12)
        pts[i], lab[i] = xyz, raw[idx, -1].astype(np.int32)
    return pts, lab, np.array([c for _, c in rows], np.int32)


SPLITS_FILE = Path(__file__).resolve().parents[1] / 'splits' / 'shapenetpart_splits.json'


def _key(path: Path) -> str:
    return f'{path.parent.name}/{path.stem}'


def _check_splits(trainval, test, overlap, is_val):
    """Check the splits derived from the dataset lists against splits/shapenetpart_splits.json."""
    if not SPLITS_FILE.exists():
        return
    s = json.loads(SPLITS_FILE.read_text())
    tv = np.array(trainval)
    assert list(tv[~overlap]) == s['test_split']['train'], 'training split differs from the published one'
    assert test == s['test_split']['test'], 'test split differs from the published one'
    assert list(tv[overlap]) == s['test_split']['excluded_from_train']
    assert list(tv[~is_val]) == s['validation_split']['train']
    assert list(tv[is_val]) == s['validation_split']['validation']


def prepare(root, cache) -> Path:
    """Sample all shapes once and store them in ``cache`` (about 0.6 GB)."""
    root, cache = Path(root), Path(cache)
    out = cache / 'shapenetpart_2048.npz'
    if out.exists():
        return out
    train, val, test = (_list_ids(root, k) for k in ('train', 'val', 'test'))
    trainval, testrows = _files(root, train | val), _files(root, test)
    assert len(trainval) == 13998 and len(testrows) == 2874, (len(trainval), len(testrows))
    tv, te = _load(trainval, 'trainval'), _load(testrows, 'test')
    test_paths = {p for p, _ in testrows}
    overlap = np.array([p in test_paths for p, _ in trainval])
    is_val = np.array([p.stem in val for p, _ in trainval])
    _check_splits([_key(p) for p, _ in trainval], [_key(p) for p, _ in testrows], overlap, is_val)
    cache.mkdir(parents=True, exist_ok=True)
    np.savez(out, trainval_points=tv[0], trainval_labels=tv[1], trainval_categories=tv[2],
             test_points=te[0], test_labels=te[1], test_categories=te[2],
             overlap=overlap, is_val=is_val,
             trainval_files=np.array([f'{p.parent.name}/{p.name}' for p, _ in trainval]))
    return out


def split(cache_file, name: str):
    """(train_points, train_labels, train_cats, eval_points, eval_labels, eval_cats)."""
    d = np.load(cache_file)
    x, y, c = d['trainval_points'], d['trainval_labels'], d['trainval_categories']
    if name == 'test':
        keep = ~d['overlap']
        assert keep.sum() == 13972
        return x[keep], y[keep], c[keep], d['test_points'], d['test_labels'], d['test_categories']
    if name == 'validation':
        v = d['is_val']
        assert v.sum() == 1870
        return x[~v], y[~v], c[~v], x[v], y[v], c[v]
    raise ValueError(name)


def part_miou(labels, preds, cats) -> dict:
    """Class, instance and present-only instance mIoU over shapes.

    Instance mIoU averages the IoU of the legal parts of each shape, counting a part
    absent from both prediction and ground truth as 1, then averages over shapes;
    present-only averages over the parts present in the shape; class mIoU averages
    the instance scores within each category, then over categories.
    """
    inst, pres, groups = [], [], {}
    for y, p, c in zip(labels, preds, cats):
        name = CATEGORIES[int(c)]
        a, b = [], []
        for k in PARTS[name]:
            gt, pr = y == k, p == k
            u = np.count_nonzero(gt | pr)
            v = float(np.count_nonzero(gt & pr) / u) if u else 1.
            a.append(v)
            if gt.any():
                b.append(v)
        inst.append(float(np.mean(a)))
        pres.append(float(np.mean(b)))
        groups.setdefault(name, []).append(inst[-1])
    return dict(class_mIoU=float(np.mean([np.mean(v) for v in groups.values()])),
                instance_mIoU=float(np.mean(inst)),
                present_mIoU=float(np.mean(pres)),
                per_category={k: float(np.mean(v)) for k, v in groups.items()})
