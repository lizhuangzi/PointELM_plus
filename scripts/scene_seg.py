"""Scene segmentation with PointELM++ on S3DIS (test Area 5) and Toronto-3D (test tile L002).

Examples (paper settings):
    python scripts/scene_seg.py --dataset s3dis --data /path/to/s3dis --features desc --budget 1500000
    python scripts/scene_seg.py --dataset s3dis --data /path/to/s3dis --features graph --seed 0 --budget 300000
    python scripts/scene_seg.py --dataset toronto3d --data /path/to/Toronto_3D --features graph --seed 0

``--features``: desc (46 geometric descriptors), graph (descriptors + random graph features) or
radius (descriptors + random features of three radii). ``--nodes random --no-class-weights`` gives
the readout of PointELM. The descriptors are computed on the CPU and dominate the run time.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pointelmpp import scenes as sc  # noqa: E402
from pointelmpp import set_exact_math  # noqa: E402


def training_stream(a, cfg):
    """(labels, stream) of the labelled training voxels; rows are numbered as in the sampling plan."""
    units = []  # (loader, voxel ids, rows)
    if a.dataset == 's3dis':
        plan = sc.s3dis_plan(a.data)
        rows = sc.nested_budget(len(plan['labels']), a.budget) if a.budget < len(plan['labels']) else np.arange(a.budget)
        room, voxel, y = plan['room_ids'][rows], plan['voxel_ids'][rows], plan['labels'][rows]
        for i in np.unique(room):
            r = np.flatnonzero(room == i)
            units.append((lambda name=plan['rooms'][i]: sc.load_s3dis_room(a.data, name), voxel[r], r))
    else:
        clouds = {n: sc.load_toronto_tile(a.data, n) for n in ('L001', 'L003', 'L004')}
        labels = {n: v.labels[v.representatives] for n, v in clouds.items()}
        plan, start, y = sc.toronto_plan(labels), 0, []
        for n, ids in plan.items():
            units.append((lambda n=n: clouds[n], ids, np.arange(start, start + len(ids))))
            y.append(labels[n][ids])
            start += len(ids)
        y = np.concatenate(y)
    cache = []

    def stream():
        if cache:
            yield from cache
            return
        for j, (load, ids, rows_) in enumerate(units):
            v = load()
            slot = np.full(len(v.coord), -1, np.int64)
            slot[ids] = rows_
            for q, x in sc.scene_features(v, cfg, a.features, a.seed, ids):
                if a.features != 'graph':  # the graph features of 1.5M voxels do not fit in memory
                    cache.append((slot[q], x))
                yield slot[q], x
            print(f'  training features {j + 1}/{len(units)}', flush=True)
    return y, stream


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--dataset', choices=('s3dis', 'toronto3d'), required=True)
    ap.add_argument('--data', required=True, help='S3DIS in the Pointcept layout, or the folder with L001.ply ... L004.ply')
    ap.add_argument('--features', choices=('desc', 'graph', 'radius'), default='desc')
    ap.add_argument('--seed', type=int, default=0, help='seed of the random features')
    ap.add_argument('--budget', type=int, default=1_500_000, help='labelled voxels (S3DIS: 30000, 300000 or 1500000)')
    ap.add_argument('--hidden', type=int, default=1024)
    ap.add_argument('--nodes', choices=('balanced', 'random'), default='balanced')
    ap.add_argument('--no-class-weights', action='store_true')
    ap.add_argument('--out', default='results')
    a = ap.parse_args()
    set_exact_math()
    if a.dataset == 'toronto3d' and a.budget != 1_500_000:
        ap.error('Toronto-3D uses 1,500,000 labelled voxels')
    cfg = sc.S3DIS if a.dataset == 's3dis' else sc.TORONTO
    settings = dict(sc.READOUTS[a.dataset, a.features], hidden=a.hidden, nodes=a.nodes)
    if a.no_class_weights:
        settings['weight_power'] = 0.
    t = time.perf_counter()
    y, stream = training_stream(a, cfg)
    model = sc.SceneReadout(cfg.classes, **settings).fit(stream, y)
    fit_s = time.perf_counter() - t
    print(f'fitted on {len(y)} labelled voxels in {fit_s:.0f} s', flush=True)

    out = Path(a.out) / a.dataset / f'{a.features}_b{a.budget}_H{a.hidden}_{a.nodes}{"_noweights" if a.no_class_weights else ""}_seed{a.seed}'
    out.mkdir(parents=True, exist_ok=True)
    names = sc.s3dis_rooms(a.data, (5,)) if a.dataset == 's3dis' else ['L002']
    cm = np.zeros((cfg.classes, cfg.classes), np.int64)
    t = time.perf_counter()
    for i, name in enumerate(names):
        v = sc.load_s3dis_room(a.data, name) if a.dataset == 's3dis' else sc.load_toronto_tile(a.data, name)
        pred = np.full(len(v.coord), -1, np.int16)
        for q, x in sc.scene_features(v, cfg, a.features, a.seed):
            pred[q] = model.predict(x)
        assert (pred >= 0).all()
        cm += sc.confusion(v.labels, pred[v.inverse], cfg.classes)
        np.save(out / (name.replace('/', '__') + '.npy'), pred)
        print(f'  {i + 1}/{len(names)} {name}: running mIoU {sc.scene_metrics(cm)["mIoU"]:.2f}', flush=True)
    m = sc.scene_metrics(cm)
    print(f'{a.dataset} {a.features} seed {a.seed}: mIoU {m["mIoU"]:.2f}  OA {m["OA"]:.2f}')
    json.dump(dict(vars(a), settings=settings, metrics=m, fit_seconds=fit_s, test_seconds=time.perf_counter() - t,
                   confusion=cm.tolist()), open(out / 'results.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
