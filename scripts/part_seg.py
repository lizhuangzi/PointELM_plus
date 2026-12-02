"""Fit and evaluate PointELM++ on ShapeNetPart.

One pass over the training shapes accumulates the statistics of the largest
budget; every smaller budget in --nodes is solved from its leading block.

Example (main configuration, test split, seed 0):
    python scripts/part_seg.py --data /path/to/shapenetcore_partanno_segmentation_benchmark_v0_normal \
        --split test --seed 0 --nodes 1024
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pointelmpp import FrozenEncoder, RBFLayer, set_exact_math  # noqa: E402
from pointelmpp import shapenetpart as sp  # noqa: E402
from pointelmpp.pipeline import Timer, accumulate, evaluate, select_nodes  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data', required=True, help='ShapeNetPart root (shapenetcore_partanno_segmentation_benchmark_v0_normal)')
    ap.add_argument('--cache', default='cache', help='folder for the sampled 2,048-point shapes')
    ap.add_argument('--split', choices=('test', 'validation'), default='test')
    ap.add_argument('--seed', type=int, default=0, help='seed of the random encoder')
    ap.add_argument('--nodes', type=int, nargs='+', default=[1024], help='budgets H (nested)')
    ap.add_argument('--gamma', type=float, default=1e-3)
    ap.add_argument('--lam', type=float, default=1e-4)
    ap.add_argument('--layers', type=int, default=2)
    ap.add_argument('--k', type=int, default=80)
    ap.add_argument('--channels', type=int, default=1024)
    ap.add_argument('--no-context', action='store_true')
    ap.add_argument('--out', default='results')
    ap.add_argument('--save-predictions', action='store_true')
    a = ap.parse_args()

    set_exact_math()
    data = sp.prepare(a.data, a.cache)
    tx, ty, tc, ex, ey, ec = sp.split(data, a.split)
    print(f'{a.split}: {len(tx)} training shapes, {len(ex)} evaluation shapes', flush=True)
    enc = FrozenEncoder(a.seed, a.layers, a.k, a.channels, context=not a.no_context).cuda()
    T, H = Timer(), max(a.nodes)
    torch.cuda.reset_peak_memory_stats()
    with T('select'):
        centers, radius, idx = select_nodes(enc, tx, ty, tc, H)
    parts = np.unique(ty.reshape(-1)[idx])
    print(f'{H} nodes reach {len(parts)} of {len(np.unique(ty))} parts; radius {radius:.6g}', flush=True)
    layer = RBFLayer(centers, radius, a.gamma)
    with T('accumulate'):
        stats = accumulate(enc, layer, tx, ty, tc)
    weights = {}
    with T('solve'):
        for h in sorted(a.nodes):
            weights[f'H{h}'] = (h, stats.solve(a.lam, h))
    fit_mem = torch.cuda.max_memory_allocated()
    with T('evaluate'):
        preds, metrics = evaluate(enc, layer, weights, ex, ey, ec)

    out = Path(a.out) / a.split / f'seed{a.seed}'
    out.mkdir(parents=True, exist_ok=True)
    for k, m in metrics.items():
        print(f'{k}: class {100 * m["class_mIoU"]:.2f}  instance {100 * m["instance_mIoU"]:.2f}  '
              f'present {100 * m["present_mIoU"]:.2f}', flush=True)
        if a.save_predictions:
            np.save(out / f'pred_{k}.npy', preds[k])
    fit_s = T.t['select'] + T.t['accumulate'] + T.t['solve']
    json.dump(dict(vars(a), radius=radius, parts_reached=int(len(parts)), metrics=metrics, seconds=T.t,
                   fit_seconds=fit_s, fit_peak_gpu_bytes=fit_mem, date=time.strftime('%Y-%m-%d')),
              open(out / 'results.json', 'w'), indent=1)
    print(f'fit {fit_s / 60:.1f} min, peak GPU {fit_mem / 2**30:.2f} GiB; results in {out}', flush=True)


if __name__ == '__main__':
    main()
