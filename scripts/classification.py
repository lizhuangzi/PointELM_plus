"""Object classification with PointELM++ on ModelNet40 and ScanObjectNN.

Examples (paper settings):
    python scripts/classification.py --dataset modelnet40 --data /path/to/modelnet40_ply_hdf5_2048 --seeds 0 1 2
    python scripts/classification.py --dataset scanobjectnn --data /path/to/h5_files \
        --variant OBJ_BG --seeds 1234 1235 1236

``--check-pinv`` also computes the pseudoinverse of the full activation matrix (the
readout of PointELM) and reports how many test predictions agree with the ridge
solution from the sufficient statistics.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pointelmpp import set_exact_math  # noqa: E402
from pointelmpp import classification as cls  # noqa: E402


def pinv_agreement(extras, pred, batch=4096):
    layer, x, y, q = extras['layer'], extras['features'], extras['labels'], extras['test_features']
    phi = torch.cat([layer(x[at:at + batch]) for at in range(0, len(x), batch)])
    t = torch.nn.functional.one_hot(torch.as_tensor(y, device=phi.device), int(y.max()) + 1).double() * 2 - 1
    W = torch.linalg.pinv(phi) @ t
    ref = cls.predict(layer, W, q)
    return float(np.mean(ref == pred))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--dataset', choices=('modelnet40', 'scanobjectnn'), required=True)
    ap.add_argument('--data', required=True, help='modelnet40_ply_hdf5_2048 folder, or the ScanObjectNN h5_files folder')
    ap.add_argument('--variant', choices=tuple(cls.SCANOBJECTNN), default='OBJ_BG')
    ap.add_argument('--seeds', type=int, nargs='+', default=None,
                    help='encoder seeds (default: 0 1 2 for ModelNet40, 1234 1235 1236 for ScanObjectNN)')
    ap.add_argument('--check-pinv', action='store_true')
    ap.add_argument('--out', default='results')
    a = ap.parse_args()
    set_exact_math()
    seeds = a.seeds or ([0, 1, 2] if a.dataset == 'modelnet40' else [1234, 1235, 1236])
    name = a.dataset if a.dataset == 'modelnet40' else f'scanobjectnn_{a.variant}'
    out = Path(a.out) / name
    out.mkdir(parents=True, exist_ok=True)
    runs = {}
    for s in seeds:
        start = time.perf_counter()
        with torch.inference_mode():
            if a.dataset == 'modelnet40':
                m, pred, extras = cls.modelnet40(a.data, s)
            else:
                m, pred, extras = cls.scanobjectnn(a.data, a.variant, s)
            m['seconds'] = time.perf_counter() - start
            if a.check_pinv:
                m['agreement_with_pinv'] = pinv_agreement(extras, pred)
        np.save(out / f'pred_seed{s}.npy', pred)
        runs[s] = m
        print(f'{name} seed {s}: ' + '  '.join(f'{k} {v:.4f}' for k, v in m.items()), flush=True)
    mean = {k: float(np.mean([r[k] for r in runs.values()])) for k in ('OA', 'AA')}
    print(f'{name} mean over seeds {seeds}: OA {mean["OA"]:.2f}  AA {mean["AA"]:.2f}', flush=True)
    json.dump(dict(dataset=a.dataset, variant=a.variant if a.dataset == 'scanobjectnn' else None,
                   runs={str(k): v for k, v in runs.items()}, mean=mean, date=time.strftime('%Y-%m-%d')),
              open(out / 'results.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
