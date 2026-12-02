"""Exact updates of PointELM++ on ShapeNetPart (overlap-filtered test split).

--mode stages      The labelled set grows from 10% to 100% of the training shapes in
                   six stages (10, 20, 40, 60, 80, 100%, in a seeded random order,
                   rounded down to multiples of four shapes).
                   The nodes are selected from the first stage and then fixed; each
                   stage is added to (G, B) by the exact update. At the end the
                   predictions are compared with a single fit on all shapes.
--mode categories  Stage 1 labels the eight categories with even index (group A),
                   stage 2 only the other eight (group B). Variants: the stage-1 model;
                   the exact update with the stage-1 nodes; the update extended by
                   1,024 balanced nodes selected from stage 2, whose rows and columns
                   of G contain stage-2 data only (stage 1 is not revisited); and the
                   joint fit of the same 2,048 nodes on all shapes.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pointelmpp import FrozenEncoder, RBFLayer, SufficientStatistics, set_exact_math  # noqa: E402
from pointelmpp import shapenetpart as sp  # noqa: E402
from pointelmpp.pipeline import Timer, accumulate, evaluate, select_nodes  # noqa: E402

FRACTIONS = (.1, .2, .4, .6, .8, 1.)
GROUP_A = tuple(range(0, 16, 2))


def pct(m):
    return {k: round(100 * m[k], 2) for k in ('class_mIoU', 'instance_mIoU', 'present_mIoU')}


def stages(a, enc, tx, ty, tc, ex, ey, ec):
    order = np.random.default_rng(76123 + a.seed).permutation(len(tx))
    # stage sizes are multiples of the accumulation batch (4 shapes), so that the update
    # adds exactly the same terms as the single fit
    cuts = [int(len(tx) * f) // 4 * 4 for f in FRACTIONS[:-1]] + [len(tx)]
    first = order[:cuts[0]]
    centers, radius, _ = select_nodes(enc, tx[first], ty[first], tc[first], a.nodes)
    layer = RBFLayer(centers, radius, a.gamma)
    stats, T, rows, prev = SufficientStatistics(a.nodes, sp.NUM_PARTS), Timer(), [], 0
    for cut in cuts:
        new = order[prev:cut]
        with T(f'update_{cut}'):
            # exact update: G_t = G_{t-1} + Phi_t^T Phi_t, B_t = B_{t-1} + Phi_t^T Y_t
            accumulate(enc, layer, tx[new], ty[new], tc[new], stats=stats, log_every=0)
            W = stats.solve(a.lam)
        pred, m = evaluate(enc, layer, {'W': (a.nodes, W)}, ex, ey, ec)
        rows.append(dict(shapes=cut, fraction=cut / len(tx), **pct(m['W']), update_seconds=T.t[f'update_{cut}']))
        print(json.dumps(rows[-1]), flush=True)
        prev = cut
    with T('single_fit'):
        joint = accumulate(enc, layer, tx[order], ty[order], tc[order], log_every=0)
        Wj = joint.solve(a.lam)
    pj, mj = evaluate(enc, layer, {'W': (a.nodes, Wj)}, ex, ey, ec)
    same = int((pj['W'] != pred['W']).sum())
    print(f'points whose prediction differs from a single fit: {same}', flush=True)
    return dict(stages=rows, single_fit=pct(mj['W']), differing_points=same,
                max_abs_weight_difference=float((W - Wj).abs().max()), seconds=T.t)


def group_scores(m_shapes, labels, preds, cats):
    out = {}
    for g, members in (('A', GROUP_A), ('B', tuple(i for i in range(16) if i not in GROUP_A))):
        sel = np.isin(cats, members)
        out[g] = pct(sp.part_miou(labels[sel], preds[sel], cats[sel]))
    return out


def categories(a, enc, tx, ty, tc, ex, ey, ec):
    A, B = np.isin(tc, GROUP_A), ~np.isin(tc, GROUP_A)
    ca, radius, _ = select_nodes(enc, tx[A], ty[A], tc[A], a.nodes)
    cb, _, _ = select_nodes(enc, tx[B], ty[B], tc[B], a.nodes)
    n = a.nodes
    layer = RBFLayer(np.concatenate([ca, cb]), radius, a.gamma)
    # For computation, one pass per stage accumulates the statistics of all 2n nodes;
    # each variant uses only the blocks that would be available to it.
    s1 = accumulate(enc, layer, tx[A], ty[A], tc[A])
    s2 = accumulate(enc, layer, tx[B], ty[B], tc[B])
    G1, B1, G2, B2 = s1.G, s1.B, s2.G, s2.B

    def solve(G, Bm):
        st = SufficientStatistics(len(G), sp.NUM_PARTS)
        st.G, st.B = G.clone(), Bm.clone()
        return st.solve(a.lam)

    Ge, Be = G2.clone(), B2.clone()
    Ge[:n, :n] += G1[:n, :n]
    Be[:n] += B1[:n]
    weights = {'stage1': (n, solve(G1[:n, :n], B1[:n])),
               'exact_update_stage1_nodes': (n, solve(G1[:n, :n] + G2[:n, :n], B1[:n] + B2[:n])),
               'plus_stage2_nodes': (2 * n, solve(Ge, Be)),
               'joint_fit': (2 * n, solve(G1 + G2, B1 + B2))}
    preds, _ = evaluate(enc, layer, weights, ex, ey, ec)
    res = {k: group_scores(None, ey, p, ec) for k, p in preds.items()}
    for k, v in res.items():
        print(k, json.dumps(v), flush=True)
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data', required=True)
    ap.add_argument('--cache', default='cache')
    ap.add_argument('--mode', choices=('stages', 'categories'), default='stages')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--nodes', type=int, default=1024)
    ap.add_argument('--gamma', type=float, default=1e-3)
    ap.add_argument('--lam', type=float, default=1e-4)
    ap.add_argument('--out', default='results')
    a = ap.parse_args()
    set_exact_math()
    tx, ty, tc, ex, ey, ec = sp.split(sp.prepare(a.data, a.cache), 'test')
    enc = FrozenEncoder(a.seed).cuda()
    res = (stages if a.mode == 'stages' else categories)(a, enc, tx, ty, tc, ex, ey, ec)
    out = Path(a.out) / f'incremental_{a.mode}' / f'seed{a.seed}'
    out.mkdir(parents=True, exist_ok=True)
    json.dump(dict(vars(a), results=res), open(out / 'results.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
