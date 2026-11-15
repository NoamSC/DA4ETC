#!/usr/bin/env python
"""Reviewer item b2: weekly maintenance on destination-prefix WEAK labels (label-free after ECH), run exactly as MEDIC's
network arms (lab_labels_nettrain.py) except for where the labels come from.

Labels: every flow of the week-u recording pool (the dense pool MEDIC records from) whose destination /24 (/48) is an
unambiguous key of the week-16 map (scripts/anatomy/p21_weak_labels.py: >= 5 training flows, majority share >= 0.9) gets
that key's majority app. The operator samples B labels a week, split equally over the weak classes (water-filling: a
class with fewer covered flows gives its share to the rest), seeded per (seed, week). B = MEDIC's labels/wk at the
matched point (889 = K5 S1; 94,314 = K1000 S1; 196,137 = K1000 S4, the 88% headline).
--labels true: the SAME selected rows with their SNI labels (separates label error from what the prefix map selects).

Everything else is MEDIC's: bank = week-16 source rows (150/app, true labels, training week) + all weak recordings from
weeks <= w-1 (lag 1, accumulated); method ft (from the week-16 checkpoint, lr 1e-4) or scratch (random init, 30 epochs),
same HP / early stopping / class-balanced sampling; evaluation = week w's standard eval rows, all-180 macro-F1 under the
priors of lab_labels_nettrain.f1_priors (headline w16_frozen, as R1).

RUN:  python scripts/analysis/weak_label_nettrain.py --method scratch --budget 196137 --seed 0 --weeks 41,42
OUT:  results/critics_repro/lab_labels/points_weak/<tag>/w<week>.json  (one file per eval week; p21 --analyze aggregates)
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts/analysis'))
sys.path.insert(0, str(ROOT / 'scripts/anatomy'))
import lab_labels_nettrain as NT          # noqa: E402 (imports lab_labels_grid: env + paths)
import numpy as np                        # noqa: E402
import torch                              # noqa: E402

G = NT.G
OUT = G.BASE / 'points_weak'


def waterfill(n, B):
    """Equal split of B over classes with n[i] available flows each."""
    a = np.zeros(len(n), np.int64)
    rem_b, rem_k = int(B), len(n)
    for i in np.argsort(n, kind='stable'):
        a[i] = min(int(n[i]), rem_b // max(rem_k, 1))
        rem_b -= a[i]
        rem_k -= 1
    return a


def select_weak(weeks, budget, seed, key, kind):
    import p21_weak_labels as W
    rec = {}
    for u in weeks:
        wl = W.weak_tls(u, key, kind)
        tl = G.lab_dense(u)
        assert len(wl) == len(tl)
        assert np.array_equal(np.load(f'{W.CD}/tls/{u:02d}.npz')['label'].astype(np.int64), tl), 'p21 cache order'
        cls = np.unique(wl[wl >= 0])
        by = [np.where(wl == c)[0] for c in cls]
        alloc = waterfill(np.array([len(b) for b in by]), budget)
        rng = np.random.default_rng([seed, u, 9001])
        rows = [b[rng.choice(len(b), k, replace=False)] for b, k in zip(by, alloc) if k > 0]
        r = np.concatenate(rows) if rows else np.empty(0, np.int64)
        rec[u] = (r, wl[r], tl[r])
    return rec


def run(method, budget, seed, labels, key, kind, weeks, device, epoch_mult):
    tag = (method if epoch_mult == 1.0 else f"{method}_ep{int(round(NT.BASE_HP[method]['epochs'] * epoch_mult))}")
    tag = f'{tag}__{labels}_{key}-{kind}_B{budget}_s{seed}'
    NT.HP[method] = dict(NT.BASE_HP[method], epochs=int(round(NT.BASE_HP[method]['epochs'] * epoch_mult)))
    od = OUT / tag
    od.mkdir(parents=True, exist_ok=True)
    todo = [w for w in weeks if not (od / f'w{w}.json').exists()]
    if not todo:
        print('all weeks exist', od); return
    ctx = G.Ctx(pool='dense')                 # same source rows (seed 1, 150/app) and BBSE-val rows as MEDIC
    src = ctx.src_rows['all']
    e16 = G.eidx_dense(G.REF)
    rec = select_weak([u for u in G.ALL_WEEKS if u <= max(todo) - 1], budget, seed, key, kind)
    vp, vf, vy = NT.gather([(G.REF, e16[ctx.val_rows])])
    for w in todo:
        t0 = time.time()
        parts = [(G.REF, e16[src])] + [(u, r) for u, (r, _, _) in sorted(rec.items()) if u <= w - 1 and len(r)]
        ppi, fs, ytrue = NT.gather(parts)
        ysrc = G.lab(G.REF)[src]
        ywk = [wl if labels == 'weak' else tl for u, (r, wl, tl) in sorted(rec.items()) if u <= w - 1 and len(r)]
        y = np.concatenate([ysrc] + ywk).astype(np.int64)
        assert len(y) == len(ytrue) and np.array_equal(ytrue[:len(ysrc)], ysrc)
        nrec = len(y) - len(ysrc)
        prec = float((y[len(ysrc):] == ytrue[len(ysrc):]).mean()) if nrec else float('nan')
        model = NT.fresh_model(device, seed) if method == 'scratch' else NT.load_source(device)
        model = model.to(device)
        hist = NT.train(model, method, ppi, fs, y, device, seed)
        ev = G.eidx_dense(w)
        ep, ef, ey = NT.gather([(w, ev)])
        f1 = NT.f1_priors(NT.logits_of(model, ep, ef, device), ey, y, NT.logits_of(model, vp, vf, device), vy)
        lpw = [len(rec[u][0]) for u in rec if u <= w - 1]
        res = dict(week=w, tag=tag, method=method, labels=labels, key=key, kind=kind, budget=budget, seed=seed,
                   f1=f1, bank=int(len(y)), bank_recorded=int(nrec), bank_weak_precision=prec,
                   labels_per_week_mean=float(np.mean(lpw)), weak_classes_last_week=int(len(np.unique(rec[w - 1][1]))),
                   apps_in_bank=int(len(np.unique(y))), epochs=len(hist),
                   best_epoch=int(np.argmax([h['val_acc'] for h in hist]) + 1), hp=NT.HP[method],
                   sec=round(time.time() - t0, 1), gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu',
                   hist=hist)
        json.dump(res, open(od / f'.w{w}.tmp', 'w'), indent=1)
        os.replace(od / f'.w{w}.tmp', od / f'w{w}.json')
        print(f'[{tag} w{w}] bank={len(y)} prec={prec:.3f} F1 frozen={f1["w16_frozen"]:.4f} none={f1["none"]:.4f} '
              f'epochs={len(hist)} ({time.time() - t0:.0f}s)', flush=True)
        del model
        torch.cuda.empty_cache()


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--method', choices=['ft', 'scratch'], required=True)
    ap.add_argument('--budget', type=int, required=True)
    ap.add_argument('--seed', default='0', help='one seed or a comma list (run sequentially)')
    ap.add_argument('--labels', choices=['weak', 'true'], default='weak')
    ap.add_argument('--key', default='pfx')
    ap.add_argument('--kind', default='unamb')
    ap.add_argument('--epoch_mult', type=float, default=1.0)
    ap.add_argument('--weeks', default=','.join(str(w) for w in G.FQ_WEEKS))
    a = ap.parse_args()
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    for sd in [int(x) for x in a.seed.split(',')]:
        run(a.method, a.budget, sd, a.labels, a.key, a.kind, [int(x) for x in a.weeks.split(',')], dev, a.epoch_mult)
