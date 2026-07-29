#!/usr/bin/env python
"""FS-Net detection-triggered retrain row for tab:maint (MFWDD-style, mfwdd2024).

Mirrors the multimodal Row 2 in compute_empty_maint_cells.py, but on the FS-Net
backbone and WITHOUT the aging-profile interpolation the multimodal version needed:
FS-Net has real frozen forward inference for every week, so a head fit at a fire
week is applied DIRECTLY to each later week's real embeddings (the head ages on
genuine data, no synthetic decay).

Detector (MFWDD-style, unsupervised feature-drift): on FS-Net's frozen 256-d
embeddings, for every class present at both the reference week (16) and the test
week (Ntrue>=30 in the 10% subsample, by TRUE label), compute the per-feature
1-Wasserstein distance between the reference and test embedding distributions,
weighted by that class's classifier feature importance w_c = |classifier.weight[c]|
(the per-class analogue of MFWDD's feature-weighted drift). Aggregate to a global
per-week signal g(w) = mean over present classes. Fire a full retrain on rising
crossings of g over a quiet-baseline threshold (6 lowest weeks, mean + n_sigma*std),
always including week 17 (initial deploy) -- identical firing rule to the
multimodal mfwdd_fire_weeks(n_sigma=1).

Maintenance: at each fire week r, fit the SAME cold LR oracle head used by the
FS-Net weekly-retrain oracle (fsnet_head_at: 150 rows/class, seeds {1,2}); hold it
forward, applying it to each week's embeddings until the next fire. all-180 macro-F1
(P2), whole = weeks 17-52, FQ = weeks 41-52, gap-closed vs FS-Net static (0.534) /
weekly-retrain oracle (0.816). Per-week resample bootstrap std (B=1000), matching
the FS-Net column convention (fsnet_table3_assemble.py).

Label budget: each fire is one full weekly retrain; FS-Net weekly retrain = 474,732
labels/yr over 36 weeks => 13,187 labels per retrain. Reported as #fires * 13,187.

CPU-only. OUT: results/critics_repro/fsnet_mfwdd_row.json
"""
import os
import sys
import json
from pathlib import Path

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
           'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_v, '1')

import numpy as np
import torch
from scipy.stats import wasserstein_distance

ROOT = Path('/home/anatbr/students/noamshakedc/da4etc')
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts/analysis'))

import compute_empty_maint_cells as ce          # noqa: E402  (p2, fsnet_head_at, load_fsnet_week, WEEKS, N)

N = ce.N
WEEKS = ce.WEEKS
REF_WEEK = 16
N_MIN = 30
FS_STATIC_FQ = ce.FS_STATIC_FQ      # 0.534
FS_RETRAIN_FQ = ce.FS_RETRAIN_FQ    # 0.816
FSNET_DIR = ce.FSNET_DIR
CKPT = ROOT / 'exps/cesnet_fsnet_src16/week_16/weights/best_model.pth'
WEEKLY_RETRAIN_LABELS = 474732      # FS-Net weekly-retrain oracle labels/yr
PER_RETRAIN = WEEKLY_RETRAIN_LABELS / len(WEEKS)


def classifier_importance():
    ck = torch.load(CKPT, map_location='cpu', weights_only=False)
    W = ck['model_state_dict']['classifier.weight'].cpu().numpy()   # (180, 256)
    return np.abs(W)


def emb_by_class(week):
    z = np.load(FSNET_DIR / f'WEEK-2022-{week:02d}.npz')
    emb = z['embeddings']
    lab = z['true_labels'][z['embedding_indices']]
    return emb, lab


def mfwdd_signal(imp):
    """Per-week global MFWDD-style feature-weighted embedding-drift signal."""
    ref_emb, ref_lab = emb_by_class(REF_WEEK)
    ref_by = {c: ref_emb[ref_lab == c] for c in range(N)
              if (ref_lab == c).sum() >= N_MIN}
    g = {}
    for w in WEEKS:
        emb, lab = emb_by_class(w)
        drifts = []
        for c, Rc in ref_by.items():
            Tc = emb[lab == c]
            if len(Tc) < N_MIN:
                continue
            wc = imp[c]
            sw = wc.sum()
            if sw <= 0:
                continue
            # per-feature 1-Wasserstein, importance-weighted mean over 256 dims.
            d = 0.0
            for i in range(Rc.shape[1]):
                d += wc[i] * wasserstein_distance(Rc[:, i], Tc[:, i])
            drifts.append(d / sw)
        g[w] = float(np.mean(drifts)) if drifts else np.nan
    return g


def fire_weeks(g, n_sigma=1.0):
    ws = [w for w in WEEKS if np.isfinite(g[w])]
    gv = np.array([g[w] for w in ws])
    base = np.sort(gv)[:6]
    thr = base.mean() + n_sigma * base.std()
    fired = gv > thr
    edges = [ws[t] for t in range(len(ws))
             if fired[t] and (t == 0 or not fired[t - 1])]
    # always retrain at initial deploy (week 17)
    rweeks = sorted(set([WEEKS[0]] + [w for w in edges if w in WEEKS]))
    return rweeks, edges, float(thr)


def held_forward(rweeks, seeds=(1, 2)):
    heads = {r: ce.fsnet_head_at(r, seeds=seeds) for r in rweeks}
    curve = {}
    week_curve_seeds = {}
    for w in WEEKS:
        r = max([rw for rw in rweeks if rw <= w], default=rweeks[0])
        emb, lab = ce.load_fsnet_week(w)
        f1s = [ce.p2(lab, clf.predict(emb)) for clf in heads[r]]
        curve[w] = float(np.mean(f1s))
        week_curve_seeds[w] = f1s
    return curve


def main():
    imp = classifier_importance()
    print('computing MFWDD-style feature-drift signal ...', flush=True)
    g = mfwdd_signal(imp)
    rweeks, edges, thr = fire_weeks(g, n_sigma=1.0)
    print(f'g(w): ' + ' '.join(f'{w}:{g[w]:.3f}' for w in WEEKS))
    print(f'threshold={thr:.4f}  crossings={edges}  retrain_weeks={rweeks}')

    curve = held_forward(rweeks)
    ws = [w for w in WEEKS if np.isfinite(curve[w])]
    fqws = [w for w in ws if w >= 41]
    whole = float(np.mean([curve[w] for w in ws]))
    fq = float(np.mean([curve[w] for w in fqws]))
    gap = (fq - FS_STATIC_FQ) / (FS_RETRAIN_FQ - FS_STATIC_FQ)

    rng = np.random.default_rng(0)
    wv = np.array([curve[w] for w in ws]); fv = np.array([curve[w] for w in fqws])
    whole_std = float(np.array([rng.choice(wv, len(wv), True).mean()
                                for _ in range(1000)]).std())
    fq_std = float(np.array([rng.choice(fv, len(fv), True).mean()
                             for _ in range(1000)]).std())

    labels = int(round(len(rweeks) * PER_RETRAIN))
    labels_per_app = round(labels / N)
    print(f'\nFS-Net MFWDD detection-triggered retrain:')
    print(f'  retrains/yr {len(rweeks)}  labels {labels:,} ({labels_per_app}/app)')
    print(f'  whole {whole:.3f}+-{whole_std:.3f}  FQ {fq:.3f}+-{fq_std:.3f}  '
          f'gap {gap*100:+.1f}%')

    out = dict(backbone='fsnet', detector='mfwdd_style_feature_weighted_wasserstein',
               n_sigma=1.0, threshold=thr, retrain_weeks=rweeks, crossings=edges,
               anchors=dict(static_fq=FS_STATIC_FQ, oracle_fq=FS_RETRAIN_FQ),
               labels=labels, labels_per_app=labels_per_app, n_apps=N,
               per_retrain=PER_RETRAIN,
               whole=whole, whole_std=whole_std, fq=fq, fq_std=fq_std,
               gap_closed=float(gap),
               signal={str(w): (None if not np.isfinite(g[w]) else g[w]) for w in WEEKS},
               curve={str(w): curve[w] for w in ws})
    outp = ROOT / 'results/critics_repro/fsnet_mfwdd_row.json'
    outp.parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(outp, 'w'), indent=2)
    print(f'saved {outp}')


if __name__ == '__main__':
    main()
