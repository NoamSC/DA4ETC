#!/usr/bin/env python
"""
Temporal decay of FROZEN-embedder linear separability — the centerpiece evidence for
"why does the frozen embedder work on CESNET but not the closed-world set?".

For each forward window/week, train a transductive oracle linear head on that
window's OWN frozen embeddings (disjoint 60/40 split) and report held-out macro-F1
(= the best a linear head could do on the frozen features there), alongside the
deployed head's macro-F1 on the same rows. If the frozen embedder GENERALIZES, the
oracle probe stays high across time; if its features are narrow/day-specific, the
probe decays with time-since-source and/or drops at a domain boundary.

Datasets: closed-world (early/quarter panels) + CESNET (Week-1 / Week-16).
Output: results/allot_maintenance/separability_over_time.json  (+ printed curves)
"""
import glob, os, json
from pathlib import Path
import numpy as np
import warnings
warnings.filterwarnings('ignore')
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

ROOT = Path('/home/anatbr/students/noamshakedc/da4etc')
MIN_PER, TRAIN_FRAC = 8, 0.6

SOURCES = {
    'CW_early':  dict(inf='exps/allot_multimodal/early_eq/inference', pat='window_*.npz',
                      ref=1, deg=23, kind='allot'),
    'CW_quarter':dict(inf='exps/allot_multimodal/quarter_eq/inference', pat='window_*.npz',
                      ref=13, deg=23, kind='allot'),
    'CESNET_w16':dict(inf='results/inference_auditfix/week_16_vanilla_bs64', pat='WEEK-2022-*.npz',
                      ref=16, deg=None, kind='cesnet'),
    'CESNET_w1': dict(inf='results/inference_auditfix/week_1_vanilla_bs64', pat='WEEK-2022-*.npz',
                      ref=1, deg=10, kind='cesnet'),
}


def num(p, kind):
    b = os.path.basename(p)
    return int(b.replace('window_', '').replace('WEEK-2022-', '').replace('.npz', ''))


def macro(t, p):
    return f1_score(t, p, labels=np.unique(t), average='macro', zero_division=0)


def probe_window(path):
    d = np.load(path)
    if 'embeddings' not in d.files:
        return None
    emb = d['embeddings'].astype('f4')
    lab = d['true_labels'][d['embedding_indices']]
    dep = d['pred_labels'][d['embedding_indices']]
    rng = np.random.default_rng(0)
    tr, te = [], []
    for c in np.unique(lab):
        ci = np.where(lab == c)[0]
        if len(ci) < MIN_PER:
            continue
        rng.shuffle(ci); k = max(3, int(len(ci) * TRAIN_FRAC))
        tr += list(ci[:k]); te += list(ci[k:])
    tr, te = np.array(tr), np.array(te)
    if len(te) < 30:
        return None
    clf = LogisticRegression(max_iter=1000, C=1.0, class_weight='balanced', n_jobs=4).fit(emb[tr], lab[tr])
    return dict(probe=macro(lab[te], clf.predict(emb[te])),
                deployed=macro(lab[te], dep[te]), n_test=int(len(te)))


def main():
    out = {}
    for name, cfg in SOURCES.items():
        fs = sorted(glob.glob(str(ROOT / cfg['inf'] / cfg['pat'])), key=lambda p: num(p, cfg['kind']))
        fwd = [f for f in fs if num(f, cfg['kind']) > cfg['ref']]
        rows = []
        for f in fwd:
            w = num(f, cfg['kind'])
            r = probe_window(f)
            if r:
                r['w'] = w
                rows.append(r)
        if not rows:
            print(f'{name}: no embeddings'); continue
        out[name] = dict(ref=cfg['ref'], deg=cfg['deg'], rows=rows)
        pr = np.array([r['probe'] for r in rows]); dp = np.array([r['deployed'] for r in rows])
        ws = np.array([r['w'] for r in rows])
        near = pr[:5].mean(); far = pr[-5:].mean()
        print(f'\n=== {name} (ref {cfg["ref"]}) ===')
        print(f'  oracle-probe macro-F1: near-source(first5) {near:.3f} -> far(last5) {far:.3f}  '
              f'(decay {near-far:+.3f})')
        print(f'  deployed macro-F1:     near {dp[:5].mean():.3f} -> far {dp[-5:].mean():.3f}')
        print(f'  probe-minus-deployed mean: {(pr-dp).mean():+.3f}  (headroom a linear head has)')
        if cfg['deg']:
            m = ws >= cfg['deg']
            if m.any():
                print(f'  PRE-event probe {pr[~m].mean():.3f} vs POST-event(>={cfg["deg"]}) {pr[m].mean():.3f}'
                      f'  (drop {pr[~m].mean()-pr[m].mean():+.3f})')
    with open(ROOT / 'results/allot_maintenance/separability_over_time.json', 'w') as fh:
        json.dump(out, fh, indent=2, default=float)
    print('\nsaved results/allot_maintenance/separability_over_time.json')


if __name__ == '__main__':
    main()
