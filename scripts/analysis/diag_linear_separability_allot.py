#!/usr/bin/env python
"""
Is the FROZEN embedder strong enough to recover Allot's degraded classes with a
LINEAR separator? Clean version (no IID/store leakage — the earlier 0.718 was
contaminated). For each degraded window: train a full-supervised multinomial LR on
a DISJOINT train split of that window's frozen embeddings, evaluate on the held-out
split, and compare to (a) deployed (source-trained head, broken) and (b) retrain.

Interpretation:
  linear-probe macro-F1 ≈ retrain  -> latent space IS informative; a linear head
       suffices given enough labels -> the few-shot repair SHOULD work (debug it).
  linear-probe macro-F1 ≈ deployed (<< retrain) -> frozen embedder CANNOT linearly
       separate the post-drift classes -> deeper problem; needs embedder update.

Uses the stored 1% inference embeddings (~35-40/class). Split each class 60/40
train/test, DISJOINT by index. LR max_iter=1000 (converged). Reports per-window and
the degraded-window mean, vs deployed(held-out) and retrain(window).
"""
import glob, json, os
from pathlib import Path
import numpy as np
import warnings
warnings.filterwarnings('ignore')
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

ROOT = Path('/home/anatbr/students/noamshakedc/da4etc')
PANELS = {'quarter_eq': 13, 'early_eq': 1}
DEG_WIN_START = 23           # degraded windows (Feb/Mar domain), per the monitor GT
MIN_PER = 8                  # class needs >= this many stored emb to split
TRAIN_FRAC = 0.6


def macro(true, pred):
    c = np.unique(true)
    return f1_score(true, pred, labels=c, average='macro', zero_division=0)


def win_num(p):
    return int(os.path.basename(p).replace('window_', '').replace('.npz', ''))


def retrain_f1(panel, w):
    """present-class macro-F1 of the retrain-sparse model on window w, if evaluated."""
    p = ROOT / f'results/allot_maintenance/retrain_sparse/{panel}/window_{w:02d}.npz'
    if not p.exists():
        return None
    d = np.load(p)
    return macro(d['true_labels'], d['pred_labels'])


def main():
    out = {}
    for panel, ref in PANELS.items():
        fs = sorted(glob.glob(str(ROOT / f'exps/allot_multimodal/{panel}/inference/window_*.npz')),
                    key=win_num)
        rows = []
        for f in fs:
            w = win_num(f)
            if w < DEG_WIN_START:
                continue
            d = np.load(f)
            emb = d['embeddings'].astype('f4')
            lab = d['true_labels'][d['embedding_indices']]
            dep = d['pred_labels'][d['embedding_indices']]
            # disjoint per-class split
            rng = np.random.default_rng(0)
            tr, te = [], []
            for c in np.unique(lab):
                ci = np.where(lab == c)[0]
                if len(ci) < MIN_PER:
                    continue
                rng.shuffle(ci)
                k = max(3, int(len(ci) * TRAIN_FRAC))
                tr += list(ci[:k]); te += list(ci[k:])
            tr, te = np.array(tr), np.array(te)
            if len(te) < 30:
                continue
            clf = LogisticRegression(max_iter=1000, C=1.0, class_weight='balanced',
                                     n_jobs=4).fit(emb[tr], lab[tr])
            probe = macro(lab[te], clf.predict(emb[te]))
            depf = macro(lab[te], dep[te])          # deployed on the SAME held-out rows
            rt = retrain_f1(panel, w)
            rows.append(dict(w=w, probe=probe, deployed=depf, retrain=rt,
                             n_test=len(te), n_train=len(tr)))
            rtxt = f'{rt:.3f}' if rt is not None else ' n/a '
            print(f'{panel} w{w}: linear-probe {probe:.3f} | deployed {depf:.3f} | '
                  f'retrain {rtxt}  (train {len(tr)}, test {len(te)})', flush=True)
        if rows:
            pm = np.mean([r['probe'] for r in rows])
            dm = np.mean([r['deployed'] for r in rows])
            rr = [r['retrain'] for r in rows if r['retrain'] is not None]
            rm = np.mean(rr) if rr else None
            print(f'>>> {panel} DEGRADED MEAN: linear-probe {pm:.3f} | deployed {dm:.3f} | '
                  f'retrain {rm:.3f}' if rm else
                  f'>>> {panel} DEGRADED MEAN: linear-probe {pm:.3f} | deployed {dm:.3f}', flush=True)
            print(f'    probe-minus-deployed {pm-dm:+.3f}'
                  + (f' | probe-minus-retrain {pm-rm:+.3f} | retrain-minus-deployed {rm-dm:+.3f}'
                     if rm else ''), flush=True)
            out[panel] = dict(rows=rows, probe_mean=float(pm), deployed_mean=float(dm),
                              retrain_mean=float(rm) if rm else None)
    with open(ROOT / 'results/allot_maintenance/linear_separability.json', 'w') as fh:
        json.dump(out, fh, indent=2)
    print('\nsaved results/allot_maintenance/linear_separability.json')


if __name__ == '__main__':
    main()
