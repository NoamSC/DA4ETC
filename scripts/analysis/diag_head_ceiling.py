#!/usr/bin/env python
"""
Diagnostic (FAIR version): in-distribution, can a refit linear head reproduce the
DEPLOYED model, and does Allot genuinely differ from CESNET?

Fixes two confounds from the first pass:
  (1) contamination — eval rows must be DISJOINT from the training bank;
  (2) data-quantity — use the SAME per-class bank size for both datasets.

Protocol (identical for every dataset, all on the reference window = zero drift):
  take the stored embedding subsample; per class, split CAP rows -> train bank,
  the remaining rows -> held-out test; fit multinomial LR on the bank; compare
  head accuracy vs DEPLOYED accuracy on the SAME held-out rows. A C sweep shows
  whether regularization closes any gap.
"""
import numpy as np
import warnings
warnings.filterwarnings('ignore')
from sklearn.linear_model import LogisticRegression

CAP = 25          # per-class training rows (fits Allot's ~39/class 1% subsample)
MIN_TEST = 5      # class needs >= this many held-out rows to count in the test set


def split(emb, lab, dep_pred, cap=CAP, seed=0):
    rng = np.random.default_rng(seed)
    tr, te = [], []
    for c in np.unique(lab):
        ci = np.where(lab == c)[0]
        rng.shuffle(ci)
        if len(ci) < cap + MIN_TEST:
            continue                     # not enough to both train and test
        tr += list(ci[:cap]); te += list(ci[cap:])
    tr, te = np.array(tr), np.array(te)
    return emb[tr], lab[tr], emb[te], lab[te], dep_pred[te]


def diag(name, emb, lab, dep_pred, dep_full):
    Xtr, ytr, Xte, yte, dep_te = split(emb, lab, dep_pred)
    dep_acc = (dep_te == yte).mean()     # deployed on the SAME held-out rows
    line = (f'{name}: deployed(full) {dep_full:.4f}  deployed(held-out) {dep_acc:.4f}'
            f'  | bank {len(ytr)} ({CAP}/cls), test {len(yte)}')
    best = 0
    for C in [1.0, 0.3, 0.1, 0.03]:
        clf = LogisticRegression(max_iter=400, C=C, class_weight='balanced',
                                 n_jobs=4).fit(Xtr, ytr)
        te = (clf.predict(Xte) == yte).mean()
        tr = (clf.predict(Xtr) == ytr).mean()
        best = max(best, te)
        line += f'\n    C={C:5}: head {te:.4f} (train {tr:.3f})  head-minus-deployed {te-dep_acc:+.4f}'
    line += f'\n    >>> best head {best:.4f} vs deployed(held-out) {dep_acc:.4f} = {best-dep_acc:+.4f}'
    print(line, flush=True)


for panel, src in [('quarter_eq', 13), ('early_eq', 1)]:
    inf = np.load(f'exps/allot_multimodal/{panel}/inference/window_{src:02d}.npz')
    lab = inf['true_labels'][inf['embedding_indices']]
    dep_pred = inf['pred_labels'][inf['embedding_indices']]
    diag(f'ALLOT-{panel} w{src}', inf['embeddings'].astype('f4'), lab, dep_pred,
         (dep_pred == lab).mean())

for wk, path in [(16, 'results/inference_auditfix/week_16_vanilla_bs64/WEEK-2022-16.npz'),
                 (1, 'results/inference_auditfix/week_1_vanilla_bs64/WEEK-2022-01.npz')]:
    d = np.load(path)
    lab = d['true_labels'][d['embedding_indices']]
    dep_pred = d['pred_labels'][d['embedding_indices']]
    diag(f'CESNET  w{wk}', d['embeddings'].astype('f4'), lab, dep_pred,
         (dep_pred == lab).mean())
