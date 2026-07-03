#!/usr/bin/env python
"""
Is the head's in-distribution "deficit" a real problem, or an artifact of
measuring MICRO-accuracy while the head uses class_weight='balanced' (which
optimizes MACRO)? The maintenance figure's metric is present-class MACRO-F1.

Train the head on the Pass A 150/class bank; evaluate on the stored 1% inference
subsample (which carries DEPLOYED predictions, so head and deployed are scored on
identical rows). Report BOTH micro-accuracy and present-class macro-F1 for:
deployed, head(balanced), head(natural weighting).
"""
import numpy as np
import warnings
warnings.filterwarnings('ignore')
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score


def macro_present(true, pred):
    classes = np.unique(true)
    return f1_score(true, pred, labels=classes, average='macro', zero_division=0)


for panel, src in [('quarter_eq', 13), ('early_eq', 1)]:
    ref = np.load(f'results/allot_maintenance/signals/{panel}/ref_stats.npz')
    Xb, yb = ref['bank_emb'].astype('f4'), ref['bank_lab']
    inf = np.load(f'exps/allot_multimodal/{panel}/inference/window_{src:02d}.npz')
    eidx = inf['embedding_indices']
    Xte = inf['embeddings'].astype('f4')
    yte = inf['true_labels'][eidx]
    dep = inf['pred_labels'][eidx]

    print(f'=== {panel} w{src}: bank {len(yb)} ({len(yb)//len(np.unique(yb))}/cls), '
          f'test {len(yte)} ===', flush=True)
    print(f'  DEPLOYED      : micro {(dep==yte).mean():.4f}  '
          f'macro-F1 {macro_present(yte, dep):.4f}', flush=True)
    for tag, cw in [('head balanced', 'balanced'), ('head natural ', None)]:
        clf = LogisticRegression(max_iter=400, C=0.1, class_weight=cw,
                                 n_jobs=4).fit(Xb, yb)
        hp = clf.predict(Xte)
        print(f'  {tag} : micro {(hp==yte).mean():.4f}  '
              f'macro-F1 {macro_present(yte, hp):.4f}', flush=True)
