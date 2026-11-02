#!/usr/bin/env python
"""
Is the Allot repair head's in-distribution deficit an fp16 STORAGE artifact?
Allot embeddings were stored float16; CESNET float32. The pipeline trains the
head on the fp16 bank. Test: quantize CESNET's fp32 embeddings to fp16 and see if
its refit head degrades by the same ~0.06-0.08 seen on Allot. If yes, the whole
"Allot needs routing / is different" story is a precision artifact, fixable by
re-extracting embeddings in fp32.

Clean held-out split (25/class train, rest test), head vs deployed on identical
held-out rows, at full fp32 vs fp16-cast.
"""
import numpy as np
import warnings
warnings.filterwarnings('ignore')
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

CAP, MINTEST = 25, 5


def split(n_by, emb, lab, dep, seed=0):
    rng = np.random.default_rng(seed)
    tr, te = [], []
    for c in np.unique(lab):
        ci = np.where(lab == c)[0]; rng.shuffle(ci)
        if len(ci) < CAP + MINTEST:
            continue
        tr += list(ci[:CAP]); te += list(ci[CAP:])
    return np.array(tr), np.array(te)


def score(emb, lab, dep, prec):
    tr, te = split(None, emb, lab, dep)
    X = emb.astype(np.float16).astype(np.float32) if prec == 'fp16' else emb.astype(np.float32)
    clf = LogisticRegression(max_iter=400, C=0.1, class_weight='balanced', n_jobs=4).fit(X[tr], lab[tr])
    hp = clf.predict(X[te])
    dep_micro = (dep[te] == lab[te]).mean()
    return ((hp == lab[te]).mean(), f1_score(lab[te], hp, labels=np.unique(lab[te]),
            average='macro', zero_division=0), dep_micro,
            f1_score(lab[te], dep[te], labels=np.unique(lab[te]), average='macro', zero_division=0))


d = np.load('results/inference_auditfix/week_16_vanilla_bs64/WEEK-2022-16.npz')
emb = d['embeddings'].astype(np.float32)          # native fp32
lab = d['true_labels'][d['embedding_indices']]
dep = d['pred_labels'][d['embedding_indices']]
print(f'=== CESNET w16 (native fp32 embeddings), 25/cls bank ===')
for prec in ['fp32', 'fp16']:
    hmi, hma, dmi, dma = score(emb, lab, dep, prec)
    print(f'  head@{prec}: micro {hmi:.4f} macro {hma:.4f}  | deployed micro {dmi:.4f} macro {dma:.4f}'
          f'  | head-minus-dep macro {hma-dma:+.4f}', flush=True)
