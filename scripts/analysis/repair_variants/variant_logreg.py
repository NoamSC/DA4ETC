"""One-vs-background logistic regression on frozen features. Positives = the K class-c
shots; negatives = a sample of reference embeddings from other classes. Discriminative
boundary (vs the generative nearest-mean). is-class-c iff P(c|query) > 0.5."""
import sys
sys.path.insert(0, 'scripts/analysis/repair_variants')
import numpy as np
from sklearn.linear_model import LogisticRegression


def repair(shots, stable_protos, stable_idx, query_emb, ctx):
    ref_emb, ref_lab, c = ctx['ref_emb'], ctx['ref_lab'], ctx['c']
    neg_pool = ref_emb[ref_lab != c]
    rng = np.random.RandomState(ctx['seed'])
    n = min(3000, neg_pool.shape[0])
    neg = neg_pool[rng.choice(neg_pool.shape[0], n, replace=False)]
    X = np.vstack([shots, neg]); y = np.r_[np.ones(len(shots)), np.zeros(len(neg))]
    clf = LogisticRegression(max_iter=200, C=1.0, class_weight='balanced')
    clf.fit(X, y)
    return clf.predict_proba(query_emb)[:, 1] > 0.5
