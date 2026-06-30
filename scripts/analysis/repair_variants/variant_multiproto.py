"""Multi-prototype NCM (k=2): 2-means on the support pool gives two class-c prototypes,
capturing a bimodal teleportation (old-style + new-style flows) a single mean blends.
is-class-c iff the NEAREST of the two c-prototypes beats every stable prototype."""
import sys
sys.path.insert(0, 'scripts/analysis/repair_variants')
import numpy as np
from util import sqdist


def _kmeans2(X, seed, iters=10):
    rng = np.random.RandomState(seed)
    if X.shape[0] < 2:
        return X.mean(0, keepdims=True)
    cen = X[rng.choice(X.shape[0], 2, replace=False)]
    for _ in range(iters):
        a = sqdist(X, cen).argmin(1)
        new = np.array([X[a == k].mean(0) if (a == k).any() else cen[k] for k in range(2)])
        if np.allclose(new, cen):
            break
        cen = new
    return cen


def repair(shots, stable_protos, stable_idx, query_emb, ctx):
    cen = _kmeans2(ctx['support'], ctx['seed'])      # build modes from the full pool
    dc = sqdist(query_emb, cen).min(1)
    return dc <= ctx['stable_min']
