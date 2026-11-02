"""Whitened (shared-covariance) NCM. Estimate a global WITHIN-class covariance by pooling
per-class-centered reference samples, whiten the space, then Euclidean NCM. Discriminative
without extra labels — accounts for anisotropy the plain Euclidean NCM ignores."""
import sys
sys.path.insert(0, 'scripts/analysis/repair_variants')
import numpy as np
from util import sqdist

_W = {}  # cache whitening matrix per (ref id) — shared across classes within a run


def _whitener(ref_emb, ref_lab, D):
    key = id(ref_emb)
    if key not in _W:
        cent = np.empty_like(ref_emb)
        for c in np.unique(ref_lab):
            m = ref_lab == c
            cent[m] = ref_emb[m] - ref_emb[m].mean(0)
        cov = np.cov(cent.T) + 1e-2 * np.eye(D)
        u, s, _ = np.linalg.svd(cov)
        _W[key] = (u / np.sqrt(s + 1e-6)) @ u.T   # cov^{-1/2}
    return _W[key]


def repair(shots, stable_protos, stable_idx, query_emb, ctx):
    W = _whitener(ctx['ref_emb'], ctx['ref_lab'], ctx['D'])
    q = query_emb @ W; pc = (shots.mean(0) @ W)[None]; sp = stable_protos @ W
    dc = sqdist(q, pc)[:, 0]
    ds = sqdist(q, sp).min(1)
    return dc <= ds
