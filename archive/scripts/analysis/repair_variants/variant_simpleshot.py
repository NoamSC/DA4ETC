"""SimpleShot: center by the base (stable-prototype) mean, then L2-normalize, then NCM.
Near-free normalization that often helps few-shot NCM."""
import sys
sys.path.insert(0, 'scripts/analysis/repair_variants')
import numpy as np
from util import sqdist, l2norm


def repair(shots, stable_protos, stable_idx, query_emb, ctx):
    m = stable_protos.mean(0)
    tf = lambda X: l2norm(X - m)
    q = tf(query_emb); pc = tf(shots).mean(0); sp = tf(stable_protos)
    dc = sqdist(q, pc[None])[:, 0]
    ds = sqdist(q, sp).min(1)
    return dc <= ds
