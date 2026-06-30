"""SimpleShot normalization (center + L2) THEN multi-prototype (k=2) NCM — tests whether
the big SimpleShot recall gain can keep multi-prototype's precision."""
import sys
sys.path.insert(0, 'scripts/analysis/repair_variants')
import numpy as np
from util import sqdist, l2norm
from variant_multiproto import _kmeans2
def repair(shots, stable_protos, stable_idx, query_emb, ctx):
    m = stable_protos.mean(0); tf = lambda X: l2norm(X - m)
    q = tf(query_emb); sup = tf(ctx['support']); sp = tf(stable_protos)
    cen = _kmeans2(sup, ctx['seed'])
    dc = sqdist(q, cen).min(1); ds = sqdist(q, sp).min(1)
    return dc <= ds
