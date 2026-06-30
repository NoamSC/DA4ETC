"""Transductive prototype rectification. Use the (unlabeled) eval-week samples: seed the
prototype from the K shots, pseudo-label the queries that fall in c's region (closer to c
than any stable prototype), fold the confident ones back into the prototype, iterate. Uses
the free unlabeled target data the monitor already localized."""
import sys
sys.path.insert(0, 'scripts/analysis/repair_variants')
import numpy as np
from util import sqdist


def repair(shots, stable_protos, stable_idx, query_emb, ctx):
    proto = shots.mean(0)
    smin = ctx['stable_min']
    for _ in range(3):
        dc = sqdist(query_emb, proto[None])[:, 0]
        isc = dc <= smin
        if isc.sum() < 1:
            break
        # confident c-region queries (well inside the c side) refine the prototype
        margin = smin - dc
        conf = isc & (margin >= np.quantile(margin[isc], 0.25))
        sel = query_emb[conf] if conf.any() else query_emb[isc]
        proto = 0.5 * proto + 0.5 * np.vstack([shots, sel]).mean(0)
    dc = sqdist(query_emb, proto[None])[:, 0]
    return dc <= smin
