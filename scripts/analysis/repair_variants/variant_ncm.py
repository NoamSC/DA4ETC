"""Baseline: Euclidean nearest-class-mean. is-class-c iff the K-shot mean is closer than
every stable source prototype (using the harness's precomputed stable distance)."""
import sys
sys.path.insert(0, 'scripts/analysis/repair_variants')
from util import sqdist


def repair(shots, stable_protos, stable_idx, query_emb, ctx):
    dc = sqdist(query_emb, shots.mean(0)[None])[:, 0]
    return dc <= ctx['stable_min']
