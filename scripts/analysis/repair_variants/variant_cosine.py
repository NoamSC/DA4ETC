"""Cosine nearest-class-mean: is-class-c iff cosine(query, c-prototype) exceeds the
cosine to every stable prototype."""
import sys
sys.path.insert(0, 'scripts/analysis/repair_variants')
import numpy as np
from util import l2norm


def repair(shots, stable_protos, stable_idx, query_emb, ctx):
    q = l2norm(query_emb); pc = l2norm(shots.mean(0)[None]); sp = l2norm(stable_protos)
    sc = (q @ pc.T)[:, 0]
    ss = (q @ sp.T).max(1)
    return sc >= ss
