"""One-vs-CONFUSER logistic regression — targets the dominant failure mode (the teleported
class lands on top of one specific other class). confuser = stable class whose source
prototype is nearest the K-shot mean. Keep NCM against all OTHER stable classes, but carve
the c-vs-confuser boundary with an LR trained on the few shots vs the confuser's samples.
is-class-c iff (closer to c than any NON-confuser stable) AND (LR puts it on the c side)."""
import sys
sys.path.insert(0, 'scripts/analysis/repair_variants')
import numpy as np
from sklearn.linear_model import LogisticRegression
from util import sqdist


def repair(shots, stable_protos, stable_idx, query_emb, ctx):
    proto = shots.mean(0)
    j = int(np.argmin(((stable_protos - proto) ** 2).sum(1)))   # nearest stable = confuser
    conf = int(stable_idx[j])
    keep = np.arange(stable_protos.shape[0]) != j
    dc = sqdist(query_emb, proto[None])[:, 0]
    ds_noconf = sqdist(query_emb, stable_protos[keep]).min(1)
    ref_emb, ref_lab = ctx['ref_emb'], ctx['ref_lab']
    conf_samp = ref_emb[ref_lab == conf]
    if conf_samp.shape[0] < 5:
        return dc <= ds_noconf
    rng = np.random.RandomState(ctx['seed'])
    n = min(2000, conf_samp.shape[0]); neg = conf_samp[rng.choice(conf_samp.shape[0], n, replace=False)]
    X = np.vstack([shots, neg]); y = np.r_[np.ones(len(shots)), np.zeros(len(neg))]
    clf = LogisticRegression(max_iter=200, class_weight='balanced').fit(X, y)
    on_c_side = clf.predict_proba(query_emb)[:, 1] > 0.5
    return (dc <= ds_noconf) & on_c_side
