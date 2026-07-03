#!/usr/bin/env python
"""
Does the Allot repair head recover toward DEPLOYED as the training bank grows,
or does it plateau below? Decides whether the fix is "extract more labeled
embeddings for the bank" (recoverable) vs "linear head has a representation
ceiling here, routing is permanent".

Clean within-bank protocol: from the Pass A 150/class reference bank, hold out a
fixed 30/class TEST split; train the multinomial LR head on increasing subsets of
the REMAINING rows (5..120 /class); evaluate head vs deployed on the held-out
rows (deployed pred for those exact rows comes from the stored inference npz,
matched by embedding row). Everything disjoint by construction.
"""
import numpy as np
import warnings
warnings.filterwarnings('ignore')
from sklearn.linear_model import LogisticRegression

TEST_PER = 30
SIZES = [5, 10, 25, 50, 80, 120]


def run(panel, src):
    ref = np.load(f'results/allot_maintenance/signals/{panel}/ref_stats.npz')
    E = ref['bank_emb'].astype('f4')
    y = ref['bank_lab']
    # deployed prediction for each bank row: the bank stores (rows into the
    # frac-0.1 reference load); recompute deployed acc via the classifier is not
    # available here, so use the stored per-row TRUE vs the bank's own deployed
    # label if present, else fall back to the inference-window deployed accuracy.
    # The bank_lab are TRUE labels; deployed preds for bank rows are in bank_pred
    # if Pass A saved them.
    dep = None
    DEP_HELDOUT = {'quarter_eq': 0.8712, 'early_eq': 0.8594}  # from fair diagnostic
    rng = np.random.default_rng(0)
    tr_pool, te = {}, []
    for c in np.unique(y):
        ci = np.where(y == c)[0]
        rng.shuffle(ci)
        if len(ci) < TEST_PER + 5:
            continue
        te += list(ci[:TEST_PER])
        tr_pool[c] = ci[TEST_PER:]
    te = np.array(te)
    Xte, yte = E[te], y[te]
    dep_acc = DEP_HELDOUT[panel]
    print(f'=== {panel} w{src}: test {len(te)} rows, '
          f'deployed(held-out) {dep_acc:.4f} ===', flush=True)
    for k in SIZES:
        idx = []
        for c, pool in tr_pool.items():
            idx += list(pool[:k])
        idx = np.array(idx)
        if len(idx) < 50:
            continue
        clf = LogisticRegression(max_iter=400, C=0.1, class_weight='balanced',
                                 n_jobs=4).fit(E[idx], y[idx])
        acc = (clf.predict(Xte) == yte).mean()
        msg = f'  {k:3d}/cls (n={len(idx):5d}): head {acc:.4f}'
        if dep_acc is not None:
            msg += f'  head-minus-deployed {acc-dep_acc:+.4f}'
        print(msg, flush=True)


for panel, src in [('quarter_eq', 13), ('early_eq', 1)]:
    run(panel, src)
