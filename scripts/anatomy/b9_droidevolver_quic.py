#!/usr/bin/env python
"""B9: DroidEvolver++ on CESNET-QUICEXT-25 (CPU), the TLS baseline scripts/baselines/droidevolver_pp.py.

The pool, app buffer, JI aging rule, majority vote and uncertainty-aware pseudo-label selection (make_pool, PoolState, AppBuffer,
run_week) are imported unchanged; only the module's class count is set to 50. TLS defaults: ji_lower 0.3, conf 0.5, unc 0.1,
buffer 2000 (per-class cap 4..100, proportional to the reference week), refresh every 256 samples, 3 init epochs, seed 42.
Feature space (as TLS): the frozen source model's (quic_data.SRC_RUN) 600-d embeddings of each week's repair-pool rows
(results/anatomy/quic/infer_<SRC_RUN>/<week>.npz embedding_indices = the 1/10 subsample of the test split), 50-app rows only.
Reference (labeled, as TLS week 16): those rows of the source week 2024-W41, 70/30 init/sanity split, StandardScaler fit on the
70%. Forward weeks are streamed in order, one row at a time, zero target labels (labels select the 50-app rows and score only).
Output: results/anatomy/quic/infer_droidevolver/<week>.npz (rowkey, pred, true, classes, row = test.parquet position; covers the
repair-pool rows only), summary.json, checkpoint.joblib (resume at week boundaries).
Run (CPU): python scripts/anatomy/b9_droidevolver_quic.py [--weeks w1,w2]
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from b7_uda_quic import ROOT, QD, RUN, forward_weeks, test_labels  # noqa: E402
import quic_data as Q  # noqa: E402

sys.path.insert(0, f'{ROOT}/scripts/baselines')
import droidevolver_pp as DE  # noqa: E402


def load_week(w, c2i):
    z = np.load(f'{QD}/infer_{RUN}/{w}.npz')
    ei = z['embedding_indices']
    rk = z['rowkey'][ei]
    app = pd.Series(rk).map(test_labels(w))
    assert app.notna().all(), f'label join failed {w}'
    k = app.isin(c2i).to_numpy()
    return dict(emb=z['embeddings'][k].astype(np.float64), true=app[k].map(c2i).to_numpy().astype(np.int64),
                deep_pred=z['pred'][ei][k].astype(np.int64), row=ei[k].astype(np.int64), rowkey=rk[k])


def main():
    import joblib
    from sklearn.metrics import f1_score
    from sklearn.preprocessing import StandardScaler
    ap = argparse.ArgumentParser()
    ap.add_argument('--weeks', default='forward')
    a = ap.parse_args()
    args = argparse.Namespace(ji_lower=0.3, conf_threshold=0.5, unc_threshold=0.1, buffer_size=2000, buffer_cap_min=4,
                              buffer_cap_max=100, refresh_every=256, init_epochs=3, seed=42)
    classes = json.load(open(f'{QD}/{RUN}/classes.json'))['classes']
    DE.N_CLASSES = len(classes)
    c2i = {c: i for i, c in enumerate(classes)}
    weeks = forward_weeks() if a.weeks == 'forward' else a.weeks.split(',')
    od = f'{QD}/infer_droidevolver' + ('' if a.weeks == 'forward' else '_SMOKE')
    os.makedirs(od, exist_ok=True)
    ck_path = f'{od}/checkpoint.joblib'
    rng = np.random.RandomState(args.seed)
    t0 = time.time()
    if os.path.exists(ck_path):
        ck = joblib.load(ck_path)
        pool, scaler, sanity, W0, b0, weekly, cum = (ck[k] for k in ('pool', 'scaler', 'sanity', 'W0', 'b0', 'weekly', 'cum_updates'))
        buffer = DE.AppBuffer.__new__(DE.AppBuffer)
        buffer.__dict__.update(ck['buffer_state'])
        pool_state = DE.PoolState(pool)
        rng.set_state(ck['rng'])
        print('resume', len(weekly), 'weeks done', flush=True)
    else:
        ref = load_week(Q.SRC_WEEK, c2i)
        n = len(ref['true'])
        perm = rng.permutation(n)
        tr, ho = perm[:int(0.7 * n)], perm[int(0.7 * n):]
        scaler = StandardScaler().fit(ref['emb'][tr])
        Xtr, ytr, Xho, yho = scaler.transform(ref['emb'][tr]), ref['true'][tr], scaler.transform(ref['emb'][ho]), ref['true'][ho]
        pool = DE.make_pool(args.seed)
        for _, m in pool:
            for ep in range(args.init_epochs):
                o = rng.permutation(len(tr))
                m.partial_fit(Xtr[o], ytr[o], classes=np.arange(DE.N_CLASSES) if ep == 0 else None)
        pool_state = DE.PoolState(pool)
        hs = np.stack([pool_state.batch_scores(j, Xho) for j in range(len(pool))])
        vote = np.zeros((len(yho), DE.N_CLASSES), np.int32)
        for j in range(len(pool)):
            vote[np.arange(len(yho)), hs[j].argmax(1)] += 1
        sanity = dict(n_ref=int(n), pool_member_acc={pool[j][0]: float((hs[j].argmax(1) == yho).mean()) for j in range(len(pool))},
                      pool_majority_acc=float((vote.argmax(1) == yho).mean()),
                      pool_majority_macro_f1=float(f1_score(yho, vote.argmax(1), average='macro')),
                      deep_head_acc=float((ref['deep_pred'][ho] == yho).mean()),
                      deep_head_macro_f1=float(f1_score(yho, ref['deep_pred'][ho], average='macro')))
        print('sanity', sanity, flush=True)
        W0, b0 = pool_state.W.copy(), pool_state.b.copy()
        buffer = DE.AppBuffer(Xtr, ytr, len(pool), args.buffer_size, args.buffer_cap_min, args.buffer_cap_max, rng)
        for j in range(len(pool)):
            buffer.refresh_model(j, pool_state)
        weekly, cum = [], np.zeros(len(pool), np.int64)
    done = {s['week'] for s in weekly}
    for w in weeks:
        if w in done:
            continue
        tw = time.time()
        d = load_week(w, c2i)
        X = scaler.transform(d['emb'])
        preds, stats, (pi, pl) = DE.run_week(X, pool_state, buffer, args, rng)
        sc0 = np.stack([X @ W0[j].T + b0[j] for j in range(len(pool))])
        v0 = np.zeros((len(X), DE.N_CLASSES), np.int32)
        for j in range(len(pool)):
            v0[np.arange(len(X)), sc0[j].argmax(1)] += 1
        cum += np.array(stats['updates_per_model_this_week'])
        stats.update(week=w, acc=float((preds == d['true']).mean()), deep_acc=float((d['deep_pred'] == d['true']).mean()),
                     static_pool_acc=float((v0.argmax(1) == d['true']).mean()),
                     pseudo_label_acc=float((pl == d['true'][pi]).mean()) if len(pi) else None,   # diagnostic only
                     cumulative_updates_per_model=cum.tolist(), runtime_s=round(time.time() - tw, 1))
        weekly.append(stats)
        np.savez(f'{od}/{w}.npz', rowkey=d['rowkey'], pred=preds.astype(np.int16), true=d['true'].astype(np.int16),
                 classes=np.array(classes), row=d['row'], deep_pred=d['deep_pred'].astype(np.int16))
        os.makedirs(od + '_pool0', exist_ok=True)               # matched control: the initial pool, majority vote, no updates
        np.savez(f'{od}_pool0/{w}.npz', rowkey=d['rowkey'], pred=v0.argmax(1).astype(np.int16), true=d['true'].astype(np.int16),
                 classes=np.array(classes), row=d['row'])
        joblib.dump(dict(pool=pool, scaler=scaler, buffer_state=dict(buffer.__dict__), sanity=sanity, W0=W0, b0=b0,
                         weekly=weekly, cum_updates=cum, rng=rng.get_state()), ck_path + '.tmp')
        os.replace(ck_path + '.tmp', ck_path)
        print(w, {k: stats[k] for k in ('n_samples', 'acc', 'deep_acc', 'static_pool_acc', 'frac_pseudo_labeled', 'runtime_s')}, flush=True)
    json.dump(dict(method='DroidEvolver++ (scripts/baselines/droidevolver_pp.py, imported unchanged; 50 classes)',
                   source_run=RUN, config=vars(args), pool=[nm for nm, _ in pool], week_ref=Q.SRC_WEEK, sanity=sanity,
                   weekly=weekly, runtime_s=round(time.time() - t0, 1)), open(f'{od}/summary.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
