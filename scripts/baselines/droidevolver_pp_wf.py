#!/usr/bin/env python
"""
DroidEvolver++ baseline (labelless pseudo-label self-updating model pool) for
the WF TemporalDrift frozen-source benchmark. WF port of
scripts/baselines/droidevolver_pp.py: same DE++ mechanism (Kan et al., AISec
2021 fixes on Xu et al., EuroS&P 2019) and defaults, swapping the CESNET
180-class 600-d cached embeddings for the Multimodal_WF 102-class 225-d
embeddings (results/inference/wf_day0_vanilla/<split>.npz).

Reference = the day-0 source "train" split embeddings (70/30 train/holdout).
Forward days day14..day270 are streamed IN ORDER, one flow at a time, zero real
labels. Because the WF vanilla run embeds every flow (no embedding_indices
subsample), evaluation is on the full per-day split.

Output: results/inference/wf_droidevolver/<split>.npz with true_labels /
pred_labels (pool majority vote) / deep_pred_labels (frozen head), plus
summary.json. Consumed by fig_wf_maintenance via pred_labels.

Usage:
    python scripts/baselines/droidevolver_pp_wf.py --splits day14   # smoke
    python scripts/baselines/droidevolver_pp_wf.py                  # full
"""
import sys as _sys
from pathlib import Path as _Path
_root = _Path(__file__).resolve().parents[2]
for _p in [_root, *sorted((_root / 'scripts').glob('*'))]:
    if _p.is_dir() and str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))

import argparse
import json
import time
from pathlib import Path

import numpy as np
from sklearn.linear_model import PassiveAggressiveClassifier, Perceptron, SGDClassifier
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler

N_CLASSES = 102
EMB_DIM = 225
FWD = ["day14", "day30", "day90", "day150", "day270"]
VANILLA_DIR = _root / "results/inference/wf_day0_vanilla"


def make_pool(seed):
    """5 heterogeneous online linear multiclass learners (partial_fit)."""
    return [
        ('PA', PassiveAggressiveClassifier(C=1.0, random_state=seed)),
        ('Perceptron', Perceptron(random_state=seed)),
        ('SGD-hinge', SGDClassifier(loss='hinge', random_state=seed)),
        ('SGD-log', SGDClassifier(loss='log_loss', random_state=seed)),
        ('SGD-mhuber', SGDClassifier(loss='modified_huber', random_state=seed)),
    ]


class PoolState:
    """Stacked coef/intercept mirror of the sklearn pool for fast scoring."""

    def __init__(self, pool):
        self.pool = pool
        self.n = len(pool)
        self.W = np.zeros((self.n, N_CLASSES, EMB_DIM), dtype=np.float64)
        self.b = np.zeros((self.n, N_CLASSES), dtype=np.float64)
        for j in range(self.n):
            self.sync(j)

    def sync(self, j):
        m = self.pool[j][1]
        self.W[j] = m.coef_
        self.b[j] = m.intercept_

    def batch_scores(self, j, X):
        return X.astype(np.float64) @ self.W[j].T + self.b[j]


def margins_for_assigned(scores, cls):
    n = scores.shape[0]
    s_c = scores[np.arange(n), cls]
    tmp = scores.copy()
    tmp[np.arange(n), cls] = -np.inf
    return s_c - tmp.max(axis=1)


class AppBuffer:
    def __init__(self, train_X, train_y, n_models, total_size, cap_min, cap_max, rng):
        counts = np.bincount(train_y, minlength=N_CLASSES)
        p = counts / max(counts.sum(), 1)
        self.cap = np.clip(np.round(total_size * p).astype(int), cap_min, cap_max)
        self.cap[counts == 0] = 0
        self.offset = np.concatenate([[0], np.cumsum(self.cap)])[:-1]
        N = int(self.cap.sum())
        self.emb = np.zeros((N, EMB_DIM), dtype=np.float64)
        self.cls = np.zeros(N, dtype=np.int64)
        self.count = np.zeros(N_CLASSES, dtype=int)
        self.ptr = np.zeros(N_CLASSES, dtype=int)
        self.margins = np.zeros((n_models, N), dtype=np.float64)
        self.n_models = n_models
        for c in range(N_CLASSES):
            idx = np.flatnonzero(train_y == c)
            if len(idx) == 0 or self.cap[c] == 0:
                continue
            take = rng.choice(idx, size=min(len(idx), self.cap[c]), replace=False)
            k = len(take)
            sl = slice(self.offset[c], self.offset[c] + k)
            self.emb[sl] = train_X[take]
            self.cls[sl] = c
            self.count[c] = k
            self.ptr[c] = k % self.cap[c]

    def filled_mask(self):
        m = np.zeros(self.emb.shape[0], dtype=bool)
        for c in range(N_CLASSES):
            m[self.offset[c]:self.offset[c] + self.count[c]] = True
        return m

    def refresh_model(self, j, pool_state):
        m = self.filled_mask()
        if not m.any():
            return
        sc = pool_state.batch_scores(j, self.emb[m])
        self.margins[j, m] = margins_for_assigned(sc, self.cls[m])

    def ji(self, j, c, margin):
        k = self.count[c]
        if k == 0:
            return 0.5
        sl = slice(self.offset[c], self.offset[c] + k)
        return float(np.count_nonzero(self.margins[j, sl] < margin)) / k

    def insert(self, x, c, pool_state):
        if self.cap[c] == 0:
            return
        if self.count[c] < self.cap[c]:
            pos = self.offset[c] + self.count[c]
            self.count[c] += 1
        else:
            pos = self.offset[c] + self.ptr[c]
        self.ptr[c] = (self.ptr[c] + 1) % self.cap[c]
        self.emb[pos] = x
        self.cls[pos] = c
        sc = (pool_state.W @ x.astype(np.float64)) + pool_state.b
        s_c = sc[:, c].copy()
        sc[:, c] = -np.inf
        self.margins[:, pos] = s_c - sc.max(axis=1)


def pool_predict_sample(scores, active):
    preds = scores[active].argmax(axis=1)
    votes = np.bincount(preds, minlength=N_CLASSES)
    top = votes.max()
    tied = np.flatnonzero(votes == top)
    if len(tied) == 1:
        return int(tied[0])
    tie_sc = scores[active][:, tied].sum(axis=0)
    return int(tied[int(tie_sc.argmax())])


def run_split(X, pool_state, buffer, args, rng):
    n = X.shape[0]
    preds = np.zeros(n, dtype=np.int64)
    n_models = pool_state.n
    aging_counts = np.zeros(n_models, dtype=np.int64)
    n_any_aging = n_all_aging = n_updated = n_rejected = 0
    sum_num_aging = 0
    updates_per_model = np.zeros(n_models, dtype=np.int64)
    pseudo_idx, pseudo_lab = [], []
    dirty = np.zeros(n_models, dtype=bool)

    for i in range(n):
        x = X[i]
        scores = (pool_state.W @ x.astype(np.float64)) + pool_state.b
        model_pred = scores.argmax(axis=1)
        part = np.partition(scores, N_CLASSES - 2, axis=1)
        model_margin = part[:, -1] - part[:, -2]
        ji = np.array([buffer.ji(j, model_pred[j], model_margin[j])
                       for j in range(n_models)])
        aging = ji < args.ji_lower
        aging_counts += aging
        na = int(aging.sum())
        sum_num_aging += na
        if na > 0:
            n_any_aging += 1

        if na == n_models:
            n_all_aging += 1
            preds[i] = pool_predict_sample(scores, np.ones(n_models, dtype=bool))
            continue

        active = ~aging
        y_hat = pool_predict_sample(scores, active)
        preds[i] = y_hat

        if na == 0:
            continue

        ji_active = ji[active]
        if ji_active.mean() >= args.conf_threshold and ji_active.std() <= args.unc_threshold:
            for j in np.flatnonzero(aging):
                pool_state.pool[j][1].partial_fit(x.reshape(1, -1), [y_hat])
                pool_state.sync(j)
                updates_per_model[j] += 1
                dirty[j] = True
            buffer.insert(x, y_hat, pool_state)
            pseudo_idx.append(i)
            pseudo_lab.append(y_hat)
            n_updated += 1
        else:
            n_rejected += 1

        if dirty.any() and (i + 1) % args.refresh_every == 0:
            for j in np.flatnonzero(dirty):
                buffer.refresh_model(j, pool_state)
            dirty[:] = False

    for j in np.flatnonzero(dirty):
        buffer.refresh_model(j, pool_state)

    stats = dict(
        n_samples=int(n),
        frac_any_aging=n_any_aging / n,
        frac_all_aging=n_all_aging / n,
        mean_num_aging=sum_num_aging / n,
        frac_pseudo_labeled=n_updated / n,
        frac_selection_rejected=n_rejected / n,
        aging_rate_per_model=(aging_counts / n).tolist(),
        updates_per_model_this_split=updates_per_model.tolist(),
    )
    return preds, stats, (np.array(pseudo_idx, dtype=int), np.array(pseudo_lab, dtype=int))


def load_split(split):
    d = np.load(VANILLA_DIR / f"{split}.npz")
    return dict(emb=d["embeddings"].astype(np.float64),
                true=d["true_labels"], deep_pred=d["pred_labels"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--splits', nargs='+', default=FWD)
    ap.add_argument('--ji_lower', type=float, default=0.3)
    ap.add_argument('--conf_threshold', type=float, default=0.5)
    ap.add_argument('--unc_threshold', type=float, default=0.1)
    ap.add_argument('--buffer_size', type=int, default=2000)
    ap.add_argument('--buffer_cap_min', type=int, default=4)
    ap.add_argument('--buffer_cap_max', type=int, default=100)
    ap.add_argument('--refresh_every', type=int, default=256)
    ap.add_argument('--init_epochs', type=int, default=3)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--output_dir', default=str(_root / 'results/inference/wf_droidevolver'))
    args = ap.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.RandomState(args.seed)
    t0 = time.time()

    # ---- reference: day-0 source "train" embeddings (70/30) ----
    ref = load_split("train")
    n_ref = ref['emb'].shape[0]
    perm = rng.permutation(n_ref)
    n_tr = int(0.7 * n_ref)
    tr_idx, ho_idx = perm[:n_tr], perm[n_tr:]
    scaler = StandardScaler().fit(ref['emb'][tr_idx])
    Xtr = scaler.transform(ref['emb'][tr_idx]); ytr = ref['true'][tr_idx]
    Xho = scaler.transform(ref['emb'][ho_idx]); yho = ref['true'][ho_idx]
    print(f'[init] day-0 train: {n_ref} flows, {len(np.unique(ref["true"]))} classes; '
          f'train {n_tr} / holdout {len(ho_idx)}', flush=True)

    pool = make_pool(args.seed)
    classes = np.arange(N_CLASSES)
    for name, m in pool:
        for ep in range(args.init_epochs):
            order = rng.permutation(n_tr)
            m.partial_fit(Xtr[order], ytr[order], classes=classes if ep == 0 else None)
    pool_state = PoolState(pool)

    sanity = {}
    ho_scores = np.stack([pool_state.batch_scores(j, Xho) for j in range(len(pool))])
    per_model_acc = {pool[j][0]: float((ho_scores[j].argmax(1) == yho).mean())
                     for j in range(len(pool))}
    vote = np.zeros((len(yho), N_CLASSES), dtype=np.int32)
    for j in range(len(pool)):
        vote[np.arange(len(yho)), ho_scores[j].argmax(1)] += 1
    pool_ho_pred = vote.argmax(axis=1)
    sanity['pool_member_acc'] = per_model_acc
    sanity['pool_majority_acc'] = float((pool_ho_pred == yho).mean())
    sanity['pool_majority_macro_f1'] = float(f1_score(yho, pool_ho_pred, average='macro'))
    print(f'[sanity] day-0 holdout: pool majority acc={sanity["pool_majority_acc"]:.4f} '
          f'(members: {per_model_acc})', flush=True)

    buffer = AppBuffer(Xtr, ytr, len(pool), args.buffer_size,
                       args.buffer_cap_min, args.buffer_cap_max, rng)
    for j in range(len(pool)):
        buffer.refresh_model(j, pool_state)
    print(f'[init] buffer: {int(buffer.cap.sum())} slots, {int(buffer.count.sum())} filled, '
          f'{int((buffer.cap > 0).sum())} classes', flush=True)

    weekly = []
    cum_updates = np.zeros(len(pool), dtype=np.int64)
    for split in args.splits:
        tw = time.time()
        d = load_split(split)
        X = scaler.transform(d['emb'])
        preds, stats, (p_idx, p_lab) = run_split(X, pool_state, buffer, args, rng)
        acc = float((preds == d['true']).mean())
        mf1 = float(f1_score(d['true'], preds, average='macro'))
        deep_acc = float((d['deep_pred'] == d['true']).mean())
        deep_mf1 = float(f1_score(d['true'], d['deep_pred'], average='macro'))
        pl_acc = float((p_lab == d['true'][p_idx]).mean()) if len(p_idx) else None
        cum_updates += np.array(stats['updates_per_model_this_split'])
        stats.update(split=split, acc=acc, macro_f1=mf1, deep_acc=deep_acc,
                     deep_macro_f1=deep_mf1, pseudo_label_acc=pl_acc,
                     cumulative_updates_per_model=cum_updates.tolist(),
                     runtime_s=round(time.time() - tw, 1))
        weekly.append(stats)
        np.savez(out_dir / f'{split}.npz', true_labels=d['true'], pred_labels=preds,
                 deep_pred_labels=d['deep_pred'])
        print(f'[{split}] pool acc={acc:.4f} mF1={mf1:.4f} | deep acc={deep_acc:.4f} '
              f'mF1={deep_mf1:.4f} | pseudo-labeled {stats["frac_pseudo_labeled"]:.3f} '
              f'(PL acc={pl_acc if pl_acc is None else round(pl_acc, 4)}) | '
              f'any-aging {stats["frac_any_aging"]:.3f} | {stats["runtime_s"]}s', flush=True)

    summary = dict(
        method='DroidEvolver++ (Kan et al. AISec 2021 fixes on Xu et al. EuroS&P 2019), WF port',
        config=vars(args), pool=[n for n, _ in pool],
        day0_sanity=sanity, per_split=weekly,
        total_runtime_s=round(time.time() - t0, 1))
    with open(out_dir / 'summary.json', 'w') as f:
        json.dump(summary, f, indent=2)
    print(f'[done] wrote {out_dir}/summary.json  total {summary["total_runtime_s"]}s', flush=True)


if __name__ == '__main__':
    main()
