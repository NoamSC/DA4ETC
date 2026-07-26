#!/usr/bin/env python
"""
DroidEvolver++ baseline (labelless pseudo-label self-updating model pool)
for the frozen-source weekly benchmark.

Method provenance
-----------------
DroidEvolver (Xu et al., EuroS&P 2019) maintains a pool of five heterogeneous
ONLINE LINEAR learners that self-update with the pool's own pseudo-labels,
zero true labels. Per (sample, model) a Juvenilization Indicator (JI) -- the
rank of the sample's decision margin among a fixed-size "app buffer" of
same-class exemplars -- decides which models are "aging" on that sample;
aging models are excluded from the ensemble prediction and updated online
with the non-aging ensemble's pseudo-label.

This implements the DroidEvolver++ variant of Kan, Pendlebury, Pierazzi &
Cavallaro, "Investigating Labelless Drift Adaptation for Malware Detection"
(AISec 2021), i.e. DroidEvolver with ALL of their fixes:
  F1. ensemble decision = MAJORITY VOTE of the non-aging models' hard labels
      (not the weighted sum of raw decision scores, which is dominated by
      whichever learner has the largest output magnitude);
  F2. NO upper JI threshold: a model ages only when JI < ji_lower (the
      original also aged models on high-confidence predictions, discarding
      the best pseudo-labels);
  F3. class-conditional app-buffer replacement with a FIXED class ratio
      (original random replacement skews the buffer toward the majority
      class and can wipe out classes entirely). Here the per-class buffer
      capacity is fixed proportional to the labeled reference week's class
      distribution;
  F4. buffer JI/decision scores are RECOMPUTED when a model updates
      (original kept stale scores). We amortize the recompute to every
      --refresh_every processed samples (exact recompute per update is
      O(|buffer| * n_classes * dim) and prohibitive at 180 classes);
  F5. uncertainty-aware pseudo-label selection (their Sec. 5.1, the
      labelless mode): only consume a pseudo-label when the non-aging
      models' mean JI >= conf_threshold (0.5) and the JI std <=
      unc_threshold (0.1).
Threshold defaults are the values published in Kan et al. (ji_lower=0.3,
conf=0.5, unc=0.1, buffer size ~2000); we do not re-tune them because the
benchmark's zero-label protocol provides no labeled post-deployment
calibration month (Kan et al. tuned on a labeled later month).

Port to this benchmark (documented deviations)
----------------------------------------------
* Binary malware detection -> 180-class ETC. The multiclass generalization:
  decision score of a sample under model j = top-vs-second margin; a buffer
  entry's score = margin of its assigned class vs best other class; JI_j(x)
  = fraction of buffer entries of model-j's predicted class with stored
  margin < x's margin (JI is exactly the in-class confidence rank, matching
  the binary "distance from the hyperplane" semantics: low JI = anomalously
  unconfident = aging; DE++'s removed upper threshold would have flagged
  high-confidence points).
* Feature space: frozen 600-d deep embeddings from the week-16 source model
  (cached vanilla inference), standardized with a week-16-fit scaler.
  DroidEvolver's open "evolving feature set" mechanism is moot for a fixed
  dense embedding space and is dropped.
* Pool: the original five learners are PA, OGD, AROW, RDA, Ada-FOBOS
  (binary, libol). AROW/RDA/Ada-FOBOS have no multiclass sklearn
  equivalents; we keep the pool's identity (5 heterogeneous online linear
  learners) with PassiveAggressive, Perceptron, SGD-hinge (=OGD),
  SGD-logloss, SGD-modifiedhuber.

Protocol
--------
Source = WEEK-2022-16 embedded subset of the cached frozen-model inference
(results/inference_auditfix/week_16_vanilla_bs64), 70/30 train/sanity split.
Weeks 17..52 are streamed IN ORDER, one sample at a time, zero true labels.
Evaluation is on the embedded subset (10% of the standard 10% weekly sample
-- embedding_indices identifies the flows); the frozen deep model's
predictions on the identical flows are stored alongside for comparison.

Output: results/inference/baseline_droidevolver_w16/WEEK-2022-XX.npz with
true_labels / pred_labels (pool) / deep_pred_labels / embedding_indices,
plus summary.json (per-week accuracy/macro-F1, aging + pseudo-label rates,
pseudo-label accuracy, model ages, frozen-pool control).

Usage:
    python scripts/baselines/droidevolver_pp.py                 # full run
    python scripts/baselines/droidevolver_pp.py --weeks 17 18   # smoke test
"""

# --- repo path bootstrap (same as other scripts) ---
import sys as _sys
from pathlib import Path as _Path
_root = _Path(__file__).resolve().parents[2]
for _p in [_root, *sorted((_root / 'scripts').glob('*'))]:
    if _p.is_dir() and str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))
# --- end bootstrap ---

import argparse
import json
import time
from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import PassiveAggressiveClassifier, Perceptron, SGDClassifier
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler

REPO = _root
# FS-Net backbone variant: frozen 256-d FS-Net source-16 embeddings.
VANILLA_DIR = REPO / 'results/inference/fsnet_source16'
N_CLASSES = 180
EMB_DIM = 256  # FS-Net embedding dim (auto-detected from the NPZ in main())


# --------------------------------------------------------------------------
# Model pool
# --------------------------------------------------------------------------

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

    def scores(self, x):
        """(n_models, n_classes) decision scores for one sample."""
        return self.W.reshape(self.n * N_CLASSES, EMB_DIM) @ x \
            .reshape(EMB_DIM) .astype(np.float64) \
            .reshape(EMB_DIM) @ np.ones(1) if False else \
            (self.W @ x.astype(np.float64)) + self.b

    def batch_scores(self, j, X):
        """(N, n_classes) scores of model j on batch X."""
        return X.astype(np.float64) @ self.W[j].T + self.b[j]


def margins_for_assigned(scores, cls):
    """Margin of each row's ASSIGNED class vs best other class.
    scores: (N, C) float64, cls: (N,) int -> (N,) float64."""
    n = scores.shape[0]
    s_c = scores[np.arange(n), cls]
    tmp = scores.copy()
    tmp[np.arange(n), cls] = -np.inf
    return s_c - tmp.max(axis=1)


# --------------------------------------------------------------------------
# App buffer (DE++ F3: fixed class ratio, class-conditional replacement)
# --------------------------------------------------------------------------

class AppBuffer:
    def __init__(self, train_X, train_y, n_models, total_size, cap_min, cap_max, rng):
        counts = np.bincount(train_y, minlength=N_CLASSES)
        p = counts / max(counts.sum(), 1)
        self.cap = np.clip(np.round(total_size * p).astype(int), cap_min, cap_max)
        self.cap[counts == 0] = 0                       # class absent in reference week
        self.offset = np.concatenate([[0], np.cumsum(self.cap)])[:-1]
        N = int(self.cap.sum())
        self.emb = np.zeros((N, EMB_DIM), dtype=np.float64)
        self.cls = np.zeros(N, dtype=np.int64)
        self.count = np.zeros(N_CLASSES, dtype=int)     # filled slots per class
        self.ptr = np.zeros(N_CLASSES, dtype=int)       # ring pointer per class
        self.margins = np.zeros((n_models, N), dtype=np.float64)
        self.n_models = n_models
        # initial fill from labeled reference data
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
        """DE++ F4: recompute stored decision margins of buffer entries for model j."""
        m = self.filled_mask()
        if not m.any():
            return
        sc = pool_state.batch_scores(j, self.emb[m])
        self.margins[j, m] = margins_for_assigned(sc, self.cls[m])

    def ji(self, j, c, margin):
        """Rank of `margin` among model-j margins of class-c buffer entries.
        Low JI = anomalously unconfident for this class = aging signal."""
        k = self.count[c]
        if k == 0:
            return 0.5
        sl = slice(self.offset[c], self.offset[c] + k)
        return float(np.count_nonzero(self.margins[j, sl] < margin)) / k

    def insert(self, x, c, pool_state):
        """Class-conditional FIFO replacement (DE++ F3), immediate score for entry."""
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
        sc = (pool_state.W @ x.astype(np.float64)) + pool_state.b   # (n_models, C)
        s_c = sc[:, c].copy()
        sc[:, c] = -np.inf
        self.margins[:, pos] = s_c - sc.max(axis=1)


# --------------------------------------------------------------------------
# DroidEvolver++ streaming
# --------------------------------------------------------------------------

def pool_predict_sample(scores, active):
    """DE++ F1: majority vote of hard labels among `active` models.
    Ties broken by summed decision scores over the tied classes (score used
    ONLY as tie-break, never as the primary decision)."""
    preds = scores[active].argmax(axis=1)
    votes = np.bincount(preds, minlength=N_CLASSES)
    top = votes.max()
    tied = np.flatnonzero(votes == top)
    if len(tied) == 1:
        return int(tied[0])
    tie_sc = scores[active][:, tied].sum(axis=0)
    return int(tied[int(tie_sc.argmax())])


def run_week(X, pool_state, buffer, args, rng):
    """Stream one week. Returns (pool_preds, week_stats_dict, pseudo_records)."""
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
        scores = (pool_state.W @ x.astype(np.float64)) + pool_state.b   # (M, C)
        model_pred = scores.argmax(axis=1)
        part = np.partition(scores, N_CLASSES - 2, axis=1)
        model_margin = part[:, -1] - part[:, -2]
        ji = np.array([buffer.ji(j, model_pred[j], model_margin[j])
                       for j in range(n_models)])
        aging = ji < args.ji_lower          # DE++ F2: lower threshold only
        aging_counts += aging
        na = int(aging.sum())
        sum_num_aging += na
        if na > 0:
            n_any_aging += 1

        if na == n_models:                  # all aging: predict with full pool, no update
            n_all_aging += 1
            preds[i] = pool_predict_sample(scores, np.ones(n_models, dtype=bool))
            continue

        active = ~aging
        y_hat = pool_predict_sample(scores, active)
        preds[i] = y_hat

        if na == 0:                         # nothing to juvenilize
            continue

        # DE++ F5: uncertainty-aware pseudo-label selection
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

    for j in np.flatnonzero(dirty):         # week-end refresh
        buffer.refresh_model(j, pool_state)

    stats = dict(
        n_samples=int(n),
        frac_any_aging=n_any_aging / n,
        frac_all_aging=n_all_aging / n,
        mean_num_aging=sum_num_aging / n,
        frac_pseudo_labeled=n_updated / n,
        frac_selection_rejected=n_rejected / n,
        aging_rate_per_model=(aging_counts / n).tolist(),
        updates_per_model_this_week=updates_per_model.tolist(),
    )
    return preds, stats, (np.array(pseudo_idx, dtype=int), np.array(pseudo_lab, dtype=int))


# --------------------------------------------------------------------------

def load_week(week):
    f = VANILLA_DIR / f'WEEK-2022-{week:02d}.npz'
    d = np.load(f)
    ei = d['embedding_indices']
    return dict(
        emb=d['embeddings'].astype(np.float64),
        true=d['true_labels'][ei],
        deep_pred=d['pred_labels'][ei],
        emb_idx=ei,
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[1])
    ap.add_argument('--weeks', type=int, nargs='+', default=list(range(17, 53)))
    ap.add_argument('--ji_lower', type=float, default=0.3,
                    help='DE++ lower JI threshold (upper eliminated)')
    ap.add_argument('--conf_threshold', type=float, default=0.5,
                    help='DE++ 5.1: min mean JI of non-aging models to accept pseudo-label')
    ap.add_argument('--unc_threshold', type=float, default=0.1,
                    help='DE++ 5.1: max JI std of non-aging models to accept pseudo-label')
    ap.add_argument('--buffer_size', type=int, default=2000)
    ap.add_argument('--buffer_cap_min', type=int, default=4)
    ap.add_argument('--buffer_cap_max', type=int, default=100)
    ap.add_argument('--refresh_every', type=int, default=256,
                    help='amortization interval (samples) for DE++ buffer-score recompute')
    ap.add_argument('--init_epochs', type=int, default=3)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--output_dir', type=str,
                    default=str(REPO / 'results/inference/fsnet_droidevolver_w16'))
    ap.add_argument('--no_resume', action='store_true',
                    help='ignore an existing checkpoint and start fresh')
    args = ap.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / 'checkpoint.joblib'
    rng = np.random.RandomState(args.seed)
    t0 = time.time()

    ckpt = None
    if ckpt_path.exists() and not args.no_resume:
        ckpt = joblib.load(ckpt_path)
        print(f'[resume] loaded {ckpt_path}: '
              f'{len(ckpt["weekly"])} weeks already done', flush=True)

    if ckpt is None:
        # ---- reference week (labeled) --------------------------------------
        ref = load_week(16)
        # auto-detect embedding dim from the frozen NPZ (FS-Net=256, mm=600)
        global EMB_DIM
        EMB_DIM = int(ref['emb'].shape[1])
        n_ref = ref['emb'].shape[0]
        perm = rng.permutation(n_ref)
        n_tr = int(0.7 * n_ref)
        tr_idx, ho_idx = perm[:n_tr], perm[n_tr:]
        scaler = StandardScaler().fit(ref['emb'][tr_idx])
        Xtr = scaler.transform(ref['emb'][tr_idx])
        ytr = ref['true'][tr_idx]
        Xho = scaler.transform(ref['emb'][ho_idx])
        yho = ref['true'][ho_idx]
        print(f'[init] week-16 embedded subset: {n_ref} flows, '
              f'{len(np.unique(ref["true"]))} classes present; train {n_tr} / holdout {len(ho_idx)}',
              flush=True)

        # ---- pool init: shuffled partial_fit passes with the FULL 0..179 label
        # space (fit() would drop classes absent from week 16) -----------------
        pool = make_pool(args.seed)
        classes = np.arange(N_CLASSES)
        for name, m in pool:
            for ep in range(args.init_epochs):
                order = rng.permutation(n_tr)
                m.partial_fit(Xtr[order], ytr[order], classes=classes if ep == 0 else None)
        pool_state = PoolState(pool)

        # sanity: in-distribution pool vs frozen deep head, identical flows
        sanity = {}
        ho_scores = np.stack([pool_state.batch_scores(j, Xho) for j in range(len(pool))])
        per_model_acc = {pool[j][0]: float((ho_scores[j].argmax(1) == yho).mean())
                         for j in range(len(pool))}
        vote = np.zeros((len(yho), N_CLASSES), dtype=np.int32)
        for j in range(len(pool)):
            vote[np.arange(len(yho)), ho_scores[j].argmax(1)] += 1
        pool_ho_pred = vote.argmax(axis=1)
        deep_ho = ref['deep_pred'][ho_idx]
        sanity['pool_member_acc'] = per_model_acc
        sanity['pool_majority_acc'] = float((pool_ho_pred == yho).mean())
        sanity['pool_majority_macro_f1'] = float(f1_score(yho, pool_ho_pred, average='macro'))
        sanity['deep_head_acc'] = float((deep_ho == yho).mean())
        sanity['deep_head_macro_f1'] = float(f1_score(yho, deep_ho, average='macro'))
        print(f'[sanity] week-16 holdout: pool majority acc={sanity["pool_majority_acc"]:.4f} '
              f'(members: {per_model_acc}) vs deep head acc={sanity["deep_head_acc"]:.4f}', flush=True)

        # frozen copies for the no-update control
        W0, b0 = pool_state.W.copy(), pool_state.b.copy()

        # ---- buffer ----------------------------------------------------------
        buffer = AppBuffer(Xtr, ytr, len(pool), args.buffer_size,
                           args.buffer_cap_min, args.buffer_cap_max, rng)
        for j in range(len(pool)):
            buffer.refresh_model(j, pool_state)
        print(f'[init] buffer: {int(buffer.cap.sum())} slots, {int(buffer.count.sum())} filled, '
              f'{int((buffer.cap > 0).sum())} classes', flush=True)

        weekly = []
        cum_updates = np.zeros(len(pool), dtype=np.int64)
    else:
        pool = ckpt['pool']
        scaler = ckpt['scaler']
        buffer = AppBuffer.__new__(AppBuffer)
        buffer.__dict__.update(ckpt['buffer_state'])
        sanity = ckpt['sanity']
        W0, b0 = ckpt['W0'], ckpt['b0']
        weekly = ckpt['weekly']
        cum_updates = ckpt['cum_updates']
        pool_state = PoolState(pool)

    # ---- stream weeks in order -------------------------------------------
    done_weeks = {w['week'] for w in weekly}
    for week in sorted(args.weeks):
        if week in done_weeks:
            continue
        tw = time.time()
        d = load_week(week)
        X = scaler.transform(d['emb'])
        preds, stats, (p_idx, p_lab) = run_week(X, pool_state, buffer, args, rng)

        acc = float((preds == d['true']).mean())
        mf1 = float(f1_score(d['true'], preds, average='macro'))
        deep_acc = float((d['deep_pred'] == d['true']).mean())
        deep_mf1 = float(f1_score(d['true'], d['deep_pred'], average='macro'))
        # frozen-pool control (initial weights, majority vote, no updates)
        sc0 = np.stack([X @ W0[j].T + b0[j] for j in range(len(pool))])
        v0 = np.zeros((X.shape[0], N_CLASSES), dtype=np.int32)
        for j in range(len(pool)):
            v0[np.arange(X.shape[0]), sc0[j].argmax(1)] += 1
        static_pred = v0.argmax(axis=1)
        static_acc = float((static_pred == d['true']).mean())
        static_mf1 = float(f1_score(d['true'], static_pred, average='macro'))
        # pseudo-label quality (diagnostic only -- labels never fed back)
        pl_acc = float((p_lab == d['true'][p_idx]).mean()) if len(p_idx) else None

        cum_updates += np.array(stats['updates_per_model_this_week'])
        stats.update(week=week, acc=acc, macro_f1=mf1,
                     deep_acc=deep_acc, deep_macro_f1=deep_mf1,
                     static_pool_acc=static_acc, static_pool_macro_f1=static_mf1,
                     pseudo_label_acc=pl_acc,
                     cumulative_updates_per_model=cum_updates.tolist(),
                     runtime_s=round(time.time() - tw, 1))
        weekly.append(stats)
        np.savez(out_dir / f'WEEK-2022-{week:02d}.npz',
                 true_labels=d['true'], pred_labels=preds,
                 deep_pred_labels=d['deep_pred'], embedding_indices=d['emb_idx'])
        # preemption-safe checkpoint at the (consistent) week boundary
        tmp = ckpt_path.with_suffix('.joblib.tmp')
        joblib.dump(dict(pool=pool, scaler=scaler, buffer_state=dict(buffer.__dict__),
                         sanity=sanity, W0=W0, b0=b0, weekly=weekly,
                         cum_updates=cum_updates), tmp)
        tmp.rename(ckpt_path)
        print(f'[week {week}] pool acc={acc:.4f} mF1={mf1:.4f} | deep acc={deep_acc:.4f} '
              f'mF1={deep_mf1:.4f} | frozen-pool acc={static_acc:.4f} | '
              f'pseudo-labeled {stats["frac_pseudo_labeled"]:.3f} '
              f'(PL acc={pl_acc if pl_acc is None else round(pl_acc, 4)}) | '
              f'any-aging {stats["frac_any_aging"]:.3f} all-aging {stats["frac_all_aging"]:.3f} '
              f'| {stats["runtime_s"]}s', flush=True)

    summary = dict(
        method='DroidEvolver++ (Kan et al., AISec 2021 fixes on Xu et al., EuroS&P 2019)',
        config=vars(args),
        pool=[n for n, _ in pool],
        notes=('Zero real labels after week 16. JI = in-class confidence rank vs app '
               'buffer; aging iff JI < ji_lower (no upper threshold, DE++). Pseudo-label '
               '= majority vote of non-aging models, accepted iff mean JI>=conf and '
               'std JI<=unc (DE++ 5.1). Buffer replacement is class-conditional with '
               'fixed class ratio (DE++); buffer scores refreshed every refresh_every '
               'samples (amortized DE++ recompute). Evaluation on the embedded subset '
               '(10% of the standard 10% weekly sample, embedding_indices).'),
        week16_sanity=sanity,
        weekly=weekly,
        total_runtime_s=round(time.time() - t0, 1),
    )
    with open(out_dir / 'summary.json', 'w') as f:
        json.dump(summary, f, indent=2)
    print(f'[done] wrote {out_dir}/summary.json  total {summary["total_runtime_s"]}s', flush=True)


if __name__ == '__main__':
    main()
