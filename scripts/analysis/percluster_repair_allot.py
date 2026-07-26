#!/usr/bin/env python
"""
PER-CLUSTER (local linear) repair investigation for the closed-world (anonymized)
maintenance benchmark.

Hypothesis (from human): the "paid bank" is CLUSTERED. Teleported classes are
BIMODAL -- an OLD source-week mode + a NEW post-drift (degraded-window) mode. A
single GLOBAL multinomial-LR repair head must compromise across both modes. If the
frozen embedding is genuinely piecewise-linear, a LOCAL LR per cluster (or per mode)
should BEAT the global-LR oracle ceiling (~0.616 macro-F1) and approach retrain
(~0.669). If it does not, the ceiling is the frozen features, not the head.

Three studies:
  (1) BIMODALITY: per degraded class, separation between source-bank mode and
      degraded-window mode (origin-linear-probe AUC + normalized centroid gap +
      2-vs-1-component GMM BIC). How many degraded classes are genuinely bimodal?
  (2) PER-CLUSTER LR: same disjoint 60/40 per-class window split as the 0.616 oracle
      (diag_linear_separability_allot.py). Compare on the SAME window-train / test:
        - global LR (reproduces 0.616)
        - k-means per-cluster local LR, K in {2,4,8,16,32} (route test -> nearest cluster)
        - mode-split global LR (each class split into <=2 sub-labels via KMeans(2),
          one global LR over sub-labels, argmax mapped back to parent class)
      This isolates piecewise-linearity: identical labels, only the head changes.
  (3) SOURCE-vs-PURCHASED interaction (the realistic repair): common test =
      held-out 40% window emb. Train variants:
        - purchased-only (samp_emb 60/class)   [new mode only]
        - source-only (bank_emb ~150/class)    [old mode only]
        - source+purchased global LR           [the actual repair -- possible compromise]
        - source+purchased per-cluster LR       [per-mode routed]
      Quantifies the "compromise cost" of mixing modes in one global head.

CPU-only. Anchors: global-oracle 0.616 / deployed 0.564 / retrain 0.669 (quarter_eq).
"""
import glob, json, os, sys, time
from pathlib import Path
import numpy as np
import warnings
warnings.filterwarnings('ignore')
from sklearn.linear_model import LogisticRegression
from sklearn.cluster import KMeans
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.mixture import GaussianMixture

ROOT = Path('/home/anatbr/students/noamshakedc/da4etc')
PANELS = {'quarter_eq': 13, 'early_eq': 1}
DEG_WIN_START = 23
MIN_PER = 8
TRAIN_FRAC = 0.6
KSWEEP = [2, 4, 8, 16, 32]
SEED = 0


def macro(true, pred):
    c = np.unique(true)
    return f1_score(true, pred, labels=c, average='macro', zero_division=0)


def win_num(p):
    return int(os.path.basename(p).replace('window_', '').replace('.npz', ''))


def retrain_f1(panel, w):
    p = ROOT / f'results/allot_maintenance/retrain_sparse/{panel}/window_{w:02d}.npz'
    if not p.exists():
        return None
    d = np.load(p)
    return macro(d['true_labels'], d['pred_labels'])


def fit_lr(X, y):
    return LogisticRegression(max_iter=1000, C=1.0, class_weight='balanced',
                              n_jobs=4).fit(X, y)


def percluster_predict(Xtr, ytr, Xte, K, min_cluster=40, rng_seed=SEED, glob_lr=None):
    """KMeans(K) on Xtr; local LR per cluster; route Xte to nearest centroid.
    Clusters with <min_cluster pts or <2 classes fall back to a global LR."""
    if glob_lr is None:
        glob_lr = fit_lr(Xtr, ytr)
    if K <= 1:
        return glob_lr.predict(Xte), {'n_local': 0, 'n_fallback': 1}
    km = KMeans(n_clusters=K, n_init=4, random_state=rng_seed).fit(Xtr)
    tr_c = km.labels_
    te_c = km.predict(Xte)
    pred = np.empty(len(Xte), dtype=ytr.dtype)
    n_local = 0
    n_fallback = 0
    for k in range(K):
        te_mask = te_c == k
        if not te_mask.any():
            continue
        tr_mask = tr_c == k
        if tr_mask.sum() >= min_cluster and len(np.unique(ytr[tr_mask])) >= 2:
            lr = fit_lr(Xtr[tr_mask], ytr[tr_mask])
            pred[te_mask] = lr.predict(Xte[te_mask])
            n_local += 1
        else:
            pred[te_mask] = glob_lr.predict(Xte[te_mask])
            n_fallback += 1
    return pred, {'n_local': n_local, 'n_fallback': n_fallback}


def modesplit_predict(Xtr, ytr, Xte, max_modes=2, min_for_split=20, rng_seed=SEED):
    """Each class -> up to max_modes sub-labels via KMeans; single global LR over
    sub-labels; argmax mapped back to parent class. A 'global' head that can bend
    per class if the class is bimodal."""
    sub = np.empty(len(ytr), dtype=np.int64)
    sub_to_parent = {}
    nid = 0
    for c in np.unique(ytr):
        ci = np.where(ytr == c)[0]
        if len(ci) >= min_for_split:
            km = KMeans(n_clusters=max_modes, n_init=4, random_state=rng_seed).fit(Xtr[ci])
            for m in range(max_modes):
                mm = km.labels_ == m
                if mm.any():
                    sub[ci[mm]] = nid
                    sub_to_parent[nid] = c
                    nid += 1
        else:
            sub[ci] = nid
            sub_to_parent[nid] = c
            nid += 1
    lr = fit_lr(Xtr, sub)
    sub_pred = lr.predict(Xte)
    return np.array([sub_to_parent[s] for s in sub_pred])


def load_panel(panel):
    ref = np.load(ROOT / f'results/allot_maintenance/signals/{panel}/ref_stats.npz')
    bank_emb = ref['bank_emb'].astype('f4')
    bank_lab = ref['bank_lab'].astype(np.int64)
    return bank_emb, bank_lab


def win_split(emb, lab, seed=SEED):
    rng = np.random.default_rng(seed)
    tr, te = [], []
    for c in np.unique(lab):
        ci = np.where(lab == c)[0]
        if len(ci) < MIN_PER:
            continue
        rng.shuffle(ci)
        k = max(3, int(len(ci) * TRAIN_FRAC))
        tr += list(ci[:k]); te += list(ci[k:])
    return np.array(tr), np.array(te)


def bimodality_for_window(bank_emb, bank_lab, emb, lab, dep, min_src=15, min_win=15):
    """Per class present in both source bank and degraded window, quantify how far
    the window mode sits from the source mode. Returns list of dicts."""
    rows = []
    for c in np.unique(lab):
        wi = np.where(lab == c)[0]
        si = np.where(bank_lab == c)[0]
        if len(wi) < min_win or len(si) < min_src:
            continue
        Xs = bank_emb[si]; Xw = emb[wi]
        # origin linear-probe AUC (source=0, window=1), disjoint 50/50
        rng = np.random.default_rng(SEED)
        ns, nw = len(Xs), len(Xw)
        ps = rng.permutation(ns); pw = rng.permutation(nw)
        s_tr, s_te = ps[:ns//2], ps[ns//2:]
        w_tr, w_te = pw[:nw//2], pw[nw//2:]
        Xtr = np.vstack([Xs[s_tr], Xw[w_tr]])
        ytr = np.r_[np.zeros(len(s_tr)), np.ones(len(w_tr))]
        Xte = np.vstack([Xs[s_te], Xw[w_te]])
        yte = np.r_[np.zeros(len(s_te)), np.ones(len(w_te))]
        try:
            lr = LogisticRegression(max_iter=500, C=1.0).fit(Xtr, ytr)
            auc = roc_auc_score(yte, lr.decision_function(Xte))
        except Exception:
            auc = np.nan
        # normalized centroid gap: ||mu_s - mu_w|| / mean within-mode std
        mu_s = Xs.mean(0); mu_w = Xw.mean(0)
        gap = np.linalg.norm(mu_s - mu_w)
        wstd = 0.5 * (np.sqrt(((Xs - mu_s) ** 2).sum(1).mean()) +
                      np.sqrt(((Xw - mu_w) ** 2).sum(1).mean()))
        norm_gap = gap / (wstd + 1e-9)
        bic_gain = np.nan  # (2-vs-1 GMM BIC dropped: uninformative, always >0 on pooled)
        # deployed accuracy on this class in the window (degradation severity)
        dep_acc = float((dep[wi] == c).mean())
        rows.append(dict(cls=int(c), auc=float(auc), norm_gap=float(norm_gap),
                         bic_gain=float(bic_gain), dep_acc=dep_acc,
                         n_src=int(len(si)), n_win=int(len(wi))))
    return rows


def main(panels=None):
    panels = panels or list(PANELS)
    OUT = ROOT / 'results/critics_allot'
    OUT.mkdir(parents=True, exist_ok=True)
    results = {}
    for panel in panels:
        t0 = time.time()
        bank_emb, bank_lab = load_panel(panel)
        # source-only LR is identical across windows (fixed bank) -> fit once
        src_lr = fit_lr(bank_emb, bank_lab)
        fs = sorted(glob.glob(str(ROOT / f'exps/allot_multimodal/{panel}/inference/window_*.npz')),
                    key=win_num)
        win_rows = []
        bimodal_rows = []
        for f in fs:
            w = win_num(f)
            if w < DEG_WIN_START:
                continue
            d = np.load(f)
            emb = d['embeddings'].astype('f4')
            lab = d['true_labels'][d['embedding_indices']].astype(np.int64)
            dep = d['pred_labels'][d['embedding_indices']].astype(np.int64)
            tr, te = win_split(emb, lab)
            if len(te) < 30:
                continue
            Xtr, ytr = emb[tr], lab[tr]
            Xte, yte = emb[te], lab[te]
            depf = macro(yte, dep[te])
            rt = retrain_f1(panel, w)

            # ---- Study 2: piecewise-linearity (same window-train labels) ----
            g_lr = fit_lr(Xtr, ytr)
            f_global = macro(yte, g_lr.predict(Xte))
            pc = {}
            for K in KSWEEP:
                p, meta = percluster_predict(Xtr, ytr, Xte, K, glob_lr=g_lr)
                pc[K] = dict(f1=macro(yte, p), **meta)
            ms_pred = modesplit_predict(Xtr, ytr, Xte)
            f_modesplit = macro(yte, ms_pred)

            # ---- Study 3: source-vs-purchased (test = window-test held-out) ----
            sig = np.load(ROOT / f'results/allot_maintenance/signals/{panel}/window_{w:02d}.npz')
            samp_emb = sig['samp_emb'].astype('f4')
            samp_lab = sig['samp_lab'].astype(np.int64)
            # purchased-only
            f_purch = macro(yte, fit_lr(samp_emb, samp_lab).predict(Xte))
            # source-only (cached LR, bank is fixed across windows)
            f_src = macro(yte, src_lr.predict(Xte))
            # mixed global (source + purchased)
            Xmix = np.vstack([bank_emb, samp_emb])
            ymix = np.r_[bank_lab, samp_lab]
            mix_lr = fit_lr(Xmix, ymix)
            f_mix = macro(yte, mix_lr.predict(Xte))
            # per-cluster on mixed (route by cluster) at K=8 (representative)
            f_mix_pc = {}
            for K in (8,):
                p, _ = percluster_predict(Xmix, ymix, Xte, K, min_cluster=60, glob_lr=mix_lr)
                f_mix_pc[K] = macro(yte, p)

            row = dict(w=w, n_test=int(len(te)), n_train=int(len(tr)),
                       deployed=depf, retrain=rt,
                       global_lr=f_global, modesplit=f_modesplit,
                       percluster={K: pc[K]['f1'] for K in KSWEEP},
                       pc_meta={K: {kk: pc[K][kk] for kk in ('n_local', 'n_fallback')} for K in KSWEEP},
                       purchased_only=f_purch, source_only=f_src,
                       mixed_global=f_mix, mixed_percluster=f_mix_pc)
            win_rows.append(row)

            # ---- Study 1: bimodality ----
            bimodal_rows += [dict(w=w, **r) for r in
                             bimodality_for_window(bank_emb, bank_lab, emb, lab, dep)]
            pcstr = ",".join("%d:%.3f" % (K, pc[K]['f1']) for K in KSWEEP)
            print(f'{panel} w{w}: global {f_global:.3f} modesplit {f_modesplit:.3f} '
                  f'pc{{{pcstr}}} | purch {f_purch:.3f} src {f_src:.3f} mix {f_mix:.3f} '
                  f'mixpc8 {f_mix_pc[8]:.3f} | dep {depf:.3f}', flush=True)
        results[panel] = dict(windows=win_rows, bimodal=bimodal_rows)
        with open(OUT / f'percluster_repair_results_{panel}.json', 'w') as fh:
            json.dump({panel: results[panel]}, fh, indent=2)
        print(f'--- {panel} done in {time.time()-t0:.0f}s -> '
              f'percluster_repair_results_{panel}.json ---', flush=True)


if __name__ == '__main__':
    ps = sys.argv[1:] if len(sys.argv) > 1 else None
    main(ps)
