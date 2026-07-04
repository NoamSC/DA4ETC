#!/usr/bin/env python
"""
PER-CLUSTER (local linear) vs GLOBAL-HEAD repair on CESNET-TLS-Year22.
=====================================================================

Human hypothesis: the deployed repair fits ONE global multinomial-LR head per
week over all 180 classes on the "paid bank" (source-week labels + K purchased
few-shot labels). Because CESNET drift is TELEPORTATION, a degraded class should
be BIMODAL in the frozen 600-d embedding space -- an OLD source-week mode + a NEW
post-drift mode. A single global linear head must compromise across both modes; a
LOCAL LR per cluster/mode (source labels -> old mode, purchased labels -> new
mode, each with its own boundary) might beat it.

This script, restricted to DEGRADED forward weeks (f1_ref[c]-F1_true[w,c]>0.15,
Ntrue>=30), runs three studies, in BOTH regimes (week-16 clean source, week-1
degraded source):

STUDY 1 -- BIMODALITY (the premise). For every degraded (class,week): source-mode
  = REF_WEEK embeddings of c; new-mode = current-week embeddings of c.
    - origin linear-probe AUC (source=0 vs current=1, disjoint 50/50): high =>
      the two modes are linearly separable (genuinely displaced).
    - normalized centroid gap = ||mu_src-mu_cur|| / mean within-mode RMS spread:
      >1 => centroids further apart than the modes are wide (teleported, not just
      diffused).
  A class-week is called TWO-MODED if AUC>0.90 AND norm_gap>1.0.

STUDY 2/3 -- PER-CLUSTER vs GLOBAL HEAD (present-class macro-F1 on a held-out 40%
  of the current week; identical eval set for every method):
    - deployed         : frozen softmax head pred_labels (the live system)
    - ncm_swap         : source NCM, degraded protos swapped to purchased-shot mean
    - source_only      : LR on source bank only (old mode)
    - purchased_only   : LR on K purchased current shots only (new mode)
    - global_head      : LR on paid bank (source cap + K purchased) -- THE BASELINE
    - percluster{K}    : k-means(K) on paid bank, local LR per cluster, route test
    - modesplit        : each class -> <=2 sub-labels (KMeans2), 1 global LR, remap
    - oracle           : LR on the FULL current-week 60% train (abundant labels) --
                         the linear-head CEILING (retrain-with-frozen-features)
  Study 2 (piecewise-linearity control) additionally fits global/percluster/
  modesplit on the SAME current-week-train labels the oracle sees, isolating head
  FORM from training data.

CPU-only. Sharded by (regime, week) for SLURM arrays.
"""
import argparse, glob, json, os, sys, time
from pathlib import Path
import numpy as np
import warnings
warnings.filterwarnings('ignore')

ROOT = "/home/anatbr/students/noamshakedc/da4etc"
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts/analysis"))
import few_shot_repair_loop as F     # load_week_embeddings, class_prototypes, ncm_predict, macro_f1
from sklearn.linear_model import LogisticRegression
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score

REGIMES = {
    'week_16': dict(ref=16, cache='figs/isolation_w16/isolation_scores_cache.npz',
                    inf='results/inference_auditfix/week_16_vanilla_bs64'),
    'week_1':  dict(ref=1,  cache='figs/isolation/isolation_scores_cache.npz',
                    inf='results/inference_auditfix/week_1_vanilla_bs64'),
}
DELTA_DEG = 0.15
N_MIN = 30
K_PURCH = 10          # purchased shots per degraded class (the paid few-shot budget)
HEAD_CAP = 150        # source-bank cap per class (matches jr --head_cap 150)
MIN_PER = 8           # min current-week samples for a class to enter the split
TRAIN_FRAC = 0.6
KSWEEP = [4, 8, 16]
S2_K = 8              # representative K for the Study-2 piecewise-linearity control
PCA_DIM = 64         # dim reduction (StandardScaler->PCA) for all LR/KMeans heads
SEED = 0
N_CLASSES = 180
AUC_THR, GAP_THR = 0.90, 1.0


def macro_present(true, pred):
    """Macro-F1 over classes present in the eval (test) set."""
    return F.macro_f1(true, pred, np.unique(true))


def fit_lr(X, y, max_iter=150, C=1.0):
    # n_jobs=1: lbfgs-multinomial is single-solver; parallelism comes from BLAS
    # threads, so n_jobs>1 only oversubscribes against OMP_NUM_THREADS.
    return LogisticRegression(max_iter=max_iter, C=C, class_weight='balanced',
                              solver='lbfgs', n_jobs=1).fit(X, y)


def win_split(lab, present, seed=SEED):
    rng = np.random.default_rng(seed)
    tr, te = [], []
    for c in present:
        ci = np.where(lab == c)[0]
        rng.shuffle(ci)
        k = max(3, int(len(ci) * TRAIN_FRAC))
        tr += list(ci[:k]); te += list(ci[k:])
    return np.array(tr), np.array(te)


def percluster_predict(Xtr, ytr, Xte, K, glob_lr, min_cluster=60, seed=SEED):
    if K <= 1:
        return glob_lr.predict(Xte), dict(n_local=0, n_fallback=1)
    km = KMeans(n_clusters=K, n_init=4, random_state=seed).fit(Xtr)
    tr_c = km.labels_; te_c = km.predict(Xte)
    pred = np.empty(len(Xte), dtype=ytr.dtype)
    n_local = n_fallback = 0
    for k in range(K):
        te_mask = te_c == k
        if not te_mask.any():
            continue
        tr_mask = tr_c == k
        if tr_mask.sum() >= min_cluster and len(np.unique(ytr[tr_mask])) >= 2:
            lr = fit_lr(Xtr[tr_mask], ytr[tr_mask], max_iter=120)
            pred[te_mask] = lr.predict(Xte[te_mask]); n_local += 1
        else:
            pred[te_mask] = glob_lr.predict(Xte[te_mask]); n_fallback += 1
    return pred, dict(n_local=n_local, n_fallback=n_fallback)


def modesplit_predict(Xtr, ytr, Xte, max_modes=2, min_for_split=20, seed=SEED):
    sub = np.empty(len(ytr), dtype=np.int64); sub_to_parent = {}; nid = 0
    for c in np.unique(ytr):
        ci = np.where(ytr == c)[0]
        if len(ci) >= min_for_split:
            km = KMeans(n_clusters=max_modes, n_init=4, random_state=seed).fit(Xtr[ci])
            for m in range(max_modes):
                mm = km.labels_ == m
                if mm.any():
                    sub[ci[mm]] = nid; sub_to_parent[nid] = c; nid += 1
        else:
            sub[ci] = nid; sub_to_parent[nid] = c; nid += 1
    lr = fit_lr(Xtr, sub, max_iter=120)
    sub_pred = lr.predict(Xte)
    return np.array([sub_to_parent[s] for s in sub_pred])


def bimodality(src_emb, src_lab, emb, lab, deg_classes, min_src=15, min_cur=15):
    rows = []
    rng = np.random.default_rng(SEED)
    for c in deg_classes:
        wi = np.where(lab == c)[0]; si = np.where(src_lab == c)[0]
        if len(wi) < min_cur or len(si) < min_src:
            continue
        Xs = src_emb[si]; Xw = emb[wi]
        ns, nw = len(Xs), len(Xw)
        ps = rng.permutation(ns); pw = rng.permutation(nw)
        s_tr, s_te = ps[:ns // 2], ps[ns // 2:]; w_tr, w_te = pw[:nw // 2], pw[nw // 2:]
        Xtr = np.vstack([Xs[s_tr], Xw[w_tr]]); ytr = np.r_[np.zeros(len(s_tr)), np.ones(len(w_tr))]
        Xte = np.vstack([Xs[s_te], Xw[w_te]]); yte = np.r_[np.zeros(len(s_te)), np.ones(len(w_te))]
        try:
            lr = LogisticRegression(max_iter=500, C=1.0).fit(Xtr, ytr)
            auc = float(roc_auc_score(yte, lr.decision_function(Xte)))
        except Exception:
            auc = float('nan')
        mu_s = Xs.mean(0); mu_w = Xw.mean(0)
        gap = float(np.linalg.norm(mu_s - mu_w))
        wstd = 0.5 * (np.sqrt(((Xs - mu_s) ** 2).sum(1).mean()) +
                      np.sqrt(((Xw - mu_w) ** 2).sum(1).mean()))
        norm_gap = float(gap / (wstd + 1e-9))
        two_moded = bool(auc > AUC_THR and norm_gap > GAP_THR)
        rows.append(dict(cls=int(c), auc=auc, norm_gap=norm_gap,
                         two_moded=two_moded, n_src=int(len(si)), n_cur=int(len(wi))))
    return rows


def run_regime(regime, weeks_subset=None, quick=False):
    cfg = REGIMES[regime]; ref = cfg['ref']
    os.environ['REPAIR_INF_DIR'] = os.path.join(ROOT, cfg['inf'])
    import importlib
    importlib.reload(F)  # pick up INF_DIR env for this regime
    P = np.load(os.path.join(ROOT, cfg['cache']))
    wn = P['week_nums']; Nt = P['Ntrue']; F1t = P['F1_true']; f1ref = P['f1_ref']
    row_of = {int(wn[i]): i for i in range(len(wn))}
    fwd = sorted(int(w) for w in wn if w > ref and int(w) in row_of)
    if weeks_subset is not None:
        fwd = [w for w in fwd if w in weeks_subset]
    if quick:
        fwd = fwd[:2]

    src_emb, src_lab = F.load_week_embeddings(ref)
    src_emb = src_emb.astype('f4')
    src_protos, src_counts = F.class_prototypes(src_emb, src_lab, N_CLASSES)
    src_valid = src_counts > 0
    # capped source bank (matches jr head_cap)
    rng0 = np.random.default_rng(SEED)
    bank_idx = []
    for c in np.where(src_valid)[0]:
        ci = np.where(src_lab == c)[0]
        if len(ci) > HEAD_CAP:
            ci = ci[rng0.choice(len(ci), HEAD_CAP, replace=False)]
        bank_idx.append(ci)
    bank_idx = np.concatenate(bank_idx)
    bank_emb = src_emb[bank_idx]; bank_lab = src_lab[bank_idx].astype(np.int64)
    # StandardScaler -> PCA fit ONCE on the source bank (no leakage), applied
    # identically to every LR/KMeans input: makes lbfgs converge, cuts fit cost
    # ~6x, and keeps all heads on the same features (fair comparison). NCM /
    # deployed stay on RAW 600-d embeddings (paper convention).
    scaler = StandardScaler().fit(bank_emb)
    pca = PCA(n_components=PCA_DIM, random_state=SEED).fit(scaler.transform(bank_emb))
    def proj(X):
        return pca.transform(scaler.transform(X)).astype('f4')
    bank_emb_s = proj(bank_emb)
    print(f'[{regime}] PCA{PCA_DIM} explained var = {pca.explained_variance_ratio_.sum():.3f}', flush=True)
    src_lr = fit_lr(bank_emb_s, bank_lab, max_iter=300)  # source-only head (fixed)

    win_rows = []; bimodal_rows = []
    for w in fwd:
        r = row_of[w]
        deg = [c for c in range(N_CLASSES)
               if (f1ref[c] - F1t[r, c]) > DELTA_DEG and Nt[r, c] >= N_MIN]
        if not deg:
            continue
        emb, lab = F.load_week_embeddings(w); emb = emb.astype('f4'); lab = lab.astype(np.int64)
        emb_s = proj(emb)   # scaled+PCA copy for LR/KMeans heads
        d_inf = np.load(os.path.join(ROOT, cfg['inf'], f'WEEK-2022-{w:02d}.npz'))
        pred_e = d_inf['pred_labels'][d_inf['embedding_indices']].astype(np.int64)

        tw = time.time()
        present = [c for c in np.unique(lab) if (lab == c).sum() >= MIN_PER]
        tr, te = win_split(lab, present)
        if len(te) < 30:
            continue
        yte = lab[te]; Xte = emb[te]; Xte_s = emb_s[te]; dep_pred = pred_e[te]

        # --- purchased shots: K current-week train samples per DEGRADED present class
        rng = np.random.default_rng(SEED)
        deg_present = [c for c in deg if c in present]
        purch_idx = []
        purch_by_c = {}
        tr_set = set(tr.tolist())
        for c in deg_present:
            ci = np.array([i for i in np.where(lab == c)[0] if i in tr_set])
            if len(ci) == 0:
                continue
            kk = min(K_PURCH, len(ci))
            sel = ci[rng.choice(len(ci), kk, replace=False)]
            purch_idx.append(sel); purch_by_c[c] = sel
        purch_idx = np.concatenate(purch_idx) if purch_idx else np.array([], dtype=int)

        # ---- paid bank = source cap + purchased shots (SCALED for LR/KMeans) ----
        if len(purch_idx):
            Xpaid = np.vstack([bank_emb_s, emb_s[purch_idx]])
            ypaid = np.r_[bank_lab, lab[purch_idx]]
        else:
            Xpaid, ypaid = bank_emb_s, bank_lab

        # deployed / ncm_swap (NCM on RAW embeddings)
        dep_f1 = macro_present(yte, dep_pred)
        rep = src_protos.copy(); rv = src_valid.copy()
        for c, sel in purch_by_c.items():
            rep[c] = emb[sel].mean(0); rv[c] = True
        ncm_pred = F.ncm_predict(Xte, rep, rv)
        ncm_f1 = macro_present(yte, ncm_pred)

        # source-only / purchased-only
        src_f1 = macro_present(yte, src_lr.predict(Xte_s))
        if len(purch_idx) and len(np.unique(lab[purch_idx])) >= 2:
            purch_lr = fit_lr(emb_s[purch_idx], lab[purch_idx], max_iter=300)
            purch_f1 = macro_present(yte, purch_lr.predict(Xte_s))
        else:
            purch_f1 = float('nan')

        # ---- global head (THE BASELINE) on paid bank ----
        _t = time.time()
        glob_lr = fit_lr(Xpaid, ypaid, max_iter=300)
        glob_f1 = macro_present(yte, glob_lr.predict(Xte_s))
        print(f'    global {time.time()-_t:.0f}s', flush=True); _t = time.time()
        # per-cluster + mode-split on paid bank
        pc = {}
        for K in KSWEEP:
            p, meta = percluster_predict(Xpaid, ypaid, Xte_s, K, glob_lr)
            pc[K] = dict(f1=macro_present(yte, p), **meta)
        print(f'    percluster {time.time()-_t:.0f}s', flush=True); _t = time.time()
        ms_f1 = macro_present(yte, modesplit_predict(Xpaid, ypaid, Xte_s))
        print(f'    modesplit {time.time()-_t:.0f}s', flush=True); _t = time.time()

        # ---- oracle: LR on FULL current-week train labels (abundant) ----
        Xtr_o, ytr_o = emb_s[tr], lab[tr]
        orac_lr = fit_lr(Xtr_o, ytr_o, max_iter=300)
        orac_f1 = macro_present(yte, orac_lr.predict(Xte_s))
        print(f'    oracle {time.time()-_t:.0f}s', flush=True); _t = time.time()
        # STUDY-2 control: same current-train labels, global(=oracle) vs percluster
        # (one representative K -- isolates head FORM from training data). Modesplit
        # is covered by Study-3; skipped here to keep the 360-class fit cost down.
        p_s2, _ = percluster_predict(Xtr_o, ytr_o, Xte_s, S2_K, orac_lr)
        s2_pc = {S2_K: macro_present(yte, p_s2)}
        s2_ms = float('nan')

        row = dict(regime=regime, w=w, n_deg=len(deg), n_deg_present=len(deg_present),
                   n_present=len(present), n_test=int(len(te)), n_purch=int(len(purch_idx)),
                   deployed=dep_f1, ncm_swap=ncm_f1, source_only=src_f1,
                   purchased_only=purch_f1, global_head=glob_f1,
                   percluster={K: pc[K]['f1'] for K in KSWEEP},
                   pc_meta={K: {kk: pc[K][kk] for kk in ('n_local', 'n_fallback')} for K in KSWEEP},
                   modesplit=ms_f1, oracle=orac_f1,
                   s2_global=orac_f1, s2_percluster=s2_pc, s2_modesplit=s2_ms)
        win_rows.append(row)
        print(f'    study2 {time.time()-_t:.0f}s', flush=True); _t = time.time()
        bimodal_rows += [dict(w=w, **b) for b in bimodality(src_emb, src_lab, emb, lab, deg_present)]
        print(f'    bimodality {time.time()-_t:.0f}s', flush=True)
        pcstr = ",".join("%d:%.3f" % (K, pc[K]['f1']) for K in KSWEEP)
        print(f'[{regime} w{w:>2}] deg={len(deg):>3} pres={len(present):>3} ({time.time()-tw:.0f}s) '
              f'| dep {dep_f1:.3f} ncm {ncm_f1:.3f} src {src_f1:.3f} purch {purch_f1:.3f} '
              f'GLOBAL {glob_f1:.3f} pc{{{pcstr}}} ms {ms_f1:.3f} ORACLE {orac_f1:.3f}', flush=True)
    return win_rows, bimodal_rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--regime', choices=list(REGIMES) + ['both'], default='both')
    ap.add_argument('--weeks', default=None, help='comma-separated week subset')
    ap.add_argument('--shard', default=None, help='i/n e.g. 0/4 (splits forward weeks)')
    ap.add_argument('--quick', action='store_true')
    ap.add_argument('--tag', default='')
    args = ap.parse_args()
    regimes = list(REGIMES) if args.regime == 'both' else [args.regime]
    OUT = Path(ROOT) / 'results/percluster_cesnet'; OUT.mkdir(parents=True, exist_ok=True)

    for regime in regimes:
        weeks_subset = None
        if args.weeks:
            weeks_subset = set(int(x) for x in args.weeks.split(','))
        elif args.shard:
            i, n = map(int, args.shard.split('/'))
            cfg = REGIMES[regime]; P = np.load(os.path.join(ROOT, cfg['cache']))
            fwd = sorted(int(w) for w in P['week_nums'] if w > cfg['ref'])
            weeks_subset = set(fwd[i::n])
        t0 = time.time()
        wr, br = run_regime(regime, weeks_subset, args.quick)
        suffix = args.tag or (f"_shard{args.shard.replace('/', '_')}" if args.shard else '')
        out = OUT / f'percluster_{regime}{suffix}.json'
        json.dump(dict(regime=regime, windows=wr, bimodal=br), open(out, 'w'), indent=2)
        print(f'--- {regime} done in {time.time()-t0:.0f}s -> {out} ---', flush=True)


if __name__ == '__main__':
    main()
