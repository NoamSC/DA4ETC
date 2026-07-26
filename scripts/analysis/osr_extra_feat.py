#!/usr/bin/env python
"""
FEATURE / EMBEDDING-SPACE OSR / OOD detectors for the CESNET-TLS drift monitor.
================================================================================

Sibling file to scripts/analysis/osr_methods.py (which owns the LOGIT/SOFTMAX
group + shared Part-A machinery). This file adds the FEATURE-SPACE group and is
kept SEPARATE on purpose (osr_methods.py is edited concurrently by other agents).

We reuse the EXACT Part-A detection protocol so AUROCs are directly comparable to
the existing methods + BBSE residual:

  per-flow OOD score (higher = more OOD)
    -> per predicted-application REGION residual
       (mean over embedding-subsample flows PREDICTED into region c,
        minus the reference-week per-region mean)
    -> AUROC for detecting degraded application-weeks
       ground truth: (f1_ref[c] - F1_true[w,c]) > 0.15 & Ntrue >= 30  = degraded
                     drop <= 0.05                                     = healthy
       arrays f1_ref / F1_true / Ntrue from figs/isolation_w16/isolation_scores_cache.npz

Methods (all NEW, none overlap plain-Maha / NNDR / NCM / OpenMax / PostMax which
already live in osr_methods.py):
  knn      : Deep kNN OOD -- k-th (k=50) nearest-neighbour L2 distance to a
             capped per-class reference-embedding set (Sun et al. 2022).
  rmd      : Relative Mahalanobis -- Maha to nearest class Gaussian MINUS Maha to
             a single global background Gaussian (Ren et al. 2021).
  vim      : Virtual-logit Matching -- residual norm in the principal null-space
             of reference features, alpha-scaled and combined with energy
             (Wang et al. 2022). Logit weights approximated from reference
             features (documented below).
  she      : Simplified Hopfield Energy -- negative max dot-product to per-class
             stored patterns (class means) (Zhang et al. 2023).
  maxcos   : negative max cosine similarity to class centroids (angular-native
             for ArcFace; L2-normalised).
  nnguide  : NN-guide -- energy modulated by kNN density to the reference bank
             (Park et al. 2023). [bonus]

Backbones (run BOTH):
  arcface : results/inference_auditfix/week_16_arcface_bs64  (angular; L2-norm)
  ce      : results/inference_auditfix/week_16_vanilla_bs64  (raw features)

For ArcFace, distance/cosine methods operate on L2-normalised (hypersphere)
embeddings -- the geometry the margin was trained on. energy for vim/nnguide uses
30*cosine_logits from the .npz (arcface) or a reconstructed linear head (CE).

Reference statistics (class means/cov, kNN reference bank, null-space) are fit on
the REFERENCE-week embeddings ONLY.

Output: results/critics/osr_bench_feat.json  (incremental-safe)
  {method: {arcface_auroc, ce_auroc, n_degraded, n_healthy}}
"""
import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
from scipy.special import logsumexp
from sklearn.metrics import roc_auc_score

ROOT = Path('/home/anatbr/students/noamshakedc/da4etc')
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts/analysis'))

from scripts.analysis.precision_isolation_ablation import (  # noqa: E402
    DELTA_DEG, EPS_HEALTHY, N_MIN, N_MIN_EMB, load_week, per_class_f1,
)

CACHE = ROOT / 'figs/isolation_w16/isolation_scores_cache.npz'
ARCFACE_SCALE = 30.0
KNN_K = 50
# per-class cap on the reference kNN / NN-guide bank. 120/class -> ~16k bank,
# which keeps the k=50-th neighbour meaningful while bounding the [Nsub x bank]
# distance matrix (a 400/class = 72k bank makes each week's kNN ~80s and the
# full 36-week x 2-backbone sweep multi-hour for no AUROC gain).
KNN_CAP = 120
VIM_NULL_DIM = 256     # principal-null-space dimension for ViM (D=600)


# ══════════════════════════════════════════════════════════════════════════
# representation helpers
# ══════════════════════════════════════════════════════════════════════════
def l2norm(emb):
    return emb / (np.linalg.norm(emb, axis=1, keepdims=True) + 1e-12)


def load_cosine_logits(path, eidx):
    d = np.load(path)
    return ARCFACE_SCALE * d['cosine_logits'][eidx].astype(np.float64)


def logits_ce(emb, W, b):
    return emb @ W.T + b


def load_ce_head(checkpoint, num_classes, emb_dim):
    """Reuse osr / ood baseline head loader so CE logits match deployed softmax."""
    from scripts.analysis.ood_baseline_detector import load_classifier_head
    return load_classifier_head(checkpoint, num_classes, emb_dim)


# ══════════════════════════════════════════════════════════════════════════
# reference-statistic builders (fit on reference-week embeddings ONLY)
# ══════════════════════════════════════════════════════════════════════════
def build_bank(emb, true_emb, num_classes, cap=KNN_CAP, seed=42):
    """Capped per-class reference-embedding bank for kNN / SHE / NN-guide."""
    rng = np.random.default_rng(seed)
    idx = []
    for c in range(num_classes):
        ci = np.where(true_emb == c)[0]
        if len(ci) == 0:
            continue
        if len(ci) > cap:
            ci = rng.choice(ci, cap, replace=False)
        idx.append(ci)
    idx = np.concatenate(idx)
    return emb[idx].astype(np.float32), true_emb[idx].astype(np.int64)


def fit_class_means(emb, true_emb, num_classes):
    D = emb.shape[1]
    means = np.full((num_classes, D), np.nan)
    valid = np.zeros(num_classes, bool)
    for c in range(num_classes):
        m = true_emb == c
        if int(m.sum()) < N_MIN_EMB:
            continue
        means[c] = emb[m].mean(0)
        valid[c] = True
    return means, valid


def fit_rmd_gaussians(emb, true_emb, num_classes, shrink=1e-2):
    """Relative-Mahalanobis reference: per-class means + tied covariance
    (foreground), plus a single GLOBAL background Gaussian (mean0/cov0 over ALL
    reference flows). Returns fg (means, prec, valid) and bg (mu0, prec0)."""
    D = emb.shape[1]
    means = np.full((num_classes, D), np.nan)
    valid = np.zeros(num_classes, bool)
    acc = np.zeros((D, D)); n_tot = 0
    for c in range(num_classes):
        m = true_emb == c
        nc = int(m.sum())
        if nc < N_MIN_EMB:
            continue
        Xc = emb[m]; mu = Xc.mean(0)
        means[c] = mu; valid[c] = True
        Xd = Xc - mu; acc += Xd.T @ Xd; n_tot += nc
    cov = acc / max(n_tot - int(valid.sum()), 1)
    cov = (1 - shrink) * cov + shrink * np.eye(D) * np.trace(cov) / D
    prec = np.linalg.pinv(cov)
    # global background Gaussian
    mu0 = emb.mean(0)
    Xd0 = emb - mu0
    cov0 = (Xd0.T @ Xd0) / max(len(emb) - 1, 1)
    cov0 = (1 - shrink) * cov0 + shrink * np.eye(D) * np.trace(cov0) / D
    prec0 = np.linalg.pinv(cov0)
    return (means, prec, valid), (mu0, prec0)


def fit_vim(emb, num_classes, W, b, null_dim=VIM_NULL_DIM):
    """ViM reference. Principal-null-space P (eigvecs of the SMALLEST eigenvalues
    of the centered reference feature covariance) and the scaling alpha that puts
    the residual norm on the same scale as the max logit (Wang et al. 2022).

    Approximation note: canonical ViM uses the classifier weight matrix W to form
    the null space of [W;b]. We use W,b when available (CE: reconstructed linear
    head; ArcFace: the class centroids act as W since logit_c = scale*cos =
    scale * <xhat, w_c>). The null-space here is taken on the FEATURE covariance
    (equivalent principal-subspace complement), which is the standard practical
    ViM implementation when the head is a plain linear map. u = -mean-feature
    offset (station point); we use origin (features already centered for null)."""
    mu = emb.mean(0)
    Xc = emb - mu
    cov = (Xc.T @ Xc) / max(len(emb) - 1, 1)
    eigval, eigvec = np.linalg.eigh(cov)          # ascending
    P = eigvec[:, :null_dim]                        # smallest-variance directions
    # residual norm on reference
    res = np.linalg.norm((emb - mu) @ P, axis=1)
    logits = logits_ce(emb, W, b)
    # alpha: match mean residual norm to mean max-logit magnitude (Wang et al.)
    alpha = float(logits.max(1).mean() / (res.mean() + 1e-9))
    return dict(mu=mu, P=P, alpha=alpha)


def null_space_arcface(emb, centroids, num_classes, null_dim=VIM_NULL_DIM):
    """ArcFace ViM: logits are scale*cos = <xhat, scale*wc> with wc = centroid
    unit vector. Null space from feature covariance; alpha matches residual to
    max cosine-logit. centroids are the L2-normalised class means (act as W)."""
    mu = emb.mean(0)
    Xc = emb - mu
    cov = (Xc.T @ Xc) / max(len(emb) - 1, 1)
    eigval, eigvec = np.linalg.eigh(cov)
    P = eigvec[:, :null_dim]
    res = np.linalg.norm((emb - mu) @ P, axis=1)
    logits = ARCFACE_SCALE * (emb @ centroids.T)     # emb already L2-normed
    alpha = float(logits.max(1).mean() / (res.mean() + 1e-9))
    return dict(mu=mu, P=P, alpha=alpha)


# ══════════════════════════════════════════════════════════════════════════
# per-flow scorers (higher = more OOD)
# ══════════════════════════════════════════════════════════════════════════
def score_knn(emb, bank, k=KNN_K, block=2048):
    """k-th nearest-neighbour L2 distance to the reference bank (Sun et al.)."""
    bp = (bank * bank).sum(1)
    out = np.empty(emb.shape[0])
    kk = min(k, bank.shape[0])
    for s in range(0, emb.shape[0], block):
        Xb = emb[s:s + block].astype(np.float32)
        d2 = (Xb * Xb).sum(1)[:, None] - 2 * Xb @ bank.T + bp[None, :]
        d2 = np.maximum(d2, 0)
        part = np.partition(d2, kk - 1, axis=1)[:, kk - 1]
        out[s:s + block] = np.sqrt(part)
    return out


def _maha_min(emb, means, prec, valid):
    vi = np.where(valid)[0]
    Mu = means[vi]
    XP = emb @ prec
    term_x = np.einsum('nd,nd->n', XP, emb)
    term_mu = np.einsum('vd,vd->v', Mu @ prec, Mu)
    cross = XP @ Mu.T
    d2 = term_x[:, None] - 2 * cross + term_mu[None, :]
    return d2.min(1)


def _maha_bg(emb, mu0, prec0):
    d = emb - mu0
    return np.einsum('nd,dk,nk->n', d, prec0, d)


def score_rmd(emb, fg, bg):
    """Relative Mahalanobis = min-class Maha  MINUS  background Maha."""
    means, prec, valid = fg
    mu0, prec0 = bg
    return _maha_min(emb, means, prec, valid) - _maha_bg(emb, mu0, prec0)


def score_she(emb, means, valid):
    """Simplified Hopfield Energy: -max_c <x, mu_c>  (higher = more OOD)."""
    vi = np.where(valid)[0]
    P = means[vi]
    dots = emb @ P.T
    return -dots.max(1)


def score_maxcos(emb, centroids):
    """-max cosine similarity to class centroids. emb + centroids L2-normed."""
    sims = emb @ centroids.T
    return -sims.max(1)


def score_vim(emb, vim, logits):
    """ViM: virtual logit = alpha * ||residual in null space||; OOD score =
    -logsumexp([logits, virtual_logit]) minus -logsumexp(logits) equivalently
    the virtual logit dominates energy. We return the standard ViM score:
    higher = more OOD == virtual logit minus energy term."""
    res = np.linalg.norm((emb - vim['mu']) @ vim['P'], axis=1)
    vlogit = vim['alpha'] * res
    energy = logsumexp(logits, axis=1)
    # ViM softmax over [logits, vlogit]; OOD prob = softmax at virtual index.
    denom = logsumexp(np.concatenate(
        [logits, vlogit[:, None]], axis=1), axis=1)
    return vlogit - energy            # monotone in virtual-logit share, higher=OOD


def score_nnguide(emb, bank, logits, k=KNN_K, block=2048):
    """NN-guide (Park et al. 2023): energy confidence modulated by kNN density.
    ID score = energy * mean cosine-sim to k nearest bank vectors; OOD = -that.
    Bank + emb are used raw here; density uses L2-normed dot (cosine)."""
    en = logsumexp(logits, axis=1)                  # energy (higher = more ID)
    bn = l2norm(bank)
    xn = l2norm(emb)
    kk = min(k, bank.shape[0])
    guide = np.empty(emb.shape[0])
    for s in range(0, emb.shape[0], block):
        Xb = xn[s:s + block]
        sim = Xb @ bn.T
        top = np.partition(sim, sim.shape[1] - kk, axis=1)[:, -kk:]
        guide[s:s + block] = top.mean(1)
    id_score = en * guide
    return -id_score                                # higher = more OOD


# ══════════════════════════════════════════════════════════════════════════
# region-residual aggregation (EXACT Part-A protocol)
# ══════════════════════════════════════════════════════════════════════════
def region_means(pred_emb, score, num_classes):
    """Per predicted-application region mean of a per-flow score. NaN where the
    region has < N_MIN_EMB flows on the embedding subsample."""
    out = np.full(num_classes, np.nan)
    for c in range(num_classes):
        m = pred_emb == c
        if int(m.sum()) < N_MIN_EMB:
            continue
        out[c] = float(score[m].mean())
    return out


# ══════════════════════════════════════════════════════════════════════════
# per-backbone runner
# ══════════════════════════════════════════════════════════════════════════
METHODS = ['knn', 'rmd', 'vim', 'she', 'maxcos', 'nnguide']


def run_backbone(inference_dir, checkpoint, arcface, reference_week,
                 cache_arrays, limit_weeks=None):
    """Return per-method AUROC on this backbone under the Part-A protocol."""
    inference_dir = Path(inference_dir)
    files = sorted(inference_dir.glob('WEEK-2022-*.npz'),
                   key=lambda p: int(re.search(r'(\d+)$', p.stem).group(1)))
    wn_of = lambda p: int(re.search(r'(\d+)$', p.stem).group(1))
    ref_file = next(p for p in files if wn_of(p) == reference_week)

    ref_true, ref_pred, ref_soft, ref_emb, ref_eidx = load_week(ref_file)
    num_classes = ref_soft.shape[1]; emb_dim = ref_emb.shape[1]
    ref_true_emb = ref_true[ref_eidx]
    ref_pred_emb = ref_pred[ref_eidx]

    # -- reference logits + representation ------------------------------------
    if arcface:
        ref_emb_d = l2norm(ref_emb)
        ref_logits = load_cosine_logits(ref_file, ref_eidx)
        centroids = fit_class_means(ref_emb_d, ref_true_emb, num_classes)[0]
        centroids = l2norm(np.nan_to_num(centroids))    # unit class centroids
        W = b = None
    else:
        ref_emb_d = ref_emb
        W, b = load_ce_head(checkpoint, num_classes, emb_dim)
        ref_logits = logits_ce(ref_emb, W, b)
        centroids = None

    # -- fit reference statistics (reference week ONLY) -----------------------
    bank, bank_lab = build_bank(ref_emb_d, ref_true_emb, num_classes)
    means, mvalid = fit_class_means(ref_emb_d, ref_true_emb, num_classes)
    fg, bg = fit_rmd_gaussians(ref_emb_d, ref_true_emb, num_classes)
    if arcface:
        cent_valid = ~np.isnan(means[:, 0])
        cos_cent = l2norm(np.nan_to_num(means))
        vim = null_space_arcface(ref_emb_d, cos_cent, num_classes)
    else:
        vim = fit_vim(ref_emb_d, num_classes, W, b)

    def per_flow(emb_d, logits, pred_emb):
        return dict(
            knn=score_knn(emb_d, bank),
            rmd=score_rmd(emb_d, fg, bg),
            vim=score_vim(emb_d, vim, logits),
            she=score_she(emb_d, means, mvalid),
            maxcos=score_maxcos(emb_d, l2norm(np.nan_to_num(means))),
            nnguide=score_nnguide(emb_d, bank, logits),
        )

    # reference-week per-region means (residual baseline)
    ref_scores = per_flow(ref_emb_d, ref_logits, ref_pred_emb)
    ref_region = {m: region_means(ref_pred_emb, ref_scores[m], num_classes)
                  for m in METHODS}

    # forward weeks
    test_files = [p for p in files if wn_of(p) > reference_week]
    if limit_weeks is not None:
        test_files = test_files[:limit_weeks]

    week_nums = []
    S = {m: [] for m in METHODS}
    F1_true_l, Ntrue_l = [], []
    for p in test_files:
        wn = wn_of(p)
        true, pred, soft, emb, eidx = load_week(p)
        pred_emb = pred[eidx]
        if arcface:
            emb_d = l2norm(emb)
            logits = load_cosine_logits(p, eidx)
        else:
            emb_d = emb
            logits = logits_ce(emb, W, b)
        pf = per_flow(emb_d, logits, pred_emb)
        for m in METHODS:
            reg = region_means(pred_emb, pf[m], num_classes)
            S[m].append(reg - ref_region[m])          # residual vs reference
        F1_true_l.append(per_class_f1(true, pred, num_classes))
        Ntrue_l.append(np.bincount(true, minlength=num_classes))
        week_nums.append(wn)

    week_nums = np.array(week_nums)
    S = {m: np.array(v) for m, v in S.items()}         # [W, C]

    # -- ground truth from the CANONICAL cache (Part-A identical) -------------
    f1_ref = cache_arrays['f1_ref']
    c_wn = cache_arrays['week_nums']
    row_of = {int(c_wn[i]): i for i in range(len(c_wn))}
    F1_true = np.array([cache_arrays['F1_true'][row_of[w]] for w in week_nums])
    Ntrue = np.array([cache_arrays['Ntrue'][row_of[w]] for w in week_nums])

    drop = f1_ref[None, :] - F1_true
    present = (Ntrue >= N_MIN) & np.isfinite(f1_ref)[None, :] & (f1_ref[None, :] > 0)
    gt_deg = present & (drop > DELTA_DEG)
    gt_healthy = present & (drop <= EPS_HEALTHY)
    eval_mask = gt_deg | gt_healthy

    aurocs = {}
    for m in METHODS:
        sc = S[m]
        mm = eval_mask & np.isfinite(sc)
        y = gt_deg[mm].astype(int); s = sc[mm]
        if y.sum() == 0 or y.sum() == mm.sum():
            aurocs[m] = float('nan')
        else:
            aurocs[m] = float(roc_auc_score(y, s))
    return aurocs, int(gt_deg.sum()), int(gt_healthy.sum())


# ══════════════════════════════════════════════════════════════════════════
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--reference_week', type=int, default=16)
    ap.add_argument('--arcface_dir',
                    default='results/inference_auditfix/week_16_arcface_bs64')
    ap.add_argument('--ce_dir',
                    default='results/inference_auditfix/week_16_vanilla_bs64')
    ap.add_argument('--ce_checkpoint',
                    default='exps/cesnet_multimodal_each_week_train_v01/week_16/weights/best_model.pth')
    ap.add_argument('--out', default='results/critics/osr_bench_feat.json')
    ap.add_argument('--limit_weeks', type=int, default=None,
                    help='smoke test: only first N forward weeks')
    ap.add_argument('--backbone', choices=['arcface', 'ce', 'both'], default='both')
    args = ap.parse_args()

    cache = np.load(CACHE, allow_pickle=True)
    cache_arrays = {k: cache[k] for k in ('f1_ref', 'week_nums', 'F1_true', 'Ntrue')}

    out_path = Path(args.out); out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists():
        result = json.load(open(out_path))
    else:
        result = {m: {} for m in METHODS}

    n_deg = n_heal = None
    if args.backbone in ('arcface', 'both'):
        print('[feat] ArcFace backbone ...')
        a_auroc, n_deg, n_heal = run_backbone(
            args.arcface_dir, None, True, args.reference_week,
            cache_arrays, args.limit_weeks)
        for m in METHODS:
            result.setdefault(m, {})['arcface_auroc'] = a_auroc[m]
            result[m]['n_degraded'] = n_deg
            result[m]['n_healthy'] = n_heal
        print('  arcface AUROC:', {m: round(a_auroc[m], 3) for m in METHODS})
        json.dump(result, open(out_path, 'w'), indent=2)

    if args.backbone in ('ce', 'both'):
        print('[feat] CE backbone ...')
        c_auroc, n_deg, n_heal = run_backbone(
            args.ce_dir, args.ce_checkpoint, False, args.reference_week,
            cache_arrays, args.limit_weeks)
        for m in METHODS:
            result.setdefault(m, {})['ce_auroc'] = c_auroc[m]
            result[m]['n_degraded'] = n_deg
            result[m]['n_healthy'] = n_heal
        print('  ce AUROC:', {m: round(c_auroc[m], 3) for m in METHODS})
        json.dump(result, open(out_path, 'w'), indent=2)

    print(f'[feat] wrote {out_path}')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
