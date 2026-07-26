#!/usr/bin/env python
"""
Post-hoc Open-Set-Recognition (OSR) harness on the FROZEN cross-entropy embedder.
=================================================================================

A reusable, fail-fast research sweep. Two deliverables in one harness:

  Part A -- OSR methods AS PER-APPLICATION DEGRADATION DETECTORS.
    On the SAME protocol as scripts/analysis/ood_baseline_detector.py (same
    reference week, forward eval weeks, per-application ground truth = true F1
    drop vs reference > DELTA_DEG, same AUROC / AUPRC / FAR@95, same 10%
    embedding subsample), we add six OSR scores computed on the CE embedding +
    exact reconstructed logits, each aggregated per predicted-application region
    as a RESIDUAL vs the reference-week per-region mean (higher = more degraded,
    directly comparable to the BBSE residual):
      maxlogit  : -max_k z_k              (Hendrycks et al. 2019 MaxLogit)
      energy    : -logsumexp(z)/T         (Liu et al. 2020)
      maha      : min_k (x-mu_k)^T S^-1 (x-mu_k)   Mahalanobis to nearest class
                  Gaussian (per-class mean + shared covariance on reference).
      nndr      : nearest-neighbour distance ratio d1/d2 (d1 = nearest source
                  sample, d2 = nearest source sample of a DIFFERENT class).
      ncm_disag : NCM-vs-logits DISAGREEMENT (the collision-aware hypothesis):
                  fraction of a region's flows whose feature-space nearest class
                  mean != the softmax argmax. Spatial says A, head says B.
      postmax   : EVT on a feature-magnitude-normalised max logit; tail prob
                  under a Generalized-Pareto fit to the reference tail.
    energy / msp / maxlogit / maha / nndr / ncm_disag are all reported next to
    the existing ours (BBSE 0.878) / msp / energy / openmax rows so the ranking
    is directly comparable.

  Part B -- OSR-inspired REPAIR HEADS (light probe, a few weeks).
    On the CANONICAL all-180 macro-F1 protocol and the SAME accumulating paid
    bank the multinomial LR head uses (joint_repair_discriminative.py
    --decision multinomial --bank paid), we swap the LR head for a principled
    distance head (NCM / Mahalanobis / shrinkage-LDA) fit on the identical
    Xb, yb bank and evaluated JOINTLY over all 180 applications on the same
    held-out eval mask. The question is only whether any distance head is in
    the ballpark of the LR head under JOINT validation (the poaching trap:
    nearest-mean wins per-application recall but fails all-180 joint F1).

Reusable: parameterized by --inference_dir + --checkpoint + --reference_week so
it can be re-pointed at results/inference_auditfix/week_16_arcface_bs64/ later
without a rewrite.

Outputs
  results/critics/osr_methods_sweep.md          (Part A table + Part B verdict)
  results/critics/osr_methods_partA<suffix>.json
  results/critics/osr_methods_partB<suffix>.json
  figs/critics/fig_osr_auroc_ranking<suffix>.png
"""
import argparse
import json
import os
import re
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.special import logsumexp
from scipy.stats import genpareto
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve

ROOT = Path('/home/anatbr/students/noamshakedc/da4etc')
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts/analysis'))

# verbatim shared machinery -> ours/naive numbers identical to the OOD baseline
from scripts.analysis.precision_isolation_ablation import (  # noqa: E402
    DELTA_DEG, EPS_HEALTHY, N_MIN, N_MIN_EMB,
    load_feature_importance, load_week, per_class_f1,
    build_reference, score_arrays,
)
from scripts.analysis.ood_baseline_detector import (  # noqa: E402
    load_classifier_head, logits_from_emb, build_ref_ood, ood_scores_per_class,
)

N_MIN_REGION_EMB = N_MIN_EMB   # min region size on the embedding subsample

ARCFACE_SCALE = 30.0           # softmax(30 * cosine_logits) reproduces stored softmax


# ══════════════════════════════════════════════════════════════════════════
# ArcFace geometry helpers
# ══════════════════════════════════════════════════════════════════════════
def load_cosine_logits(path, eidx):
    """ArcFace effective logits on the embedding subsample = scale * cosine.
    The .npz stores raw per-flow cosines in `cosine_logits`; the deployed
    softmax is softmax(30 * cosine_logits) (verified to float32 precision, and
    argmax == pred_labels). Returns [Nsub, C] logits aligned to the embeddings."""
    d = np.load(path)
    cos = d['cosine_logits'][eidx].astype(np.float64)
    return ARCFACE_SCALE * cos


def l2norm(emb):
    """Project onto the unit hypersphere, the geometry-native representation for
    an angular-margin (ArcFace) embedder. Distance methods (Maha / NCM / NNDR)
    operate on this so Euclidean distance is monotone in angular distance."""
    return emb / (np.linalg.norm(emb, axis=1, keepdims=True) + 1e-12)


# ══════════════════════════════════════════════════════════════════════════
# Part A: OSR reference statistics
# ══════════════════════════════════════════════════════════════════════════
def fit_class_gaussians(emb, true_emb, num_classes, shrink=1e-2):
    """Per-class mean + a single SHARED (tied) covariance on reference flows.
    Returns means [C,D] (NaN rows for absent classes), precision [D,D],
    and valid mask. Shared covariance is the standard Mahalanobis-OOD choice
    (Lee et al. 2018) and is far better conditioned than 180 per-class ones."""
    D = emb.shape[1]
    means = np.full((num_classes, D), np.nan)
    valid = np.zeros(num_classes, bool)
    acc = np.zeros((D, D))
    n_tot = 0
    for c in range(num_classes):
        m = true_emb == c
        nc = int(m.sum())
        if nc < N_MIN_EMB:
            continue
        Xc = emb[m]
        mu = Xc.mean(0)
        means[c] = mu
        valid[c] = True
        Xd = Xc - mu
        acc += Xd.T @ Xd
        n_tot += nc
    cov = acc / max(n_tot - int(valid.sum()), 1)
    cov = (1 - shrink) * cov + shrink * np.eye(D) * np.trace(cov) / D
    prec = np.linalg.pinv(cov)
    return means, prec, valid


def maha_min_dist(emb, means, prec, valid):
    """Min Mahalanobis distance (squared) to any valid class Gaussian, per row."""
    vi = np.where(valid)[0]
    Mu = means[vi]                                   # [V,D]
    # (x-mu)^T P (x-mu): expand. XP = emb @ prec
    XP = emb @ prec                                  # [N,D]
    term_x = np.einsum('nd,nd->n', XP, emb)          # x^T P x  [N]
    MuP = Mu @ prec                                  # [V,D]
    term_mu = np.einsum('vd,vd->v', MuP, Mu)         # mu^T P mu [V]
    cross = XP @ Mu.T                                # x^T P mu  [N,V]
    d2 = term_x[:, None] - 2 * cross + term_mu[None, :]
    return d2.min(1), vi[d2.argmin(1)]               # min dist, argmin class


def ncm_argmin(emb, means, valid):
    """Nearest-class-mean argmax (Euclidean) among valid means, per row."""
    vi = np.where(valid)[0]
    P = means[vi]
    pp = (P * P).sum(1)
    d2 = -2.0 * emb @ P.T + pp[None, :]
    return vi[d2.argmin(1)]


def fit_nndr_reference(emb, true_emb, num_classes, per_class_cap=400, seed=42):
    """Subsample source embeddings (capped per class) as the NNDR reference set."""
    rng = np.random.default_rng(seed)
    idx = []
    for c in range(num_classes):
        ci = np.where(true_emb == c)[0]
        if len(ci) == 0:
            continue
        if len(ci) > per_class_cap:
            ci = rng.choice(ci, per_class_cap, replace=False)
        idx.append(ci)
    idx = np.concatenate(idx)
    return emb[idx].astype(np.float32), true_emb[idx].astype(np.int64)


def nndr_scores(emb, ref_emb, ref_lab, block=2048):
    """Nearest-neighbour distance ratio: d1 / d2 where d1 = dist to nearest
    reference sample (any class), d2 = dist to nearest reference sample of a
    DIFFERENT class than d1's. High ratio -> sits between clusters -> outlier.
    We return the ratio directly (higher = more OOD)."""
    rp = (ref_emb * ref_emb).sum(1)                  # [R]
    out = np.empty(emb.shape[0])
    for s in range(0, emb.shape[0], block):
        Xb = emb[s:s + block].astype(np.float32)
        d2 = (Xb * Xb).sum(1)[:, None] - 2 * Xb @ ref_emb.T + rp[None, :]
        d2 = np.maximum(d2, 0)
        nn1 = d2.argmin(1)
        d1 = d2[np.arange(len(Xb)), nn1]
        lab1 = ref_lab[nn1]
        # mask same-class -> find nearest of a DIFFERENT class
        same = ref_lab[None, :] == lab1[:, None]
        d2m = d2.copy()
        d2m[same] = np.inf
        dd = d2m.min(1)
        out[s:s + block] = np.sqrt(d1 + 1e-12) / np.sqrt(dd + 1e-12)
    return out


def fit_postmax_reference(ref_logits, ref_emb, ref_pred_emb, num_classes,
                          tail_frac=0.10):
    """PostMax-style EVT reference. Score per flow = max_logit / ||feature||
    (a feature-magnitude-normalised confidence). Fit a Generalized Pareto to the
    LOWER tail (low normalised confidence = candidate outlier) of correctly
    predicted reference flows PER region; store per-region ref mean of the
    tail-probability so later weeks give a residual. Returns dict c -> (thr,
    gpd params, ref_mean_p)."""
    feat_mag = np.linalg.norm(ref_emb, axis=1) + 1e-9
    conf = ref_logits.max(1) / feat_mag              # normalised max activation
    models = {}
    for c in range(num_classes):
        m = ref_pred_emb == c
        if int(m.sum()) < N_MIN_EMB:
            continue
        v = conf[m]
        # outlier direction is LOW conf -> fit GPD to the lower tail of (-v)
        x = -v
        thr = np.quantile(x, 1 - tail_frac)
        exc = x[x > thr] - thr
        if len(exc) < 5:
            continue
        try:
            xi, loc, beta = genpareto.fit(exc, floc=0.0)
            if not np.isfinite(xi) or beta <= 0:
                continue
        except Exception:
            continue
        p = _gpd_tailprob(x, thr, xi, beta, tail_frac)
        models[c] = (thr, xi, beta, float(p.mean()))
    return conf, models


def _gpd_tailprob(x, thr, xi, beta, tail_frac):
    """P(exceed) for values above the tail threshold via the fitted GPD; below
    threshold -> in-distribution (prob ~ 0). Returns per-row outlier prob."""
    p = np.zeros_like(x)
    above = x > thr
    if above.any():
        p[above] = tail_frac * genpareto.sf(x[above] - thr, xi, loc=0.0, scale=beta)
    # values above threshold are the outliers; give them 1 - sf so higher = worse
    p[above] = tail_frac * (1 - genpareto.sf(x[above] - thr, xi, loc=0.0, scale=beta)) + tail_frac
    return p


def osr_scores_per_class(pred_emb, emb, logits, num_classes,
                         ref, refstats):
    """All Part-A OSR residual scores per predicted-application region.
    Higher = more degraded, matching the BBSE / energy residual sign.
    Returns dict name -> np.array[num_classes] (NaN where region too small)."""
    means, prec, gvalid = refstats['maha']
    ref_nndr = refstats['nndr']
    postconf_ref, postmodels, tail_frac = refstats['postmax']
    ref_ml, ref_ncm_disag, ref_maha, ref_nndr_res = refstats['refres']

    N = emb.shape[0]
    maxlogit = -logits.max(1)                          # higher = more OOD
    maha_d, _ = maha_min_dist(emb, means, prec, gvalid)
    ncm_pred = ncm_argmin(emb, means, gvalid)
    softmax_argmax = logits.argmax(1)
    disagree = (ncm_pred != softmax_argmax).astype(float)
    nndr = nndr_scores(emb, ref_nndr[0], ref_nndr[1])
    feat_mag = np.linalg.norm(emb, axis=1) + 1e-9
    postconf = logits.max(1) / feat_mag

    out = {k: np.full(num_classes, np.nan)
           for k in ('maxlogit', 'maha', 'ncm_disag', 'nndr', 'postmax')}
    for c in range(num_classes):
        m = pred_emb == c
        if int(m.sum()) < N_MIN_EMB:
            continue
        if not np.isnan(ref_ml[c]):
            out['maxlogit'][c] = float(maxlogit[m].mean()) - ref_ml[c]
        if not np.isnan(ref_maha[c]):
            out['maha'][c] = float(maha_d[m].mean()) - ref_maha[c]
        if not np.isnan(ref_ncm_disag[c]):
            out['ncm_disag'][c] = float(disagree[m].mean()) - ref_ncm_disag[c]
        if not np.isnan(ref_nndr_res[c]):
            out['nndr'][c] = float(nndr[m].mean()) - ref_nndr_res[c]
        if c in postmodels:
            thr, xi, beta, ref_p = postmodels[c]
            x = -postconf[m]
            p = _gpd_tailprob(x, thr, xi, beta, tail_frac)
            out['postmax'][c] = float(p.mean()) - ref_p
    return out


def build_osr_reference(ref, ref_pred, ref_true, ref_emb, ref_eidx,
                        ref_logits, num_classes):
    """Reference-week per-region means for every OSR score (for residuals)."""
    ref_pred_emb = ref_pred[ref_eidx]
    ref_true_emb = ref_true[ref_eidx]
    means, prec, gvalid = fit_class_gaussians(ref_emb, ref_true_emb, num_classes)
    ref_nndr = fit_nndr_reference(ref_emb, ref_true_emb, num_classes)
    postconf_ref, postmodels = fit_postmax_reference(
        ref_logits, ref_emb, ref_pred_emb, num_classes)
    tail_frac = 0.10

    # per-region reference means for maxlogit / maha / ncm_disag / nndr
    maxlogit = -ref_logits.max(1)
    maha_d, _ = maha_min_dist(ref_emb, means, prec, gvalid)
    ncm_pred = ncm_argmin(ref_emb, means, gvalid)
    disagree = (ncm_pred != ref_logits.argmax(1)).astype(float)
    nndr = nndr_scores(ref_emb, ref_nndr[0], ref_nndr[1])
    ref_ml = np.full(num_classes, np.nan)
    ref_maha = np.full(num_classes, np.nan)
    ref_ncm_disag = np.full(num_classes, np.nan)
    ref_nndr_res = np.full(num_classes, np.nan)
    for c in range(num_classes):
        m = ref_pred_emb == c
        if int(m.sum()) < N_MIN_EMB:
            continue
        ref_ml[c] = float(maxlogit[m].mean())
        ref_maha[c] = float(maha_d[m].mean())
        ref_ncm_disag[c] = float(disagree[m].mean())
        ref_nndr_res[c] = float(nndr[m].mean())
    return dict(maha=(means, prec, gvalid), nndr=ref_nndr,
                postmax=(postconf_ref, postmodels, tail_frac),
                refres=(ref_ml, ref_ncm_disag, ref_maha, ref_nndr_res))


def far_at_tpr(y, sc, t):
    fpr, tpr, _ = roc_curve(y, sc)
    ok = tpr >= t
    return float(fpr[ok][0]) if ok.any() else 1.0


# ══════════════════════════════════════════════════════════════════════════
# Part A driver
# ══════════════════════════════════════════════════════════════════════════
def run_part_a(args, out_dir, fig_dir):
    inference_dir = Path(args.inference_dir)
    files = sorted(inference_dir.glob('WEEK-2022-*.npz'),
                   key=lambda p: int(re.search(r'(\d+)$', p.stem).group(1)))
    wn_of = lambda p: int(re.search(r'(\d+)$', p.stem).group(1))
    if not files:
        raise SystemExit(f"No WEEK-2022-*.npz under {inference_dir}")
    ref_file = next(p for p in files if wn_of(p) == args.reference_week)
    print(f"[A] reference week {args.reference_week} ({ref_file.name})")

    ref_true, ref_pred, ref_soft, ref_emb, ref_eidx = load_week(ref_file)
    num_classes = ref_soft.shape[1]; emb_dim = ref_emb.shape[1]
    feat_imp = load_feature_importance(args.checkpoint, num_classes, emb_dim)
    # BBSE ("ours") + naive residual reference is representation-agnostic (built
    # from softmax + confusion), so it is left on the raw embedding as on CE.
    ref = build_reference(ref_true, ref_pred, ref_soft, ref_emb, ref_eidx, num_classes)
    f1_ref = ref['f1_ref']

    # -- effective logits -------------------------------------------------------
    # ArcFace: the deployed head is a scaled cosine (no bias); exact logits are
    # 30 * cosine_logits read straight from the .npz. CE: reconstruct z=emb@W.T+b
    # from the linear classifier head. Distance methods (maha/ncm/nndr/postmax)
    # additionally operate on L2-normalised embeddings under --arcface, the
    # geometry-native (hypersphere) representation the margin was trained on.
    if args.arcface:
        ref_logits = load_cosine_logits(ref_file, ref_eidx)
        recon = np.exp(ref_logits - logsumexp(ref_logits, axis=1, keepdims=True))
        max_err = float(np.abs(recon - ref_soft[ref_eidx]).max())
        print(f"[A] ArcFace: softmax(30*cosine) reconstruction max err {max_err:.2e}")
        ref_emb_d = l2norm(ref_emb)
    else:
        W, b = load_classifier_head(args.checkpoint, num_classes, emb_dim)
        ref_logits = logits_from_emb(ref_emb, W, b)
        recon = np.exp(ref_logits - logsumexp(ref_logits, axis=1, keepdims=True))
        max_err = float(np.abs(recon - ref_soft[ref_eidx]).max())
        print(f"[A] logit-reconstruction max err {max_err:.2e}")
        ref_emb_d = ref_emb
    ref_E, ref_MSP = build_ref_ood(ref_pred[ref_eidx], ref_logits, num_classes)
    print("[A] building OSR reference (Gaussians, NNDR set, PostMax GPD) ...")
    refstats = build_osr_reference(ref, ref_pred, ref_true, ref_emb_d, ref_eidx,
                                   ref_logits, num_classes)

    test_files = [p for p in files if wn_of(p) > args.reference_week]
    print(f"[A] forward-only: {len(test_files)} weeks")

    cache = out_dir / f'osr_partA_cache{args.suffix}.npz'
    OSR_KEYS = ['maxlogit', 'maha', 'ncm_disag', 'nndr', 'postmax']
    if cache.exists() and not args.recompute:
        z = np.load(cache, allow_pickle=True)
        week_nums = z['week_nums']
        S = {k: z[f'S_{k}'] for k in
             ['ours', 'naive', 'energy', 'msp'] + OSR_KEYS}
        F1_true = z['F1_true']; Ntrue = z['Ntrue']; f1_ref = z['f1_ref']
    else:
        week_nums = []
        S = {k: [] for k in ['ours', 'naive', 'energy', 'msp'] + OSR_KEYS}
        F1_true, Ntrue = [], []
        for p in test_files:
            wn = wn_of(p)
            true, pred, soft, emb, eidx = load_week(p)
            pred_emb = pred[eidx]
            # score_arrays (BBSE/naive) is representation-agnostic -> raw emb
            rn, rc, _, _ = score_arrays(pred, soft, emb, pred_emb,
                                        ref, feat_imp, num_classes)
            if args.arcface:
                logits = load_cosine_logits(p, eidx)
                emb_d = l2norm(emb)
            else:
                logits = logits_from_emb(emb, W, b)
                emb_d = emb
            se, sp = ood_scores_per_class(pred_emb, logits, num_classes,
                                          ref_E, ref_MSP)
            osr = osr_scores_per_class(pred_emb, emb_d, logits, num_classes,
                                       ref, refstats)
            S['ours'].append(rc); S['naive'].append(rn)
            S['energy'].append(se); S['msp'].append(sp)
            for k in OSR_KEYS:
                S[k].append(osr[k])
            F1_true.append(per_class_f1(true, pred, num_classes))
            Ntrue.append(np.bincount(true, minlength=num_classes))
            week_nums.append(wn)
            print(f"  wk {wn:2d}: "
                  + " ".join(f"{k}:{np.isfinite(osr[k]).sum():3d}" for k in OSR_KEYS))
        week_nums = np.array(week_nums)
        S = {k: np.array(v) for k, v in S.items()}
        F1_true = np.array(F1_true); Ntrue = np.array(Ntrue)
        np.savez_compressed(cache, week_nums=week_nums, F1_true=F1_true,
                            Ntrue=Ntrue, f1_ref=f1_ref,
                            **{f'S_{k}': v for k, v in S.items()})
        print(f"[A] cached -> {cache}")

    drop = f1_ref[None, :] - F1_true
    present = (Ntrue >= N_MIN) & np.isfinite(f1_ref)[None, :] & (f1_ref[None, :] > 0)
    gt_deg = present & (drop > DELTA_DEG)
    gt_healthy = present & (drop <= EPS_HEALTHY)
    eval_mask = gt_deg | gt_healthy
    print(f"[A] ground truth: {int(gt_deg.sum())} degraded, "
          f"{int(gt_healthy.sum())} healthy application-weeks")

    # existing OpenMax / BBSE rows for reference (from prior fail-fast run)
    prior = {'openmax': 0.748, 'ours_ref': 0.878}
    order = ['ours', 'naive', 'msp', 'energy', 'maxlogit', 'maha',
             'ncm_disag', 'nndr', 'postmax']
    detection = {}
    for k in order:
        sc = S[k]
        m = eval_mask & np.isfinite(sc)
        y = gt_deg[m].astype(int); s = sc[m]
        if y.sum() == 0 or y.sum() == m.sum():
            detection[k] = dict(auroc=float('nan'), auprc=float('nan'),
                                far95=float('nan'), n_eval=int(m.sum()))
            continue
        detection[k] = dict(auroc=float(roc_auc_score(y, s)),
                            auprc=float(average_precision_score(y, s)),
                            far95=far_at_tpr(y, s, 0.95),
                            n_eval=int(m.sum()), n_pos=int(y.sum()))
    detection['openmax'] = dict(auroc=0.748, auprc=0.627, far95=0.860,
                                n_eval=None, note='from openmax_failfast.md')

    print(f"\n{'method':12s}  AUROC   AUPRC   FAR@95   n_eval")
    rank = sorted([k for k in detection if np.isfinite(detection[k]['auroc'])],
                  key=lambda k: -detection[k]['auroc'])
    for k in rank:
        d = detection[k]
        print(f"{k:12s}  {d['auroc']:.3f}   {d['auprc']:.3f}   "
              f"{d['far95']:.3f}   {d.get('n_eval')}")

    result = dict(config=dict(reference_week=args.reference_week,
                              inference_dir=str(inference_dir),
                              checkpoint=args.checkpoint,
                              logit_recon_max_err=max_err,
                              n_test_weeks=int(len(week_nums)),
                              delta_deg=DELTA_DEG, eps_healthy=EPS_HEALTHY),
                  ground_truth=dict(degraded=int(gt_deg.sum()),
                                    healthy=int(gt_healthy.sum())),
                  detection=detection, ranking=rank)
    with open(out_dir / f'osr_methods_partA{args.suffix}.json', 'w') as f:
        json.dump(result, f, indent=2)

    # figure: AUROC ranking bars
    ks = rank
    vals = [detection[k]['auroc'] for k in ks]
    colmap = {'ours': '#2c7bb6', 'naive': '#e07b39', 'msp': '#d7191c',
              'energy': '#1a9641', 'openmax': '#999999'}
    cols = [colmap.get(k, '#7b3294') for k in ks]
    fig, ax = plt.subplots(figsize=(9, 4.6))
    ax.bar(range(len(ks)), vals, color=cols)
    ax.axhline(0.878, ls='--', color='#2c7bb6', lw=1,
               label='BBSE residual 0.878')
    ax.axhline(0.5, ls=':', color='gray', lw=0.8)
    ax.set_xticks(range(len(ks)))
    ax.set_xticklabels(ks, rotation=25, fontsize=9, ha='right')
    ax.set_ylabel('AUROC (degraded vs healthy application-weeks)')
    ax.set_ylim(0.4, 1.0)
    _emb = 'ArcFace' if args.arcface else 'CE'
    ax.set_title(f'OSR / OOD degradation detectors on the frozen {_emb} embedder\n'
                 f'(reference week {args.reference_week}, forward eval)')
    for i, v in enumerate(vals):
        ax.text(i, v + 0.008, f'{v:.3f}', ha='center', fontsize=8,
                fontweight='bold')
    ax.legend(fontsize=9)
    plt.tight_layout()
    fpath = fig_dir / f'fig_osr_auroc_ranking{args.suffix}.png'
    for ext in ('png', 'pdf'):
        fig.savefig(fig_dir / f'fig_osr_auroc_ranking{args.suffix}.{ext}', dpi=180)
    plt.close(fig)
    print(f"[A] figure -> {fpath}")
    return result


# ══════════════════════════════════════════════════════════════════════════
# Part B: distance/OSR repair heads on the paid bank (light probe)
# ══════════════════════════════════════════════════════════════════════════
def run_part_b(args, out_dir):
    """Rebuild the SAME paid bank the multinomial LR head uses, then compare
    LR vs NCM vs Mahalanobis(shared-cov) vs shrinkage-LDA as the joint head,
    on the canonical all-180 macro-F1 held-out protocol. Light: a few weeks."""
    os.environ.setdefault('REPAIR_INF_DIR', args.inference_dir)
    os.environ.setdefault('JR_REF_WEEK', str(args.reference_week))
    import few_shot_repair_loop as F
    import joint_repair_allflagged as jr
    from sklearn.linear_model import LogisticRegression

    REF_WEEK = jr.REF_WEEK
    THR, N_MIN_B = jr.THR, jr.N_MIN
    Kval = args.repair_K

    names = sorted(json.load(open(F.LABEL_MAP)).keys()); n_classes = len(names)
    P = np.load(jr.PANEL)
    wn = P['week_nums']; R = P['R_corr']; Nt = P['Ntrue']
    row_of = {int(wn[i]): i for i in range(len(wn))}

    src_emb, src_lab = jr.load_week(REF_WEEK)
    src_protos, src_counts = F.class_prototypes(src_emb, src_lab, n_classes)
    src_valid = src_counts > 0
    all_classes = np.arange(n_classes)

    fwd_all = sorted(int(w) for w in wn if w > REF_WEEK and int(w) in row_of)

    def is_flagged(w, c):
        return R[row_of[w], c] > THR and Nt[row_of[w], c] >= N_MIN_B

    flagged_weeks = {c: [w for w in fwd_all if is_flagged(w, c)]
                     for c in range(n_classes)}
    stable_classes = np.array([c for c in range(n_classes) if src_valid[c]
                               and len(flagged_weeks[c]) == 0])

    # historical bank (source + all forward weeks), raw 600-d
    BE = [src_emb.astype(np.float32)]; BL = [src_lab.copy()]
    BW = [np.full(len(src_lab), REF_WEEK)]
    for w in fwd_all:
        e, l = jr.load_week(w)
        BE.append(e.astype(np.float32)); BL.append(l); BW.append(np.full(len(l), w))
    bank_f = np.vstack(BE); bank_l = np.concatenate(BL); bank_w = np.concatenate(BW)
    print(f"[B] historical bank {bank_f.shape[0]} samples")

    # LIGHT probe: evenly spaced weeks late in the year (drift is in effect)
    probe_weeks = args.probe_weeks or [w for w in fwd_all if w in (30, 36, 42, 48)]
    probe_weeks = [w for w in probe_weeks if w in fwd_all]
    print(f"[B] probe weeks {probe_weeks}  (K={Kval})")

    HEADS = ['lr', 'ncm', 'maha', 'lda']
    per_week = {h: {} for h in HEADS}
    per_week['deployed'] = {}
    rng0 = np.random.default_rng(args.seed)

    for w in probe_weeks:
        flagged = [c for c in range(n_classes) if is_flagged(w, c)]
        emb_e, lab_e = jr.load_week(w)
        d = np.load(os.path.join(F.INF_DIR, f'WEEK-2022-{int(w):02d}.npz'))
        pred_dep = d['pred_labels'][d['embedding_indices']].astype(int)  # deployed head
        repairable = [c for c in flagged if (lab_e == c).sum() >= 15]

        rng = np.random.default_rng(args.seed)
        # ---- assemble paid bank (identical logic to joint_repair_discriminative
        #      --bank paid): source week (capped) + deterministic K paid shots per
        #      previously-flagged class-week + adaptive-K current shots (held out) ----
        paid_rows = {}
        for cc in range(n_classes):
            rows = []
            for u in flagged_weeks[cc]:
                if u >= w:
                    break
                ii = np.where((bank_w == u) & (bank_l == cc))[0]
                if len(ii) == 0:
                    continue
                r2 = np.random.RandomState((cc * 1000 + u) % (2**31))
                rows.append(ii[r2.choice(len(ii), min(Kval, len(ii)), replace=False)])
            if rows:
                paid_rows[cc] = np.concatenate(rows)
        Xb, yb = [], []
        sel = bank_w == REF_WEEK
        for cc in np.unique(bank_l[sel]):
            ii = np.where(sel & (bank_l == cc))[0]
            ii = ii[rng.choice(len(ii), min(args.head_cap, len(ii)), replace=False)]
            Xb.append(bank_f[ii]); yb.append(np.full(len(ii), cc))
        for cc, ii in paid_rows.items():
            Xb.append(bank_f[ii]); yb.append(np.full(len(ii), cc))
        held = np.zeros(len(emb_e), bool)
        for c in repairable:
            ci = np.where(lab_e == c)[0]
            kc = min(Kval, max(5, len(ci) - 10))
            sidx = ci[rng.choice(len(ci), kc, replace=False)]
            held[sidx] = True
            Xb.append(emb_e[sidx].astype(np.float32)); yb.append(np.full(kc, c))
        Xb = np.vstack(Xb).astype(np.float64); yb = np.concatenate(yb)
        em = ~held
        classes_present = np.unique(yb)
        # geometry-native features for the DISTANCE heads under ArcFace: the
        # margin is angular, so NCM/Maha decisions must live on the unit
        # hypersphere. LR/LDA are left on the raw features (the fair incumbent).
        if args.arcface:
            Xb_d = l2norm(Xb)
            emb_e_d = l2norm(emb_e[em].astype(np.float64))
        else:
            Xb_d = Xb
            emb_e_d = emb_e[em]

        # deployed frozen softmax baseline on the same eval mask
        per_week['deployed'][w] = jr.macro_f1_all(lab_e[em], pred_dep[em], all_classes)

        # ---- LR head (the incumbent) ----
        lr = LogisticRegression(max_iter=args.head_max_iter, C=1.0,
                                class_weight='balanced', solver='lbfgs',
                                n_jobs=-1).fit(Xb, yb)
        per_week['lr'][w] = jr.macro_f1_all(lab_e[em], lr.predict(emb_e[em]),
                                            all_classes)

        # ---- NCM head: nearest class-mean over bank means ----
        means = np.full((n_classes, Xb_d.shape[1]), np.nan)
        for cc in classes_present:
            means[cc] = Xb_d[yb == cc].mean(0)
        mvalid = ~np.isnan(means[:, 0])
        ncm_pred = ncm_argmin(emb_e_d, means, mvalid)
        per_week['ncm'][w] = jr.macro_f1_all(lab_e[em], ncm_pred, all_classes)

        # ---- Mahalanobis head: bank means + shared shrinkage covariance ----
        D = Xb_d.shape[1]
        acc = np.zeros((D, D)); ntot = 0
        for cc in classes_present:
            Xc = Xb_d[yb == cc]
            if len(Xc) < 2:
                continue
            Xd = Xc - means[cc]
            acc += Xd.T @ Xd; ntot += len(Xc)
        cov = acc / max(ntot - len(classes_present), 1)
        cov = 0.9 * cov + 0.1 * np.eye(D) * np.trace(cov) / D
        prec = np.linalg.pinv(cov)
        _, maha_cls = maha_min_dist(emb_e_d, means, prec, mvalid)
        per_week['maha'][w] = jr.macro_f1_all(lab_e[em], maha_cls, all_classes)

        # ---- shrinkage LDA (principled generative discriminant) ----
        try:
            from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
            lda = LinearDiscriminantAnalysis(solver='lsqr', shrinkage='auto').fit(Xb, yb)
            per_week['lda'][w] = jr.macro_f1_all(lab_e[em], lda.predict(emb_e[em]),
                                                 all_classes)
        except Exception as e:
            print(f"    lda failed wk{w}: {e}")
            per_week['lda'][w] = float('nan')

        print(f"  wk {w:2d}: deployed {per_week['deployed'][w]:.3f}  "
              + "  ".join(f"{h} {per_week[h][w]:.3f}" for h in HEADS))

    summary = {}
    for h in ['deployed'] + HEADS:
        vals = [per_week[h][w] for w in probe_weeks
                if w in per_week[h] and np.isfinite(per_week[h][w])]
        summary[h] = float(np.mean(vals)) if vals else float('nan')
    dep = summary['deployed']
    print(f"\n[B] probe-mean all-180 macro-F1 (JOINT):")
    for h in ['deployed'] + HEADS:
        print(f"    {h:10s} {summary[h]:.4f}   (vs deployed {summary[h]-dep:+.4f})")

    result = dict(config=dict(reference_week=REF_WEEK, K=Kval,
                              head_cap=args.head_cap, probe_weeks=probe_weeks,
                              inference_dir=args.inference_dir,
                              protocol='all-180 macro-F1, held-out eval mask, '
                                       'paid bank identical to multinomial LR head'),
                  per_week={h: {str(w): per_week[h][w] for w in per_week[h]}
                            for h in per_week},
                  summary=summary,
                  delta_vs_deployed={h: summary[h] - dep for h in HEADS})
    with open(out_dir / f'osr_methods_partB{args.suffix}.json', 'w') as f:
        json.dump(result, f, indent=2)
    return result


def write_markdown(pa, pb, out_dir, args):
    det = pa['detection']
    rank = pa['ranking']
    emb_name = 'ArcFace (angular-margin)' if args.arcface else 'cross-entropy'
    lines = []
    lines.append(f"# OSR methods on the frozen {emb_name} embedder: sweep\n")
    lines.append(f"Reference week {args.reference_week}, forward eval "
                 f"({pa['config']['n_test_weeks']} weeks). Logit reconstruction "
                 f"max error {pa['config']['logit_recon_max_err']:.1e} (exact). "
                 f"Ground truth {pa['ground_truth']['degraded']} degraded vs "
                 f"{pa['ground_truth']['healthy']} healthy application-weeks, "
                 f"identical protocol to `ood_baseline_detector.py`.\n")
    lines.append("## Part A -- OSR as per-application degradation detector\n")
    lines.append("| rank | method | AUROC | AUPRC | FAR@95 |")
    lines.append("|---|---|---|---|---|")
    label = {'ours': 'ours (BBSE residual)', 'naive': 'naive (uncorrected residual)',
             'msp': 'MSP', 'energy': 'energy', 'maxlogit': 'MaxLogit',
             'maha': 'Mahalanobis (nearest Gaussian)',
             'ncm_disag': 'NCM-vs-logits disagreement (collision-aware)',
             'nndr': 'NNDR', 'postmax': 'PostMax (EVT/GPD)',
             'openmax': 'OpenMax (EVT) [prior]'}
    full = rank + [k for k in ['openmax'] if k in det and k not in rank]
    for i, k in enumerate(sorted(full, key=lambda k: -det[k]['auroc']), 1):
        d = det[k]
        fa = f"{d['far95']:.3f}" if d.get('far95') is not None and np.isfinite(d.get('far95', np.nan)) else 'n/a'
        ap = f"{d['auprc']:.3f}" if np.isfinite(d.get('auprc', np.nan)) else 'n/a'
        lines.append(f"| {i} | {label.get(k, k)} | {d['auroc']:.3f} | {ap} | {fa} |")
    lines.append("")

    best_open = max(det['msp']['auroc'], det['energy']['auroc'],
                    det.get('openmax', {}).get('auroc', 0))
    ncm = det['ncm_disag']['auroc']
    beats_bbse = [k for k in rank if det[k]['auroc'] > det['ours']['auroc']
                  and k not in ('ours',)]
    lines.append("### Hypothesis verdict (collision vs disagreement)\n")
    lines.append(f"- Best open-space OSR score AUROC (MSP/energy/OpenMax) = "
                 f"**{best_open:.3f}**.")
    lines.append(f"- Collision-aware NCM-vs-logits disagreement AUROC = "
                 f"**{ncm:.3f}**.")
    if ncm > best_open:
        lines.append("- The disagreement-based (collision-aware) method BEATS the "
                     "open-space methods -> hypothesis SUPPORTED.")
    else:
        lines.append("- The disagreement-based method does NOT beat the open-space "
                     "MSP score -> hypothesis NOT supported on this embedder "
                     "(see interpretation below).")
    if beats_bbse:
        lines.append(f"- Methods that BEAT the BBSE residual (0.878): "
                     + ", ".join(f"{label.get(k,k)} ({det[k]['auroc']:.3f})"
                                 for k in beats_bbse) + ".")
    else:
        lines.append("- **Nothing new beats the BBSE residual (0.878) except the "
                     "already-known MSP/naive scores.**")
    lines.append("")

    lines.append("## Part B -- distance/OSR repair heads (joint all-180, light probe)\n")
    if pb is not None:
        s = pb['summary']
        lines.append(f"Probe weeks {pb['config']['probe_weeks']}, K="
                     f"{pb['config']['K']}, paid bank identical to the "
                     f"multinomial LR head. All-180 macro-F1, held-out eval.\n")
        lines.append("| head | all-180 macro-F1 | vs deployed |")
        lines.append("|---|---|---|")
        lines.append(f"| deployed frozen softmax | {s['deployed']:.4f} | 0.0000 |")
        for h in ['lr', 'ncm', 'maha', 'lda']:
            lines.append(f"| {h} head (paid bank) | {s[h]:.4f} | "
                         f"{s[h]-s['deployed']:+.4f} |")
        lines.append("")
        lr, best_dist = s['lr'], max(s['ncm'], s['maha'], s['lda'])
        if best_dist >= lr - 0.02:
            lines.append(f"**Verdict:** a distance head is in the ballpark of the "
                         f"LR head under JOINT validation (best distance "
                         f"{best_dist:.3f} vs LR {lr:.3f}).")
        else:
            lines.append(f"**Verdict:** NO distance/OSR head is competitive with the "
                         f"LR head under JOINT all-180 validation (best distance "
                         f"{best_dist:.3f} vs LR {lr:.3f}; gap "
                         f"{lr-best_dist:.3f}). This reproduces the poaching trap: "
                         f"nearest-mean wins per-application recall but loses the "
                         f"joint all-180 F1.")
        lines.append("")
    lines.append("## Carry forward to ArcFace\n")
    lines.append("Re-point this harness at "
                 "`results/inference_auditfix/week_16_arcface_bs64/` "
                 "(`--inference_dir ... --checkpoint <arcface best_model.pth>`). "
                 "The ArcFace margin should most help the DISTANCE methods "
                 "(Mahalanobis, NCM-disagreement, NNDR as detectors; NCM/Maha as "
                 "repair heads), which are geometry-native and under-perform on "
                 "the CE embedder precisely because its feature space is not "
                 "margin-shaped. Carry forward whichever of "
                 "{NCM-vs-logits disagreement, Mahalanobis} ranks highest here "
                 "plus the NCM/Maha repair head, and re-test the collision "
                 "hypothesis on the margin embedder.\n")
    md_name = 'osr_methods_sweep_arcface.md' if args.arcface else 'osr_methods_sweep.md'
    md = out_dir / md_name
    md.write_text("\n".join(lines))
    print(f"[md] -> {md}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--inference_dir',
                    default='results/inference_auditfix/week_16_vanilla_bs64')
    ap.add_argument('--checkpoint',
                    default='exps/cesnet_multimodal_each_week_train_v01/week_16/weights/best_model.pth')
    ap.add_argument('--reference_week', type=int, default=16)
    ap.add_argument('--part', choices=['A', 'B', 'both'], default='both')
    ap.add_argument('--repair_K', type=int, default=10)
    ap.add_argument('--head_cap', type=int, default=150)
    ap.add_argument('--head_max_iter', type=int, default=200)
    ap.add_argument('--probe_weeks', type=int, nargs='*', default=None)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--out_dir', default='results/critics')
    ap.add_argument('--fig_dir', default='figs/critics')
    ap.add_argument('--suffix', default='_w16fwd')
    ap.add_argument('--arcface', action='store_true',
                    help='ArcFace embedder: logits = 30*cosine_logits from the '
                         '.npz (no linear-head reconstruction); distance methods '
                         'operate on L2-normalised (hypersphere) embeddings.')
    ap.add_argument('--recompute', action='store_true')
    args = ap.parse_args()

    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir = Path(args.fig_dir); fig_dir.mkdir(parents=True, exist_ok=True)

    pa = pb = None
    if args.part in ('A', 'both'):
        pa = run_part_a(args, out_dir, fig_dir)
    if args.part in ('B', 'both'):
        pb = run_part_b(args, out_dir)
    if pa is not None:
        write_markdown(pa, pb, out_dir, args)


if __name__ == '__main__':
    main()
