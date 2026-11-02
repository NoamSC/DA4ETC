#!/usr/bin/env python
"""
LOGIT/SOFTMAX-SPACE OSR / OOD detectors as per-application degradation detectors.
=================================================================================

Sibling of scripts/analysis/osr_methods.py (feature-space group lives there; DO
NOT edit it -- it is shared). This file owns the LOGIT/SOFTMAX-space group and is
self-contained: it imports only stable helpers (load_week / per_class_f1 /
constants) from precision_isolation_ablation, and replicates the EXACT
region-residual + AUROC protocol used by osr_methods.py Part A so the numbers are
directly comparable to BBSE / MSP / energy.

Per-flow OOD scores (higher = more OOD), computed on the 10% embedding subsample
of every forward week and aggregated per PREDICTED-application region as a
RESIDUAL vs the reference-week per-region mean:

  msp        : -max_k softmax_k                       (Hendrycks & Gimpel 2017)
  maxlogit   : -max_k z_k    (arcface z = 30*cosine)  (Hendrycks et al. 2019)
  energy     : -logsumexp(z) (=+energy, higher=OOD)   (Liu et al. 2020)
  entropy    :  Shannon entropy of softmax
  gen        :  generalized entropy score, gamma=0.1, top-M=10  (Liu et al. CVPR22)
  kl_match   :  min_k KL( softmax || template_k ), templates = per-class mean
                softmax on the reference week (higher = far from all templates)
  energy_t   :  temperature-scaled energy, T=1000  (ODIN-without-input-perturb)

Backbones (both scored):
  arcface : results/inference_auditfix/week_16_arcface_bs64    (z = 30*cosine_logits)
  ce      : results/inference_auditfix/week_16_vanilla_bs64     (softmax only; for the
            logit-space scores we recompute exact logits z = emb@W.T + b from the
            week_16 classifier head, matching osr_methods.py / ood_baseline_detector)

Ground-truth degraded application-week (from figs/isolation_w16/isolation_scores_cache.npz):
  (f1_ref[c] - F1_true[w,c]) > DELTA_DEG(0.15) AND Ntrue[w,c] >= N_MIN(30);
  healthy if drop <= EPS_HEALTHY(0.05). Reference week 16, forward weeks 17-52.

Output: results/critics/osr_bench_logit.json
  {method: {arcface_auroc, ce_auroc, n_degraded, n_healthy}}  (incremental-safe)
"""
import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
from scipy.special import logsumexp, softmax as _sm
from sklearn.metrics import roc_auc_score

ROOT = Path('/home/anatbr/students/noamshakedc/da4etc')
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts/analysis'))

from scripts.analysis.precision_isolation_ablation import (  # noqa: E402
    DELTA_DEG, EPS_HEALTHY, N_MIN, N_MIN_EMB, load_week,
)
from scripts.analysis.ood_baseline_detector import (  # noqa: E402
    load_classifier_head, logits_from_emb,
)

ARCFACE_SCALE = 30.0
ISO_CACHE = ROOT / 'figs/isolation_w16/isolation_scores_cache.npz'

BACKBONES = {
    'arcface': ROOT / 'results/inference_auditfix/week_16_arcface_bs64',
    'ce':      ROOT / 'results/inference_auditfix/week_16_vanilla_bs64',
}
CE_CHECKPOINT = (ROOT / 'exps/cesnet_multimodal_each_week_train_v01/week_16'
                 '/weights/best_model.pth')
REF_WEEK = 16

# GEN hyperparameters (Liu et al., "GEN: Pushing the Limits of Softmax-Based
# OOD Detection", CVPR 2022): gamma=0.1, truncate to top-M probabilities.
GEN_GAMMA = 0.1
GEN_TOPM = 10


# ══════════════════════════════════════════════════════════════════════════
# logit provenance per backbone
# ══════════════════════════════════════════════════════════════════════════
def get_logits(npz_path, eidx, backbone, W=None, b=None):
    """Exact per-flow logits on the embedding subsample [Nsub, C].
    arcface: z = 30*cosine_logits (verified to reproduce stored softmax).
    ce     : z = emb @ W.T + b from the week_16 linear classifier head."""
    d = np.load(npz_path)
    if backbone == 'arcface':
        return ARCFACE_SCALE * d['cosine_logits'][eidx].astype(np.float64)
    # `embeddings` is already the subsample (Nsub rows, in eidx order); do NOT
    # re-index it by eidx (those are FULL-array indices, max ~354155 >> Nsub 35416).
    return logits_from_emb(d['embeddings'], W, b)


# ══════════════════════════════════════════════════════════════════════════
# per-flow OOD scorers (higher = more OOD)
# ══════════════════════════════════════════════════════════════════════════
def softmax_stable(logits):
    return _sm(logits, axis=1)


def score_msp(logits, sm):
    return -sm.max(axis=1)


def score_maxlogit(logits, sm):
    return -logits.max(axis=1)


def score_energy(logits, sm, T=1.0):
    # energy E(x) = -T*logsumexp(z/T); OOD score = +E (higher energy = more OOD)
    return -T * logsumexp(logits / T, axis=1)


def score_energy_t(logits, sm):
    return score_energy(logits, sm, T=1000.0)


def score_entropy(logits, sm):
    p = np.clip(sm, 1e-12, 1.0)
    return -np.sum(p * np.log(p), axis=1)


def score_gen(logits, sm, gamma=GEN_GAMMA, topm=GEN_TOPM):
    """Generalized entropy score (GEN). On the top-M softmax probs (renormalised),
    G = sum_i p_i^gamma (1-p_i)^gamma. Larger G = flatter = more OOD."""
    C = sm.shape[1]
    m = min(topm, C)
    # top-M probabilities per row
    part = np.partition(sm, C - m, axis=1)[:, C - m:]           # [N, m]
    part = part / np.clip(part.sum(axis=1, keepdims=True), 1e-12, None)
    part = np.clip(part, 1e-12, 1.0)
    return np.sum(part ** gamma * (1.0 - part) ** gamma, axis=1)


def build_kl_templates(ref_sm, ref_true, num_classes):
    """Per-class mean softmax template on the reference week (TRUE labels).
    Returns [C, C] row-stochastic templates, NaN rows for absent classes."""
    T = np.full((num_classes, num_classes), np.nan)
    for c in range(num_classes):
        mask = ref_true == c
        if int(mask.sum()) < N_MIN_EMB:
            continue
        t = ref_sm[mask].mean(0)
        t = np.clip(t, 1e-8, None)
        t /= t.sum()
        T[c] = t
    return T


def score_kl_match(sm, templates):
    """Min KL(p || template_k) over valid class templates, per flow.
    High = far from every reference template (more OOD)."""
    valid = np.where(~np.isnan(templates[:, 0]))[0]
    Tv = templates[valid]                                       # [V, C]
    logT = np.log(np.clip(Tv, 1e-8, None))                     # [V, C]
    p = np.clip(sm, 1e-12, 1.0)
    logp = np.log(p)                                            # [N, C]
    # KL(p||t)_k = sum_c p_c (logp_c - logT_kc) = (p.logp) - p @ logT.T
    p_logp = np.sum(p * logp, axis=1, keepdims=True)           # [N,1]
    kl = p_logp - p @ logT.T                                   # [N, V]
    return kl.min(axis=1)


SCORERS = {
    'msp':      score_msp,
    'maxlogit': score_maxlogit,
    'energy':   score_energy,
    'entropy':  score_entropy,
    'gen':      score_gen,
    'energy_t': score_energy_t,
    # kl_match handled separately (needs templates)
}
METHODS = list(SCORERS.keys()) + ['kl_match']


# ══════════════════════════════════════════════════════════════════════════
# region-residual protocol (replicates osr_methods.py Part A exactly)
# ══════════════════════════════════════════════════════════════════════════
def region_means(scores, pred_emb, num_classes):
    """Mean per-flow score over the flows PREDICTED into each region.
    NaN where region < N_MIN_EMB (matches osr_methods / ood_baseline gating)."""
    out = np.full(num_classes, np.nan)
    for c in range(num_classes):
        m = pred_emb == c
        if int(m.sum()) >= N_MIN_EMB:
            out[c] = float(scores[m].mean())
    return out


def compute_backbone(backbone, inference_dir, iso, recompute_only=None):
    """Return S[method] = array[n_weeks, num_classes] of region residuals for
    every forward week, plus the aligned week_nums list."""
    files = sorted(inference_dir.glob('WEEK-2022-*.npz'),
                   key=lambda p: int(re.search(r'(\d+)$', p.stem).group(1)))
    wn_of = lambda p: int(re.search(r'(\d+)$', p.stem).group(1))
    ref_file = next(p for p in files if wn_of(p) == REF_WEEK)

    ref_true, ref_pred, ref_soft, ref_emb, ref_eidx = load_week(ref_file)
    num_classes = ref_soft.shape[1]
    emb_dim = ref_emb.shape[1]

    W = b = None
    if backbone == 'ce':
        W, b = load_classifier_head(CE_CHECKPOINT, num_classes, emb_dim)

    # reference logits + reconstruction sanity
    ref_logits = get_logits(ref_file, ref_eidx, backbone, W, b)
    recon = softmax_stable(ref_logits)
    max_err = float(np.abs(recon - ref_soft[ref_eidx]).max())
    print(f"[{backbone}] logit->softmax reconstruction max err {max_err:.2e}")

    ref_true_emb = ref_true[ref_eidx]
    ref_pred_emb = ref_pred[ref_eidx]
    ref_sm = softmax_stable(ref_logits)
    kl_templates = build_kl_templates(ref_sm, ref_true_emb, num_classes)

    # reference per-region means (residual baseline)
    ref_region = {}
    for name in METHODS:
        if name == 'kl_match':
            sc = score_kl_match(ref_sm, kl_templates)
        else:
            sc = SCORERS[name](ref_logits, ref_sm)
        ref_region[name] = region_means(sc, ref_pred_emb, num_classes)

    test_files = [p for p in files if wn_of(p) > REF_WEEK]
    week_nums = [wn_of(p) for p in test_files]
    S = {name: np.full((len(test_files), num_classes), np.nan) for name in METHODS}

    for wi, p in enumerate(test_files):
        _, pred, soft, emb, eidx = load_week(p)
        pred_emb = pred[eidx]
        logits = get_logits(p, eidx, backbone, W, b)
        sm = softmax_stable(logits)
        for name in METHODS:
            if name == 'kl_match':
                sc = score_kl_match(sm, kl_templates)
            else:
                sc = SCORERS[name](logits, sm)
            reg = region_means(sc, pred_emb, num_classes)
            S[name][wi] = reg - ref_region[name]     # residual, higher = worse
        print(f"  [{backbone}] wk {wn_of(p):2d}: "
              + " ".join(f"{k}:{np.isfinite(S[k][wi]).sum():3d}" for k in METHODS))
    return S, np.array(week_nums), num_classes


def auroc_for_backbone(backbone, inference_dir, iso):
    """Full pipeline: region residuals -> degraded-app-week AUROC per method."""
    S, week_nums, num_classes = compute_backbone(backbone, inference_dir, iso)

    # align isolation-cache ground truth to the forward weeks we scored
    iso_wn = list(iso['week_nums'])
    row_of = {int(w): i for i, w in enumerate(iso_wn)}
    rows = [row_of[int(w)] for w in week_nums]
    F1_true = iso['F1_true'][rows]              # [W, C]
    Ntrue = iso['Ntrue'][rows]                  # [W, C]
    f1_ref = iso['f1_ref']                      # [C]

    drop = f1_ref[None, :] - F1_true
    present = (Ntrue >= N_MIN) & np.isfinite(f1_ref)[None, :] & (f1_ref[None, :] > 0)
    gt_deg = present & (drop > DELTA_DEG)
    gt_healthy = present & (drop <= EPS_HEALTHY)
    eval_mask = gt_deg | gt_healthy

    results = {}
    for name in METHODS:
        sc = S[name]
        m = eval_mask & np.isfinite(sc)
        y = gt_deg[m].astype(int)
        s = sc[m]
        if y.sum() == 0 or y.sum() == m.sum():
            au = float('nan')
        else:
            au = float(roc_auc_score(y, s))
        results[name] = dict(auroc=au, n_eval=int(m.sum()), n_pos=int(y.sum()))
    return results, int(gt_deg.sum()), int(gt_healthy.sum())


# ══════════════════════════════════════════════════════════════════════════
# runner (incremental-safe)
# ══════════════════════════════════════════════════════════════════════════
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--backbone', choices=['arcface', 'ce', 'both'], default='both')
    ap.add_argument('--out', default='results/critics/osr_bench_logit.json')
    args = ap.parse_args()

    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)

    iso = np.load(ISO_CACHE)
    n_deg = n_heal = None

    # incremental-safe: load existing, update only requested backbone(s)
    if out_path.exists():
        existing = json.load(open(out_path))
    else:
        existing = {}
    result = {m: existing.get(m, {}) for m in METHODS}

    targets = ['arcface', 'ce'] if args.backbone == 'both' else [args.backbone]
    for bk in targets:
        print(f"\n=== backbone: {bk} ===")
        res, n_deg, n_heal = auroc_for_backbone(bk, BACKBONES[bk], iso)
        for m in METHODS:
            result.setdefault(m, {})
            result[m][f'{bk}_auroc'] = res[m]['auroc']
            result[m]['n_degraded'] = n_deg
            result[m]['n_healthy'] = n_heal
        print(f"[{bk}] AUROC per method:")
        for m in sorted(METHODS, key=lambda k: -(res[k]['auroc']
                        if np.isfinite(res[k]['auroc']) else -1)):
            print(f"    {m:10s} {res[m]['auroc']:.3f}  (n={res[m]['n_eval']}, "
                  f"pos={res[m]['n_pos']})")

    with open(out_path, 'w') as f:
        json.dump(result, f, indent=2)
    print(f"\nwrote {out_path}")


if __name__ == '__main__':
    main()
