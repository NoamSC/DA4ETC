#!/usr/bin/env python
"""Label-free health signals + BBSE residual + cross-stream calibration.

All per-week signals are computed from softmax / pseudo-logits / preds only
(NO true labels), except the true F1 which is hindsight-only (scoring layer).

Signal conventions
------------------
We orient EVERY signal so that HIGHER = HEALTHIER (background looks good).
  * mean max-softmax confidence          -> higher healthier            (+)
  * mean top1-top2 margin                -> higher healthier            (+)
  * neg mean predictive entropy          -> higher healthier            (+)  (= -entropy)
  * neg free energy                      -> higher healthier            (+)  (= +mean logsumexp)
  * neg BBSE entropy residual (gap)      -> higher healthier            (+)  (= -gap)
Disagreement rate is a relational signal (static vs stream), handled separately.

Calibration modes (making two different models comparable)
----------------------------------------------------------
  1. 'zscore'  : per-stream z-score of the raw signal using mu/sigma from the
                 stream's OWN early healthy weeks strictly before first eval week.
  2. 'bbse'    : the BBSE residual, already model-relative (no cross-model scale).
  3. 'paired'  : scale-free per-flow paired claim -- for each flow, whichever
                 model claims higher confidence / larger margin / lower energy
                 "wins"; the statistic is the background-claim-majority fraction.
"""
import numpy as np

from streams import NUM_CLASSES

EPS = 1e-12


# ── primitive per-week reductions (label-free) ──────────────────────────────
def _clip(sm):
    return np.clip(sm, EPS, 1.0)


def mean_entropy(sm):
    p = _clip(sm)
    return float(-np.sum(p * np.log(p), axis=1).mean())


def mean_maxconf(sm):
    return float(sm.max(axis=1).mean())


def mean_margin(sm):
    part = np.partition(sm, -2, axis=1)
    return float((part[:, -1] - part[:, -2]).mean())


def mean_free_energy(sm):
    """Free energy = -mean logsumexp(logits). Pseudo-logits = log(softmax+eps).
    Since softmax already sums to 1, logsumexp of log-probs would be ~0; to get a
    meaningful energy we use pseudo-logits with a temperature-free convention:
    logit_i = log(p_i+eps); E = -logsumexp(logit). Lower E = more confident."""
    logit = np.log(sm + EPS)
    lse = np.log(np.exp(logit - logit.max(axis=1, keepdims=True)).sum(axis=1)) \
        + logit.max(axis=1)
    return float(-lse.mean())


def disagreement_rate(pred_static, pred_bg):
    return float((pred_static != pred_bg).mean())


# ── BBSE reference (built on the model's OWN source week) ────────────────────
from sklearn.metrics import confusion_matrix  # noqa: E402


def build_bbse_ref(ref_true, ref_pred, ref_softmax, num_classes=NUM_CLASSES):
    cm = confusion_matrix(ref_true, ref_pred,
                          labels=list(range(num_classes))).astype(float)
    row = cm.sum(1, keepdims=True); row[row == 0] = 1
    C_T = (cm / row).T
    C_T_pinv = np.linalg.pinv(C_T, rcond=1e-2)
    counts = np.bincount(ref_true, minlength=num_classes).astype(float)
    p_train = counts / counts.sum()
    h_ref = np.full(num_classes, np.nan)
    for c in range(num_classes):
        m = ref_true == c
        if m.sum() > 0:
            p = np.clip(ref_softmax[m], EPS, 1.0)
            h_ref[c] = float(-np.sum(p * np.log(p), axis=1).mean())
    valid = ~np.isnan(h_ref)
    return dict(C_T_pinv=C_T_pinv, p_train=p_train, h_ref=h_ref, valid=valid,
                num_classes=num_classes)


def bbse_gap(sm, pred, ref):
    """BBSE-corrected entropy residual (higher = more degradation). Mirrors
    scripts/analysis/auroc_anomaly_detection.gap_bbse."""
    K = ref["num_classes"]
    q = np.bincount(pred, minlength=K).astype(float)
    if q.sum() > 0:
        q /= q.sum()
    w = np.clip(ref["C_T_pinv"] @ q, 0, None)
    if w.sum() > 0:
        w /= w.sum()
    v = ref["valid"]
    return mean_entropy(sm) - float(np.dot(w[v], ref["h_ref"][v]))


# ── the full per-week label-free signal vector (health-oriented) ────────────
# name -> (needs_softmax, fn(sm,pred,ref)-> value ALREADY oriented higher=healthier)
def week_signals(sm, pred, bbse_ref):
    """Return dict of health-oriented raw signals for one week/stream.
    All 'higher = healthier'."""
    out = {}
    if sm is not None:
        out["conf"] = mean_maxconf(sm)
        out["margin"] = mean_margin(sm)
        out["neg_entropy"] = -mean_entropy(sm)
        out["neg_energy"] = -mean_free_energy(sm)
        if bbse_ref is not None:
            out["neg_bbse"] = -bbse_gap(sm, pred, bbse_ref)
    return out


LABELFREE_SIGNALS = ["conf", "margin", "neg_entropy", "neg_energy", "neg_bbse"]


# ── calibration (cross-stream) ──────────────────────────────────────────────
def zscore_series(raw_by_week, baseline_weeks):
    """Standardize a {week: value} series against mu/sigma from baseline_weeks
    (strictly the calibration weeks; leakage-safe: baseline < first eval week)."""
    base = np.array([raw_by_week[w] for w in baseline_weeks if w in raw_by_week], float)
    if len(base) == 0:
        mu, sd = 0.0, 1.0
    else:
        mu = float(base.mean())
        sd = float(base.std())
        if sd < 1e-9:
            sd = 1.0
    return {w: (v - mu) / sd for w, v in raw_by_week.items()}, mu, sd


def paired_claim_fraction(static_wd, bg_wd, key="conf"):
    """Scale-free per-flow paired statistic: fraction of flows where the
    background model 'claims' the flow more strongly than static.
    key in {'conf','margin','energy'}. Returns bg-claim majority fraction in
    [0,1]; 0.5 = tie. Ties split 0.5."""
    if static_wd.softmax is None or bg_wd.softmax is None:
        return np.nan
    if key == "conf":
        s = static_wd.softmax.max(1)
        b = bg_wd.softmax.max(1)
    elif key == "margin":
        ps = np.partition(static_wd.softmax, -2, 1)
        pb = np.partition(bg_wd.softmax, -2, 1)
        s = ps[:, -1] - ps[:, -2]
        b = pb[:, -1] - pb[:, -2]
    elif key == "energy":  # lower energy = stronger claim -> invert
        s = -(-np.log(np.exp(np.log(static_wd.softmax + EPS) -
              np.log(static_wd.softmax + EPS).max(1, keepdims=True)).sum(1)))
        b = -(-np.log(np.exp(np.log(bg_wd.softmax + EPS) -
              np.log(bg_wd.softmax + EPS).max(1, keepdims=True)).sum(1)))
    else:
        raise ValueError(key)
    win = (b > s).astype(float)
    win[b == s] = 0.5
    return float(win.mean())
