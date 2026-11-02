#!/usr/bin/env python
"""Hindsight scoring layer: true per-week macro-F1, oracle envelopes, crossover.

These use TRUE LABELS and are used ONLY for scoring / mirror-validation, never
inside a controller's decision.
"""
import numpy as np
from sklearn.metrics import f1_score

from streams import NUM_CLASSES

LABELS = np.arange(NUM_CLASSES)
FQ_WEEKS = list(range(41, 53))  # final quarter, paper convention (wks 41-52)


def macro_f1(true, pred):
    return float(f1_score(true, pred, labels=LABELS, average="macro", zero_division=0))


def true_f1_series(static_wds, bg_wds):
    """Per-week true macro-F1 for static and background. Returns dict week->(fs,fb).
    bg missing weeks -> use static (background unavailable => serve static)."""
    out = {}
    for w, swd in static_wds.items():
        fs = macro_f1(swd.true, swd.pred)
        if w in bg_wds and bg_wds[w] is not None:
            bwd = bg_wds[w]
            fb = macro_f1(bwd.true, bwd.pred)
        else:
            fb = None
        out[w] = (fs, fb)
    return out


def true_crossover_week(f1s, eval_weeks):
    """First eval week w where background is persistently better than static
    (bg>=static for that week AND stays >= on average afterward). We define the
    true crossover as the first week from which the background's mean forward F1
    exceeds static's mean forward F1. Returns None if never."""
    weeks = [w for w in eval_weeks if f1s.get(w, (None, None))[1] is not None]
    for i, w in enumerate(weeks):
        fwd = weeks[i:]
        sb = np.array([f1s[x][1] for x in fwd])
        ss = np.array([f1s[x][0] for x in fwd])
        if sb.mean() > ss.mean():
            return w
    return None


def served_f1(f1s, decisions, eval_weeks):
    """Given controller decisions (week->'static'|'bg'), the served true F1 series.
    If bg chosen but unavailable that week, falls back to static."""
    out = {}
    for w in eval_weeks:
        if w not in f1s:
            continue
        fs, fb = f1s[w]
        if decisions.get(w, "static") == "bg" and fb is not None:
            out[w] = fb
        else:
            out[w] = fs
    return out


def envelope(f1s, eval_weeks):
    """Per-week oracle envelope max(static,bg)."""
    out = {}
    for w in eval_weeks:
        if w not in f1s:
            continue
        fs, fb = f1s[w]
        out[w] = fs if fb is None else max(fs, fb)
    return out


def oracle_commit_flip(f1s, eval_weeks):
    """Best hindsight commit-once policy: choose flip week w* (or never) that
    maximizes mean served F1 (static before w*, bg from w* on). Returns
    (best_week or None, served_series)."""
    weeks = [w for w in eval_weeks if w in f1s]
    best_val, best_w, best_series = -1, None, None
    # candidate: never flip
    for cand in [None] + weeks:
        dec = {}
        flipped = False
        for w in weeks:
            if cand is not None and w >= cand:
                flipped = True
            dec[w] = "bg" if flipped else "static"
        s = served_f1(f1s, dec, weeks)
        val = np.mean(list(s.values()))
        if val > best_val:
            best_val, best_w, best_series = val, cand, s
    return best_w, best_series


def summarize(served, eval_weeks):
    weeks = [w for w in eval_weeks if w in served]
    vals = np.array([served[w] for w in weeks])
    fq = [w for w in weeks if w in FQ_WEEKS]
    fq_mean = float(np.mean([served[w] for w in fq])) if fq else float("nan")
    return dict(area=float(vals.mean()), fq_mean=fq_mean, n_weeks=len(weeks))
