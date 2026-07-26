#!/usr/bin/env python
"""
repair_core -- ONE shared module for the maintenance / bank-management repair family.
====================================================================================

Two independent audits found the maintenance/repair scripts
(arcface_maintenance.py, bank_management_repair.py, ema_bank_repair.py,
fig_maintenance_ce_vs_arcface_proto.py, twice_jumped_observation.py,
currentweek_bigbank_repair.py) had copy-pasted the SAME primitives 3-4x each,
and shipped two real bugs. This module extracts those primitives ONCE so there is
a single, correct definition used everywhere.

Protocol (P2, the canonical maintenance protocol):
  all-180 macro-F1 (absent application -> 0), week-16 embedding 10% subsample,
  buyer purchases excluded from eval, forward weeks 17..52, FQ = weeks 41..52.
  Cold per-week head refit. Source rows capped at HEAD_CAP/app; K paid shots per
  previously-flagged (class,week); current-week flagged shots held out of eval.
  BBSE monitor PANEL flag schedule (figs/isolation_w16/isolation_scores_cache.npz),
  identical to what MEDIC uses.

Embedder selection: callers set REPAIR_INF_DIR (+ JR_REF_WEEK) in os.environ BEFORE
importing this module, exactly as before -- jr.load_week reads that dir.

BUGS FIXED HERE (see the two functions):
  BUG 2 (N_MIN_EMB=15 gate): osr_methods.fit_class_gaussians drops any class with
    < N_MIN_EMB (=15) bank rows. Under K=10-shot repair a just-repaired class has
    only ~10 rows, so it silently vanished from the Maha head -> forced F1=0, making
    Maha look like an unfair head-swap vs LR. fit_eval_maha below uses its OWN floor
    MAHA_MIN_ROWS=2: a class with >=2 rows gets a centroid (and contributes to the
    shared tied covariance); a class with <2 rows still gets a centroid but no
    covariance contribution. See fit_eval_maha.
  BUG 1 (stale-JSON contamination) is fixed in the migrated scripts' JSON-writing
    logic, not here (this module holds no persistent state).
"""
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path('/home/anatbr/students/noamshakedc/da4etc')
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / 'scripts/analysis') not in sys.path:
    sys.path.insert(0, str(ROOT / 'scripts/analysis'))

# jr must be imported AFTER the caller has set REPAIR_INF_DIR / JR_REF_WEEK.
import joint_repair_allflagged as jr             # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402

# ─────────────────────────────────────────────────────────────────────────────
# Constants (ONE place). Every scope script imported these as its own literals.
# ─────────────────────────────────────────────────────────────────────────────
REF_WEEK = jr.REF_WEEK          # 16 (from JR_REF_WEEK env, default 16)
THR = jr.THR                    # BBSE monitor operating point
N_MIN = jr.N_MIN                # class-present gate (30)
N_CLASSES = 180
K = 10                          # paid shots per previously-flagged (class,week)
HEAD_CAP = 150                  # source rows capped per application
BUDGET = 900                    # flat random buys / week
SEL_SEED = 42                   # deterministic selection seed
HEAD_SEED = 1                   # flat head-cap subsample seed
HEAD_MAX_ITER = 200             # LR lbfgs iterations
FQ_START = 41                   # final-quarter starts here
WEEKS_FULL = list(range(17, 53))
WEEKS_QUICK = [30, 36, 42, 48]

# ONE Mahalanobis shrinkage value. The three copies used 0.1, 0.01, and a
# hardcoded 0.9/0.1 (== shrink 0.1). We standardize on 0.1 (the majority /
# osr_methods Part-B value) and document it here.
MAHA_SHRINK = 0.1
# BUG 2 fix: allow a class with as few as 2 bank rows into the Maha head (was 15).
MAHA_MIN_ROWS = 2

# ONE canonical anchor set (final-quarter macro-F1). assert_anchor(name, val).
ANCHORS = {
    'flat':            0.727,   # CE flat (LR head, random buys, forget)
    'medic_lr':        0.670,   # CE MEDIC (LR head, accumulating paid bank)
    'untouched_ce':    0.573,   # frozen CE argmax
    'arcface_maha_fq': 0.631,   # ArcFace + Maha (accumulate), honest converged FQ
}


def assert_anchor(name, val, tol=0.01):
    """Fail fast if a recomputed number drifts from its known anchor."""
    a = ANCHORS[name]
    if not np.isfinite(val) or abs(val - a) > tol:
        raise AssertionError(
            f"anchor mismatch: {name} = {val:.4f} vs {a:.3f} "
            f"(|delta| {abs(val - a):.4f} > {tol})")
    return True


# ─────────────────────────────────────────────────────────────────────────────
# fq / whole helpers (ONE definition; every script re-declared these).
# ─────────────────────────────────────────────────────────────────────────────
def fq(curve, weeks):
    v = [curve[w] for w in weeks if w >= FQ_START]
    return float(np.mean(v)) if v else float('nan')


def whole(curve, weeks):
    return float(np.mean([curve[w] for w in weeks]))


# ─────────────────────────────────────────────────────────────────────────────
# PANEL flag loading + is_flagged (copied 4x).
# load_panel() returns a `panel` dict; is_flagged(panel, w, c) is pure.
# ─────────────────────────────────────────────────────────────────────────────
def load_panel():
    """Load the BBSE monitor panel (jr.PANEL). Returns a dict with R, Nt, row_of,
    fwd_all (forward weeks present in the panel), and flagged_weeks[c] = sorted
    forward weeks where class c is flagged."""
    P = np.load(jr.PANEL)
    wn = P['week_nums']
    R = P['R_corr']
    Nt = P['Ntrue']
    row_of = {int(wn[i]): i for i in range(len(wn))}
    fwd_all = sorted(int(w) for w in wn if w > REF_WEEK and int(w) in row_of)
    panel = dict(R=R, Nt=Nt, row_of=row_of, fwd_all=fwd_all)
    panel['flagged_weeks'] = {c: [w for w in fwd_all if is_flagged(panel, w, c)]
                              for c in range(N_CLASSES)}
    return panel


def is_flagged(panel, w, c):
    row_of = panel['row_of']
    if w not in row_of:
        return False
    r = row_of[w]
    return panel['R'][r, c] > THR and panel['Nt'][r, c] >= N_MIN


# ─────────────────────────────────────────────────────────────────────────────
# Week / bank loading + build_bank_index (copied 4x).
# ─────────────────────────────────────────────────────────────────────────────
def load_bank(panel):
    """Historical bank = source week + all forward weeks, raw features, from the
    (env-selected) embedder dir via jr.load_week. Returns (bank_f, bank_l, bank_w)
    plus src_emb, src_lab (for the flat arm's source subsample)."""
    src_emb, src_lab = jr.load_week(REF_WEEK)
    BE = [src_emb.astype(np.float32)]
    BL = [src_lab.copy()]
    BW = [np.full(len(src_lab), REF_WEEK)]
    for w in panel['fwd_all']:
        e, l = jr.load_week(w)
        BE.append(e.astype(np.float32))
        BL.append(l)
        BW.append(np.full(len(l), w))
    bank_f = np.vstack(BE)
    bank_l = np.concatenate(BL)
    bank_w = np.concatenate(BW)
    return (bank_f, bank_l, bank_w), src_emb, src_lab


def build_bank_index(bank):
    """np.lexsort -> (week,class) -> row-index dict + source-week per-class index.
    Precomputed once so prep_* stays O(flagged) rather than O(bank) per week."""
    bank_f, bank_l, bank_w = bank
    order = np.lexsort((bank_l, bank_w))
    bank_idx = {}
    for r in order:
        bank_idx.setdefault((int(bank_w[r]), int(bank_l[r])), []).append(r)
    bank_idx = {k: np.asarray(v) for k, v in bank_idx.items()}
    src_by_class = {cc: np.where((bank_w == REF_WEEK) & (bank_l == cc))[0]
                    for cc in np.unique(bank_l[bank_w == REF_WEEK])}
    return bank_idx, src_by_class


def build_context(quick=False):
    """One-call setup: panel + bank + index. Returns a ctx dict every scope
    script can share. weeks is WEEKS_QUICK when quick else WEEKS_FULL."""
    panel = load_panel()
    bank, src_emb, src_lab = load_bank(panel)
    bank_idx, src_by_class = build_bank_index(bank)
    return dict(panel=panel, bank=bank, bank_f=bank[0], bank_w=bank[2],
                bank_idx=bank_idx, src_by_class=src_by_class,
                src_emb=src_emb, src_lab=src_lab,
                weeks=(WEEKS_QUICK if quick else WEEKS_FULL))


# ─────────────────────────────────────────────────────────────────────────────
# eval_split: held-out current-week shots (identical across every targeted arm),
# so eval rows are IDENTICAL and only the TRAIN bank differs.
# ─────────────────────────────────────────────────────────────────────────────
def eval_split(panel, w, K=K, seed=SEL_SEED):
    """Hold out K current-week shots for each currently-repairable flagged class
    (>=15 present). Returns emb_e, lab_e, held_mask, repairable_list, shots_dict."""
    emb_e, lab_e = jr.load_week(w)
    rng = np.random.default_rng(seed)
    flagged_now = [c for c in range(N_CLASSES) if is_flagged(panel, w, c)]
    repairable = [c for c in flagged_now if (lab_e == c).sum() >= 15]
    held = np.zeros(len(emb_e), bool)
    shots = {}
    for c in repairable:
        ci = np.where(lab_e == c)[0]
        kc = min(K, max(5, len(ci) - 10))
        sidx = ci[rng.choice(len(ci), kc, replace=False)]
        held[sidx] = True
        shots[c] = sidx
    return emb_e, lab_e, held, repairable, shots


def _source_rows(src_by_class, bank_f, head_cap, seed):
    """Source rows capped at head_cap/app ('old labels for non-degraded apps')."""
    rng = np.random.default_rng(seed)
    Xb, yb = [], []
    for cc, ii in src_by_class.items():
        jj = ii[rng.choice(len(ii), min(head_cap, len(ii)), replace=False)]
        Xb.append(bank_f[jj])
        yb.append(np.full(len(jj), cc))
    return Xb, yb


def _finalize(w, Xb, yb, emb_e, lab_e, held, extra):
    Xb = np.vstack(Xb).astype(np.float64)
    yb = np.concatenate(yb)
    em = ~held
    return (w, Xb, yb, emb_e[em].astype(np.float64), lab_e[em], extra)


# ─────────────────────────────────────────────────────────────────────────────
# Label-noise model (E5): corrupt BOUGHT labels at purchase time only.
# A purchase for (class cc, week u) is corrupted with an RNG seeded by
# (noise_seed, cc, u), so the corruption is identical every time those bank
# rows are re-drawn at later refit weeks -> a mislabeled flow stays mislabeled
# in the accumulated bank forever. Evaluation labels are NEVER touched.
# noise_cfg = dict(frac, mode in {'uniform','confusion'}, seed,
#                  conf = NxN reference-week confusion COUNT matrix (rows=true),
#                         required for mode='confusion').
# noise_cfg=None (the default everywhere) is byte-identical to the old code.
# ─────────────────────────────────────────────────────────────────────────────
def corrupt_bought_labels(lab, cc, week, noise_cfg, n_classes=N_CLASSES):
    frac = noise_cfg['frac']
    if frac <= 0 or len(lab) == 0:
        return lab
    rng = np.random.default_rng([int(noise_cfg['seed']), int(cc), int(week)])
    flip = rng.random(len(lab)) < frac
    n = int(flip.sum())
    if n == 0:
        return lab
    lab = lab.copy()
    newl = None
    if noise_cfg['mode'] == 'confusion':
        p = np.asarray(noise_cfg['conf'][cc], dtype=np.float64).copy()
        p[cc] = 0.0                       # never "corrupt" to the true class
        s = p.sum()
        if s > 0:
            newl = rng.choice(n_classes, size=n, p=p / s)
    if newl is None:                      # uniform mode, or empty confusion row
        newl = rng.integers(0, n_classes - 1, size=n)
        newl[newl >= cc] += 1             # uniform over the OTHER classes
    lab[flip] = newl
    return lab


# ─────────────────────────────────────────────────────────────────────────────
# prep_targeted: accumulating MEDIC paid bank (copied 4x). Source (capped) +
# K paid shots per previously-flagged (class,week) + current-week held shots.
# ─────────────────────────────────────────────────────────────────────────────
def prep_targeted(panel, w, bank_f, bank_idx, src_by_class,
                  K=K, head_cap=HEAD_CAP, seed=SEL_SEED, noise_cfg=None):
    flagged_weeks = panel['flagged_weeks']
    emb_e, lab_e, held, repairable, shots = eval_split(panel, w, K, seed)
    Xb, yb = _source_rows(src_by_class, bank_f, head_cap, seed)
    for cc in range(N_CLASSES):
        rows, labs = [], []
        for u in flagged_weeks[cc]:
            if u >= w:
                break
            ii = bank_idx.get((u, cc))
            if ii is None or len(ii) == 0:
                continue
            r2 = np.random.RandomState((cc * 1000 + u) % (2**31))
            sel = ii[r2.choice(len(ii), min(K, len(ii)), replace=False)]
            lab = np.full(len(sel), cc)
            if noise_cfg is not None:
                lab = corrupt_bought_labels(lab, cc, u, noise_cfg)
            rows.append(sel)
            labs.append(lab)
        if rows:
            Xb.append(bank_f[np.concatenate(rows)])
            yb.append(np.concatenate(labs))
    for c, sidx in shots.items():
        lab = np.full(len(sidx), c)
        if noise_cfg is not None:
            lab = corrupt_bought_labels(lab, c, w, noise_cfg)
        Xb.append(emb_e[sidx].astype(np.float32))
        yb.append(lab)
    return _finalize(w, Xb, yb, emb_e, lab_e, held, len(repairable))


# ─────────────────────────────────────────────────────────────────────────────
# prep_flat: random-buy forgetting bank (copied 3x). Source (capped) + all
# prior-week random buys + this week's random buys (held). Matches
# scripts/baselines/flat_bankrefit_ctrl.py: BUDGET uniform-random flows/week.
# ─────────────────────────────────────────────────────────────────────────────
def prep_flat(panel, w, src_X, src_lab, budget=BUDGET, head_cap=HEAD_CAP,
              sel_seed=SEL_SEED, head_seed=HEAD_SEED):
    emb_e, lab_e = jr.load_week(w)
    rng = np.random.default_rng(head_seed)
    Xb, yb = [], []
    for cc in np.unique(src_lab):
        ii = np.where(src_lab == cc)[0]
        ii = ii[rng.choice(len(ii), min(head_cap, len(ii)), replace=False)]
        Xb.append(src_X[ii])
        yb.append(np.full(len(ii), cc))
    for u in range(REF_WEEK + 1, w):
        e_u, l_u = jr.load_week(u)
        srng = np.random.default_rng(sel_seed * 100000 + u)
        buy = srng.choice(len(e_u), min(budget, len(e_u)), replace=False)
        Xb.append(e_u[buy].astype(np.float32))
        yb.append(l_u[buy].astype(np.int64))
    srng = np.random.default_rng(sel_seed * 100000 + w)
    buy = srng.choice(len(emb_e), min(budget, len(emb_e)), replace=False)
    held = np.zeros(len(emb_e), bool)
    held[buy] = True
    Xb.append(emb_e[buy].astype(np.float32))
    yb.append(lab_e[buy].astype(np.int64))
    return _finalize(w, Xb, yb, emb_e, lab_e, held, None)


# ─────────────────────────────────────────────────────────────────────────────
# Heads (cold fit per week). Each takes a (w, Xb, yb, X_eval, y_eval, extra)
# payload and returns (w, macroF1_all, extra).
# ─────────────────────────────────────────────────────────────────────────────
def fit_eval_lr(payload, head_max_iter=HEAD_MAX_ITER):
    """Cold multinomial LogisticRegression head (C=1, balanced, lbfgs). All
    classes present in yb get a column; joint all-180 macro-F1 on held-out eval."""
    w, Xb, yb, X_eval, y_eval, extra = payload
    clf = LogisticRegression(max_iter=head_max_iter, C=1.0,
                             class_weight='balanced', solver='lbfgs',
                             n_jobs=1).fit(Xb, yb)
    pred = clf.predict(X_eval)
    return w, jr.macro_f1_all(y_eval, pred, np.arange(N_CLASSES)), extra


def maha_predict(Xb, yb, X_eval, shrink=MAHA_SHRINK, l2norm_feats=False):
    """Fit the tied shrinkage-covariance Mahalanobis centroid head on (Xb, yb) and
    return predictions on X_eval. Shared centroid geometry with the BUG-2 fix (a
    class with >=2 rows contributes to the shared covariance; every present class
    gets a centroid, so K-shot repaired classes are real competitors). Callers that
    need per-class extraction (e.g. twice_jumped_observation) reuse this."""
    Xb = np.ascontiguousarray(Xb, dtype=np.float64)
    X_eval = np.ascontiguousarray(X_eval, dtype=np.float64)
    if l2norm_feats:
        Xb = Xb / (np.linalg.norm(Xb, axis=1, keepdims=True) + 1e-12)
        X_eval = X_eval / (np.linalg.norm(X_eval, axis=1, keepdims=True) + 1e-12)
    D = Xb.shape[1]
    classes_present = np.unique(yb)
    means = np.full((N_CLASSES, D), np.nan)
    for cc in classes_present:
        means[cc] = Xb[yb == cc].mean(0)
    valid = ~np.isnan(means[:, 0])
    acc = np.zeros((D, D))
    ntot = 0
    ncov = 0
    for cc in classes_present:
        Xc = Xb[yb == cc]
        if len(Xc) < MAHA_MIN_ROWS:
            continue
        Xd = Xc - means[cc]
        acc += Xd.T @ Xd
        ntot += len(Xc)
        ncov += 1
    cov = acc / max(ntot - ncov, 1)
    cov = (1 - shrink) * cov + shrink * np.eye(D) * np.trace(cov) / D
    prec = np.linalg.pinv(cov)
    from osr_methods import maha_min_dist
    _, pred = maha_min_dist(X_eval, means, prec, valid)
    return pred


def fit_eval_maha(payload, shrink=MAHA_SHRINK, l2norm_feats=False):
    """Tied shrinkage-covariance Mahalanobis nearest-centroid head, ONE shrink
    (MAHA_SHRINK=0.1). Joint all-180 macro-F1 on held-out eval.

    BUG 2 fix: this does NOT use osr_methods.fit_class_gaussians (whose N_MIN_EMB=15
    floor drops every K=10-shot repaired class -> forced F1=0). Instead:
      - every class present in yb gets a centroid (mean), regardless of count;
      - a class with >= MAHA_MIN_ROWS (=2) rows also contributes to the SHARED tied
        covariance; a class with 1 row still gets its centroid (predicted via the
        shared precision). So a just-repaired 10-shot class is a real competitor.

    l2norm_feats=True projects onto the unit hypersphere first (ArcFace geometry).
    """
    w, Xb, yb, X_eval, y_eval, extra = payload
    pred = maha_predict(Xb, yb, X_eval, shrink=shrink, l2norm_feats=l2norm_feats)
    return w, jr.macro_f1_all(y_eval, pred, np.arange(N_CLASSES)), extra
