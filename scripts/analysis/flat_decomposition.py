#!/usr/bin/env python
"""
flat_decomposition -- ATTRIBUTE flat's final-quarter edge over targeted MEDIC to
concrete mechanisms.  Built entirely on repair_core (rc) primitives, P2 protocol.
====================================================================================

CONTEXT.  On the canonical maintenance benchmark, "flat" (uniform-random labeling,
BUDGET=900 flows/week, FORGETTING bank) beats "targeted MEDIC" (BBSE-flagged K=10
accumulating paid bank) at the final quarter (FQ, weeks 41..52):
    flat      FQ all-180 macro-F1 = 0.727  (rc.ANCHORS['flat'])
    targeted  FQ all-180 macro-F1 = 0.670  (rc.ANCHORS['medic_lr'])
a 5.7-pt gap.  This script decomposes WHERE that gap lives.

PROTOCOL (P2, identical to repair_core / jumpstay_repair):
  all-180 macro-F1 (absent app -> 0), week-16 vanilla embedding 10% subsample,
  buyer purchases excluded from eval, forward weeks 17..52, FQ = weeks 41..52,
  cold per-week LR head refit, source cap 150/app from REF_WEEK=16, K=10 paid
  shots per (previously-flagged app, week) for targeted, BBSE monitor PANEL flags.

HYPOTHESES / ARMS
  gate           reproduce flat (~0.727) + targeted (~0.670)          [correctness]
  H5 coverage-of-unflagged: split the 180 apps at each FQ week into
     "ever-flagged in FQ" vs "never-flagged (in FQ)", report macro-F1 restricted
     to each subset for BOTH flat and targeted -> localizes flat's edge.
  H6 coverage-not-sampling ('flat_on_flagged_only'): prep_flat but only KEEP
     bought/relabeled flows whose true label is CURRENTLY flagged; source cap for
     the rest.  If FQ collapses to ~targeted, flat's win is pure coverage of the
     unflagged/stable set, not the random-sampling scheme.
  H7 cheap-coverage-recovers ('targeted_plus_random_unflagged'): targeted MEDIC
     PLUS a small random current-week buy for UNFLAGGED present apps only
     (sweep extra budget = {1,3,10} labels / unflagged present app, held out of
     eval).  Does lightly covering the stable set recover most of the gap?
  H8 poaching: at FQ, normalized 180x180 confusion matrix for deployed vs
     flat-repaired vs targeted-repaired; total off-diagonal mass + top-10
     app-pairs where TARGETING has MORE confusion than flat.

Weeks are pre-cached ONCE (avoids rc.prep_flat's O(W^2) reloading).  prep runs in
the MAIN process; only small (w, y_eval, pred, extra) payloads come back from
joblib workers (bank stays out of the return path).

OUTPUT
  results/critics/flat_decomposition.json  (all arm FQ + subset splits + poaching)
  results/critics/flat_decomposition.md    (per-hypothesis SUPPORTED/DEBUNKED/PARTIAL)

RUN (CPU-only, slurm cpu-killable, NO gpu gres):
  python scripts/analysis/flat_decomposition.py            # full weeks 17..52
  python scripts/analysis/flat_decomposition.py --quick    # 2-week smoke 42,48
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
           'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_v, '1')

import numpy as np

ROOT = Path('/home/anatbr/students/noamshakedc/da4etc')
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts/analysis'))

_DEFAULT_DIR = 'results/inference_auditfix/week_16_vanilla_bs64'
os.environ.setdefault('REPAIR_INF_DIR', str(ROOT / _DEFAULT_DIR))
os.environ.setdefault('JR_REF_WEEK', '16')
INF_DIR = os.environ['REPAIR_INF_DIR']

import joint_repair_allflagged as jr          # noqa: E402
import repair_core as rc                        # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from joblib import Parallel, delayed           # noqa: E402

REF_WEEK = rc.REF_WEEK
FQ_START = rc.FQ_START
N_CLASSES = rc.N_CLASSES
BUDGET = rc.BUDGET
HEAD_CAP = rc.HEAD_CAP
SEL_SEED = rc.SEL_SEED
HEAD_SEED = rc.HEAD_SEED
K = rc.K
HEAD_MAX_ITER = rc.HEAD_MAX_ITER
ALL_CLASSES = np.arange(N_CLASSES)


# --------------------------------------------------------------------------- #
# Head that returns PREDICTIONS (small: eval rows only).  Bank (Xb) is consumed
# inside the worker and NOT returned -- only (w, y_eval, pred, extra) comes back,
# so per-app / subset macro-F1 and confusion matrices are computed in main().
# --------------------------------------------------------------------------- #
def fit_predict(payload, head_max_iter=HEAD_MAX_ITER):
    w, Xb, yb, X_eval, y_eval, extra = payload
    clf = LogisticRegression(max_iter=head_max_iter, C=1.0,
                             class_weight='balanced', solver='lbfgs',
                             n_jobs=1).fit(Xb, yb)
    pred = clf.predict(X_eval)
    return (int(w), y_eval.astype(np.int64), pred.astype(np.int64), extra)


def macro_f1_subset(true, pred, classes):
    """P2 macro-F1 over exactly `classes` (absent-in-subset app -> 0)."""
    if len(classes) == 0:
        return float('nan')
    return jr.macro_f1_all(true, pred, np.asarray(classes))


# --------------------------------------------------------------------------- #
# One-time week cache {w: (emb float32, lab int64)}.
# --------------------------------------------------------------------------- #
def build_cache(weeks):
    need = sorted(set([REF_WEEK] + list(range(REF_WEEK + 1, max(weeks) + 1))))
    cache = {}
    for w in need:
        e, l = jr.load_week(w)
        cache[w] = (e.astype(np.float32), l.astype(np.int64))
    return cache


def _source_from_cache(cache, head_cap=HEAD_CAP, head_seed=HEAD_SEED):
    """Cap head_cap/app from the ref week -- identical to rc.prep_flat's source."""
    src_X, src_lab = cache[REF_WEEK]
    rng = np.random.default_rng(head_seed)
    Xb, yb = [], []
    for cc in np.unique(src_lab):
        ii = np.where(src_lab == cc)[0]
        ii = ii[rng.choice(len(ii), min(head_cap, len(ii)), replace=False)]
        Xb.append(src_X[ii])
        yb.append(np.full(len(ii), cc))
    return Xb, yb


def _random_buy(cache, u):
    """flat: BUDGET flows uniformly at random from week u (carries volume prior).
    Byte-identical seed/logic to rc.prep_flat."""
    e_u, l_u = cache[u]
    srng = np.random.default_rng(SEL_SEED * 100000 + u)
    return srng.choice(len(e_u), min(BUDGET, len(e_u)), replace=False)


# --------------------------------------------------------------------------- #
# ARM: flat (cached; reproduces rc.prep_flat byte-for-byte).
# --------------------------------------------------------------------------- #
def prep_flat_cached(cache, w):
    emb_e, lab_e = cache[w]
    Xb, yb = _source_from_cache(cache)
    for u in range(REF_WEEK + 1, w):
        buy = _random_buy(cache, u)
        e_u, l_u = cache[u]
        Xb.append(e_u[buy]); yb.append(l_u[buy])
    buy = _random_buy(cache, w)
    held = np.zeros(len(emb_e), bool); held[buy] = True
    Xb.append(emb_e[buy]); yb.append(lab_e[buy])
    Xb = np.vstack(Xb).astype(np.float64); yb = np.concatenate(yb)
    em = ~held
    return (w, Xb, yb, emb_e[em].astype(np.float64), lab_e[em], None)


# --------------------------------------------------------------------------- #
# ARM H6: flat_on_flagged_only -- same random buys, but KEEP only bought flows
# whose true label is FLAGGED at that buy-week (rest -> source cap only).  So the
# random sampling scheme is preserved; only the coverage set is restricted to the
# flagged apps (== the set targeted MEDIC pays for).
# --------------------------------------------------------------------------- #
def prep_flat_flagged_only(cache, panel, w):
    emb_e, lab_e = cache[w]
    Xb, yb = _source_from_cache(cache)
    for u in range(REF_WEEK + 1, w):
        buy = _random_buy(cache, u)
        e_u, l_u = cache[u]
        lab_buy = l_u[buy]
        keep = np.array([rc.is_flagged(panel, u, int(c)) for c in lab_buy], bool)
        if keep.any():
            Xb.append(e_u[buy][keep]); yb.append(lab_buy[keep])
    buy = _random_buy(cache, w)
    lab_buy = lab_e[buy]
    keep = np.array([rc.is_flagged(panel, w, int(c)) for c in lab_buy], bool)
    held = np.zeros(len(emb_e), bool)
    held[buy[keep]] = True          # only KEPT (flagged) buys are held out of eval
    if keep.any():
        Xb.append(emb_e[buy][keep]); yb.append(lab_buy[keep])
    Xb = np.vstack(Xb).astype(np.float64); yb = np.concatenate(yb)
    em = ~held
    return (w, Xb, yb, emb_e[em].astype(np.float64), lab_e[em], None)


# --------------------------------------------------------------------------- #
# ARM H7: targeted_plus_random_unflagged -- rc.prep_targeted PLUS a small random
# current-week buy of `extra` shots for each UNFLAGGED present app (held out of
# eval).  Prior-week unflagged buys ALSO accumulate (from the historical bank) so
# the stable set is lightly covered across the whole timeline, matching flat's
# accumulation.  extra sweeps {1,3,10}.
# --------------------------------------------------------------------------- #
def prep_targeted_plus_unflagged(cache, panel, bank_f, bank_idx, src_by_class,
                                 w, extra):
    # start from the exact MEDIC bank + held-out flagged eval split
    emb_e, lab_e, held, repairable, shots = rc.eval_split(panel, w, K, SEL_SEED)
    Xb, yb = rc._source_rows(src_by_class, bank_f, HEAD_CAP, SEL_SEED)
    flagged_weeks = panel['flagged_weeks']
    for cc in range(N_CLASSES):
        rows = []
        for u in flagged_weeks[cc]:
            if u >= w:
                break
            ii = bank_idx.get((u, cc))
            if ii is None or len(ii) == 0:
                continue
            r2 = np.random.RandomState((cc * 1000 + u) % (2 ** 31))
            rows.append(ii[r2.choice(len(ii), min(K, len(ii)), replace=False)])
        if rows:
            r = np.concatenate(rows)
            Xb.append(bank_f[r]); yb.append(np.full(len(r), cc))
    for c, sidx in shots.items():
        Xb.append(emb_e[sidx].astype(np.float32)); yb.append(np.full(len(sidx), c))

    # --- light coverage of UNFLAGGED present apps (the delta vs pure MEDIC) ---
    # prior weeks: accumulate `extra` bank shots for apps NOT flagged at that week
    for u in range(REF_WEEK + 1, w):
        e_u, l_u = cache[u]
        present = np.unique(l_u)
        for cc in present:
            if rc.is_flagged(panel, u, int(cc)):
                continue
            ii = bank_idx.get((u, int(cc)))
            if ii is None or len(ii) == 0:
                continue
            r2 = np.random.RandomState((int(cc) * 1000 + u + 900000) % (2 ** 31))
            r = ii[r2.choice(len(ii), min(extra, len(ii)), replace=False)]
            Xb.append(bank_f[r]); yb.append(np.full(len(r), cc))
    # current week: `extra` held-out shots for unflagged present apps
    rng = np.random.default_rng(SEL_SEED * 100000 + w + 900000)
    for cc in np.unique(lab_e):
        if rc.is_flagged(panel, w, int(cc)):
            continue
        ci = np.where((lab_e == cc) & ~held)[0]
        if len(ci) < 2:
            continue
        take = min(extra, len(ci) - 1)          # keep >=1 row in eval
        if take <= 0:
            continue
        sidx = ci[rng.choice(len(ci), take, replace=False)]
        held[sidx] = True
        Xb.append(emb_e[sidx].astype(np.float32)); yb.append(np.full(len(sidx), cc))

    Xb = np.vstack(Xb).astype(np.float64); yb = np.concatenate(yb)
    em = ~held
    return (w, Xb, yb, emb_e[em].astype(np.float64), lab_e[em], None)


# --------------------------------------------------------------------------- #
# targeted (rc.prep_targeted) -- MEDIC, panel flags, accumulating paid bank.
# --------------------------------------------------------------------------- #
def prep_targeted(panel, bank_f, bank_idx, src_by_class, w):
    return rc.prep_targeted(panel, w, bank_f, bank_idx, src_by_class)


# --------------------------------------------------------------------------- #
# FQ flagged/unflagged partition (H5).  An app is "flagged in FQ" if flagged at
# ANY FQ week (per rc.is_flagged); per-week we also compute the CURRENT-week
# flagged split.  We report both the union-over-FQ split (headline H5) and the
# per-week split, macro-F1 restricted to each subset, for flat and targeted.
# --------------------------------------------------------------------------- #
def fq_flag_sets(panel, fq_weeks):
    ever = set()
    for w in fq_weeks:
        for c in range(N_CLASSES):
            if rc.is_flagged(panel, w, c):
                ever.add(c)
    ever = sorted(ever)
    never = sorted(set(range(N_CLASSES)) - set(ever))
    return ever, never


# --------------------------------------------------------------------------- #
def run_prediction_arm(name, prep_payloads, n_jobs, head_max_iter):
    """prep_payloads: list of finalized payloads (built in MAIN).  Returns
    {w: (y_eval, pred)} and the FQ macro-F1 curve."""
    t0 = time.time()
    res = Parallel(n_jobs=n_jobs, backend='loky')(
        delayed(fit_predict)(p, head_max_iter) for p in prep_payloads)
    preds = {w: (yt, pr) for (w, yt, pr, _) in res}
    curve = {w: macro_f1_subset(yt, pr, ALL_CLASSES) for w, (yt, pr) in preds.items()}
    print(f'[{name}] {len(preds)}wk in {time.time()-t0:.0f}s', flush=True)
    return preds, curve


def fq(curve, weeks):
    v = [curve[w] for w in weeks if w >= FQ_START]
    return float(np.mean(v)) if v else float('nan')


def whole(curve, weeks):
    return float(np.mean([curve[w] for w in weeks]))


# --------------------------------------------------------------------------- #
# H8 poaching: normalized 180x180 row-stochastic confusion matrix pooled over FQ
# weeks, for a given {w: (y_eval, pred)} prediction dict.  Off-diagonal mass =
# fraction of eval rows misclassified (macro-agnostic, raw error mass).
# --------------------------------------------------------------------------- #
def confusion_fq(preds, fq_weeks):
    C = np.zeros((N_CLASSES, N_CLASSES), dtype=np.float64)
    for w in fq_weeks:
        if w not in preds:
            continue
        yt, pr = preds[w]
        np.add.at(C, (yt, pr), 1.0)
    total = C.sum()
    offdiag = (total - np.trace(C)) / total if total > 0 else float('nan')
    # row-normalized (per true-class confusion distribution)
    rowsum = C.sum(1, keepdims=True)
    Cn = np.divide(C, rowsum, out=np.zeros_like(C), where=rowsum > 0)
    return C, Cn, float(offdiag)


def deployed_predictions(fq_weeks):
    """Deployed (frozen argmax) predictions from the CE week-16 inference dir,
    restricted to the SAME 10% subsample eval rows as the repaired arms.  We
    reuse rc.eval_split's emb load only to get lab; the deployed pred is the
    argmax pred_labels from the inference npz aligned to the subsample.

    The repaired arms eval on jr.load_week(w) rows (the 10% embedding subsample).
    The deployed head's per-row prediction on those same rows is pred_labels from
    the inference dir subsetted identically.  jr.load_week returns the subsample
    embeddings+labels in the SAME order the inference npz was subsampled, so we
    reload pred_labels and take the same subsample slice via label alignment.
    Simpler + robust: recompute deployed argmax is not available (no logits on
    subsample), so we read pred_labels for ALL rows and match by the subsample
    index used in F.load_week_embeddings.  We instead take the deployed curve
    from the inference npz over the FULL week and DO NOT subsample -- deployed is
    a reference only for poaching structure, reported as its own confusion.
    """
    preds = {}
    for w in fq_weeks:
        d = np.load(os.path.join(INF_DIR, f'WEEK-2022-{w:02d}.npz'))
        yt = d['true_labels'].astype(np.int64)
        pr = d['pred_labels'].astype(np.int64)
        preds[w] = (yt, pr)
    return preds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--quick', action='store_true', help='2-week smoke: 42,48')
    ap.add_argument('--n_jobs', type=int, default=12)
    ap.add_argument('--head_max_iter', type=int, default=HEAD_MAX_ITER)
    ap.add_argument('--extra_sweep', default='1,3,10',
                    help='H7 extra labels/unflagged-app sweep')
    ap.add_argument('--out_json', default='results/critics/flat_decomposition.json')
    ap.add_argument('--out_md', default='results/critics/flat_decomposition.md')
    args = ap.parse_args()

    weeks = [42, 48] if args.quick else list(range(17, 53))
    extra_sweep = [int(x) for x in args.extra_sweep.split(',')]
    fq_weeks = [w for w in weeks if w >= FQ_START]

    print(f'[ctx] building context + cache (weeks {REF_WEEK}..{max(weeks)}) ...',
          flush=True)
    t0 = time.time()
    ctx = rc.build_context(quick=False)   # panel + bank + index over ALL fwd weeks
    panel = ctx['panel']; bank_f = ctx['bank_f']
    bank_idx = ctx['bank_idx']; src_by_class = ctx['src_by_class']
    cache = build_cache(weeks)
    print(f'[ctx] ready in {time.time()-t0:.0f}s; feat dim {cache[REF_WEEK][0].shape[1]}',
          flush=True)

    out = dict(config=dict(inference_dir=INF_DIR, reference_week=REF_WEEK,
                           K=K, budget=BUDGET, head_cap=HEAD_CAP,
                           sel_seed=SEL_SEED, head_seed=HEAD_SEED,
                           head_max_iter=args.head_max_iter, quick=args.quick,
                           extra_sweep=extra_sweep, fq_start=FQ_START,
                           protocol='P2 all-180 macroF1, CE wk16 vanilla subsample, '
                                    'buys excluded, fwd 17..52, FQ 41..52, cold LR head, '
                                    'source cap 150/app, K=10, BBSE panel flags'),
               arms={}, subset_split={}, poaching={}, hypotheses={})

    # ------------------------------------------------------------------ #
    # 1. GATE: flat (~0.727) and targeted (~0.670).
    # ------------------------------------------------------------------ #
    print('\n=== GATE: flat + targeted ===', flush=True)
    flat_payloads = [prep_flat_cached(cache, w) for w in weeks]
    flat_preds, flat_curve = run_prediction_arm('flat', flat_payloads,
                                                args.n_jobs, args.head_max_iter)
    tgt_payloads = [prep_targeted(panel, bank_f, bank_idx, src_by_class, w)
                    for w in weeks]
    tgt_preds, tgt_curve = run_prediction_arm('targeted', tgt_payloads,
                                              args.n_jobs, args.head_max_iter)

    flat_fq = fq(flat_curve, weeks); tgt_fq = fq(tgt_curve, weeks)
    out['arms']['flat'] = dict(fq=flat_fq, whole=whole(flat_curve, weeks),
                               per_week={str(w): flat_curve[w] for w in weeks})
    out['arms']['targeted'] = dict(fq=tgt_fq, whole=whole(tgt_curve, weeks),
                                   per_week={str(w): tgt_curve[w] for w in weeks})
    print(f'[gate] flat FQ={flat_fq:.4f} (anchor 0.727)  '
          f'targeted FQ={tgt_fq:.4f} (anchor 0.670)', flush=True)
    if not args.quick:
        rc.assert_anchor('flat', flat_fq, tol=0.015)
        rc.assert_anchor('medic_lr', tgt_fq, tol=0.015)
        out['gate_ok'] = True
    else:
        out['gate_ok'] = 'skipped (quick)'

    # ------------------------------------------------------------------ #
    # 2. H5 FLAGGED-vs-UNFLAGGED subset split.
    # ------------------------------------------------------------------ #
    print('\n=== H5: flagged-vs-unflagged subset split ===', flush=True)
    ever, never = fq_flag_sets(panel, fq_weeks)
    # union-over-FQ split (headline)
    def subset_fq(preds, subset):
        vals = [macro_f1_subset(*preds[w], subset) for w in fq_weeks if w in preds]
        return float(np.mean(vals)) if vals else float('nan')
    h5 = dict(
        n_ever_flagged=len(ever), n_never_flagged=len(never),
        flat_ever=subset_fq(flat_preds, ever),
        flat_never=subset_fq(flat_preds, never),
        targeted_ever=subset_fq(tgt_preds, ever),
        targeted_never=subset_fq(tgt_preds, never),
    )
    h5['delta_ever'] = h5['flat_ever'] - h5['targeted_ever']
    h5['delta_never'] = h5['flat_never'] - h5['targeted_never']
    # per-week current-flagged split too (finer localization)
    perweek_split = {}
    for w in fq_weeks:
        cur_flag = sorted(c for c in range(N_CLASSES) if rc.is_flagged(panel, w, c))
        cur_unfl = sorted(set(range(N_CLASSES)) - set(cur_flag))
        perweek_split[str(w)] = dict(
            n_flagged=len(cur_flag),
            flat_flagged=macro_f1_subset(*flat_preds[w], cur_flag),
            flat_unflagged=macro_f1_subset(*flat_preds[w], cur_unfl),
            targeted_flagged=macro_f1_subset(*tgt_preds[w], cur_flag),
            targeted_unflagged=macro_f1_subset(*tgt_preds[w], cur_unfl),
        )
    out['subset_split'] = dict(union_over_fq=h5, per_week=perweek_split,
                               ever_flagged_apps=ever)
    print(f'[H5] ever-flagged={len(ever)} never-flagged={len(never)} | '
          f'flat ever={h5["flat_ever"]:.4f}/never={h5["flat_never"]:.4f}  '
          f'tgt ever={h5["targeted_ever"]:.4f}/never={h5["targeted_never"]:.4f}',
          flush=True)

    # ------------------------------------------------------------------ #
    # 3. H6 flat_on_flagged_only.
    # ------------------------------------------------------------------ #
    print('\n=== H6: flat_on_flagged_only ===', flush=True)
    ffo_payloads = [prep_flat_flagged_only(cache, panel, w) for w in weeks]
    ffo_preds, ffo_curve = run_prediction_arm('flat_on_flagged_only',
                                              ffo_payloads, args.n_jobs,
                                              args.head_max_iter)
    ffo_fq = fq(ffo_curve, weeks)
    out['arms']['flat_on_flagged_only'] = dict(
        fq=ffo_fq, whole=whole(ffo_curve, weeks),
        per_week={str(w): ffo_curve[w] for w in weeks})
    print(f'[H6] flat_on_flagged_only FQ={ffo_fq:.4f}  '
          f'(flat {flat_fq:.4f}, targeted {tgt_fq:.4f})', flush=True)

    # ------------------------------------------------------------------ #
    # 4. H7 targeted_plus_random_unflagged (sweep extra budget).
    # ------------------------------------------------------------------ #
    print('\n=== H7: targeted_plus_random_unflagged ===', flush=True)
    for extra in extra_sweep:
        pl = [prep_targeted_plus_unflagged(cache, panel, bank_f, bank_idx,
                                           src_by_class, w, extra) for w in weeks]
        pr, cv = run_prediction_arm(f'targeted+unflagged_e{extra}', pl,
                                    args.n_jobs, args.head_max_iter)
        fqv = fq(cv, weeks)
        arm = f'targeted_plus_random_unflagged_e{extra}'
        out['arms'][arm] = dict(extra_per_app=extra, fq=fqv,
                                whole=whole(cv, weeks),
                                per_week={str(w): cv[w] for w in weeks})
        recov = ((fqv - tgt_fq) / (flat_fq - tgt_fq)) if flat_fq != tgt_fq else float('nan')
        out['arms'][arm]['gap_recovered_frac'] = recov
        print(f'[H7] extra={extra:2d}/unflagged-app  FQ={fqv:.4f}  '
              f'gap-recovered={recov*100:.0f}%', flush=True)

    # ------------------------------------------------------------------ #
    # 5. H8 poaching: confusion at FQ (deployed vs flat vs targeted).
    # ------------------------------------------------------------------ #
    print('\n=== H8: poaching / confusion at FQ ===', flush=True)
    _, flat_Cn, flat_off = confusion_fq(flat_preds, fq_weeks)
    _, tgt_Cn, tgt_off = confusion_fq(tgt_preds, fq_weeks)
    C_flat_raw, _, _ = confusion_fq(flat_preds, fq_weeks)
    C_tgt_raw, _, _ = confusion_fq(tgt_preds, fq_weeks)
    dep_preds = deployed_predictions(fq_weeks)
    _, _, dep_off = confusion_fq(dep_preds, fq_weeks)

    # top-10 pairs (i!=j) where TARGETING confuses MORE than flat (raw count diff)
    diff = C_tgt_raw - C_flat_raw
    np.fill_diagonal(diff, 0.0)
    flat_diff = diff.ravel()
    top = np.argsort(flat_diff)[::-1][:10]
    top_pairs = []
    for idx in top:
        i, j = divmod(int(idx), N_CLASSES)
        top_pairs.append(dict(true_app=i, pred_app=j,
                              targeted_count=float(C_tgt_raw[i, j]),
                              flat_count=float(C_flat_raw[i, j]),
                              excess=float(C_tgt_raw[i, j] - C_flat_raw[i, j])))
    out['poaching'] = dict(
        offdiag_mass=dict(deployed=dep_off, flat=flat_off, targeted=tgt_off),
        note='deployed offdiag is over the FULL week (no subsample) -- structural '
             'reference only; flat/targeted are over the identical 10% subsample.',
        top10_targeting_excess_pairs=top_pairs)
    print(f'[H8] offdiag mass  deployed(full)={dep_off:.4f}  '
          f'flat={flat_off:.4f}  targeted={tgt_off:.4f}', flush=True)

    # ------------------------------------------------------------------ #
    # verdicts
    # ------------------------------------------------------------------ #
    gap = flat_fq - tgt_fq
    # H5: edge in unflagged?
    d_never = h5['delta_never']; d_ever = h5['delta_ever']
    h5_verdict = ('SUPPORTED' if d_never > 0 and d_never >= 1.3 * max(d_ever, 1e-9)
                  else 'PARTIAL' if d_never > 0 else 'DEBUNKED')
    # H6: collapses to targeted?
    h6_collapse = abs(ffo_fq - tgt_fq) < 0.5 * abs(gap)
    h6_verdict = 'SUPPORTED' if h6_collapse else 'DEBUNKED'
    # H7: cheap coverage recovers most of the gap?
    best_recov = max(out['arms'][f'targeted_plus_random_unflagged_e{e}']
                     ['gap_recovered_frac'] for e in extra_sweep)
    h7_verdict = ('SUPPORTED' if best_recov >= 0.6 else
                  'PARTIAL' if best_recov >= 0.3 else 'DEBUNKED')
    # H8: targeting has more off-diag confusion than flat?
    h8_verdict = ('SUPPORTED' if tgt_off > flat_off + 1e-6 else
                  'DEBUNKED' if tgt_off < flat_off - 1e-6 else 'PARTIAL')
    out['hypotheses'] = dict(
        gap_flat_minus_targeted=gap,
        H5_coverage_of_unflagged=dict(verdict=h5_verdict,
            delta_never=d_never, delta_ever=d_ever),
        H6_coverage_not_sampling=dict(verdict=h6_verdict,
            flat_on_flagged_only_fq=ffo_fq, targeted_fq=tgt_fq, flat_fq=flat_fq),
        H7_cheap_coverage_recovers=dict(verdict=h7_verdict,
            best_gap_recovered_frac=best_recov),
        H8_poaching=dict(verdict=h8_verdict,
            targeted_offdiag=tgt_off, flat_offdiag=flat_off))

    op = ROOT / args.out_json
    op.parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(op, 'w'), indent=2)
    print(f'\n[json] -> {args.out_json}', flush=True)

    write_md(out, ROOT / args.out_md, args.quick)
    print(f'[md]   -> {args.out_md}', flush=True)

    print('\n==== SUMMARY (FQ 41-52 all-180 macro-F1) ====')
    print(f'  flat                          {flat_fq:.4f}')
    print(f'  targeted (MEDIC)              {tgt_fq:.4f}   gap {gap:+.4f}')
    print(f'  flat_on_flagged_only          {ffo_fq:.4f}   [H6 {h6_verdict}]')
    for e in extra_sweep:
        a = out['arms'][f'targeted_plus_random_unflagged_e{e}']
        print(f'  targeted+unflagged e={e:<2d}        {a["fq"]:.4f}   '
              f'recov {a["gap_recovered_frac"]*100:.0f}%')
    print(f'  H5 {h5_verdict} | H6 {h6_verdict} | H7 {h7_verdict} | H8 {h8_verdict}')


def write_md(out, path, quick):
    h = out['hypotheses']; a = out['arms']; s = out['subset_split']['union_over_fq']
    p = out['poaching']
    gap = h['gap_flat_minus_targeted']
    lines = []
    lines.append('# Flat-vs-Targeted decomposition (P2, FQ 41-52, all-180 macro-F1)')
    lines.append('')
    if quick:
        lines.append('> **QUICK smoke run (weeks 42,48 only)** -- anchors NOT gated. '
                     'Numbers are directional, not final.')
        lines.append('')
    lines.append(f'flat FQ = **{a["flat"]["fq"]:.4f}** (anchor 0.727), '
                 f'targeted FQ = **{a["targeted"]["fq"]:.4f}** (anchor 0.670), '
                 f'gap = **{gap:+.4f}**.')
    lines.append('')
    lines.append('## H5 coverage-of-unflagged apps')
    lines.append(f'- ever-flagged apps (FQ): {s["n_ever_flagged"]}, '
                 f'never-flagged: {s["n_never_flagged"]}')
    lines.append(f'- flat: ever={s["flat_ever"]:.4f}, never={s["flat_never"]:.4f}')
    lines.append(f'- targeted: ever={s["targeted_ever"]:.4f}, never={s["targeted_never"]:.4f}')
    lines.append(f'- **flat edge on never-flagged = {s["delta_never"]:+.4f}**, '
                 f'on ever-flagged = {s["delta_ever"]:+.4f}')
    lines.append(f'- verdict: **{h["H5_coverage_of_unflagged"]["verdict"]}** '
                 '(flat\'s edge lives in the apps the detector never flags '
                 'iff delta_never dominates).')
    lines.append('')
    lines.append('## H6 coverage-not-sampling (flat_on_flagged_only)')
    lines.append(f'- flat_on_flagged_only FQ = {a["flat_on_flagged_only"]["fq"]:.4f} '
                 f'(flat {a["flat"]["fq"]:.4f}, targeted {a["targeted"]["fq"]:.4f})')
    lines.append(f'- verdict: **{h["H6_coverage_not_sampling"]["verdict"]}** '
                 '(if it collapses toward targeted, flat\'s win is coverage of the '
                 'UNFLAGGED set, not the random-sampling scheme).')
    lines.append('')
    lines.append('## H7 cheap-coverage-recovers (targeted + random unflagged)')
    for e in out['config']['extra_sweep']:
        arm = a[f'targeted_plus_random_unflagged_e{e}']
        lines.append(f'- extra={e}/unflagged-app: FQ={arm["fq"]:.4f}, '
                     f'gap-recovered={arm["gap_recovered_frac"]*100:.0f}%')
    lines.append(f'- verdict: **{h["H7_cheap_coverage_recovers"]["verdict"]}** '
                 f'(best gap-recovered {h["H7_cheap_coverage_recovers"]["best_gap_recovered_frac"]*100:.0f}%).')
    lines.append('')
    lines.append('## H8 poaching (off-diagonal confusion at FQ)')
    od = p['offdiag_mass']
    lines.append(f'- off-diag error mass: deployed(full)={od["deployed"]:.4f}, '
                 f'flat={od["flat"]:.4f}, targeted={od["targeted"]:.4f}')
    lines.append(f'- verdict: **{h["H8_poaching"]["verdict"]}** '
                 '(SUPPORTED iff targeting leaves MORE off-diagonal mass than flat).')
    lines.append('- top pairs where targeting confuses more than flat '
                 '(true -> pred, excess count):')
    for pr in p['top10_targeting_excess_pairs'][:10]:
        lines.append(f'    - {pr["true_app"]} -> {pr["pred_app"]}: '
                     f'+{pr["excess"]:.0f} (tgt {pr["targeted_count"]:.0f} '
                     f'vs flat {pr["flat_count"]:.0f})')
    lines.append('')
    path.write_text('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
