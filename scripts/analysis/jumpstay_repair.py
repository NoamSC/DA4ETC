#!/usr/bin/env python
"""
jumpstay_repair -- do classes jump-and-STAY (so forgetting is free) and does light
periodic refresh of non-jumped apps help?  Three NEW arms on the canonical P2
maintenance protocol, built entirely on repair_core primitives.
====================================================================================

PROTOCOL (P2, identical to bank_management_repair / repair_core):
  all-180 macro-F1 (absent app -> 0), week-16 vanilla embedding 10% subsample,
  buyer purchases excluded from eval, forward weeks 17..52, FQ = weeks 41..52,
  cold per-week LR head refit, source cap 150/app from REF_WEEK=16, K=10 paid
  shots per (previously-flagged app, week), current-week flagged shots held out.

WHAT CHANGES vs bank_management_repair:
  the FLAG schedule and the bank freshness rule.  Two of the three arms here use
  ORACLE degradation flags (ground-truth per-week deployed-F1 drop), not the BBSE
  monitor PANEL flags, so we can measure the ceiling behaviour of forgetting and
  periodic refresh independent of detector recall.

ORACLE degradation ground-truth (verbatim, the SAME definition used across the
codebase -- error_decomposition_by_group.build_ground_truth / oracle_ceiling_dar):
  degraded(app c, week w) iff present & (f1_ref[c] - f1_true[w,c] > DELTA_DEG=0.15),
  present iff Ntrue[w,c] >= N_MIN=30 & isfinite(f1_ref[c]) & f1_ref[c] > 0.
  f1_ref / f1_true are the FULL-WINDOW deployed-head (pred_labels) per-class F1 on
  the CE week-16 inference dir (embedder-independent of the subsample eval rows).

ARMS
  oracle_windowed  (ARM 66): ORACLE detection + WINDOWED/forgetting paid bank.
                   Non-degraded apps -> source cap 150 (frozen ref-16 labels).
                   Degraded apps -> K=10 fresh shots from oracle-flagged weeks
                   u < w, RETAINING ONLY weeks with w-W <= u (drop older). Sweep
                   W in {5,10,20}. Compare to accumulating oracle R3=0.7019.
                   If windowed ~ accumulating -> classes jump-and-STAY, forgetting
                   is free; if it drops -> drift recurs and old labels still pay.
  exp2_accumulate  (ARM 67): hybrid freshness, ACCUMULATING.  Non-degraded apps ->
                   frozen source cap (== targeted_refresh non-degraded side).
                   Detected apps -> K=10 shots from ALL prior oracle-flagged weeks,
                   ACCUMULATED (the non-accumulating most-recent-week version already
                   ran = 0.6567 in bank_management_repair). Closes that caveat.
  quarterly_refresh(ARM 68): exp2_accumulate for detected apps (event-driven fresh,
                   accumulating) PLUS a light periodic refresh for NON-jumped apps:
                   every 13 weeks (a quarter) buy K=10 CURRENT-week labels for apps
                   NOT currently oracle-flagged, ACCUMULATED across quarters.

Oracle-flagged apps whose current week is w have K held-out shots (rc.eval_split-
style) added fresh so their most-recent regime is represented -- but here the flag
set is the ORACLE set, so eval rows are held out per oracle-flagged app.

OUTPUT: results/critics/jumpstay_repair.json  (per-arm FQ + whole + per-week arrays)

RUN (CPU-only via slurm cpu-killable, NO gpu gres)
  python scripts/analysis/jumpstay_repair.py            # full
  python scripts/analysis/jumpstay_repair.py --quick    # 2-week smoke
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
INF_DIR = os.environ.get('REPAIR_INF_DIR', str(ROOT / _DEFAULT_DIR))
os.environ.setdefault('REPAIR_INF_DIR', INF_DIR)
os.environ.setdefault('JR_REF_WEEK', '16')
INF_DIR = os.environ['REPAIR_INF_DIR']

import joint_repair_allflagged as jr             # noqa: E402
import repair_core as rc                          # noqa: E402
from joblib import Parallel, delayed             # noqa: E402

REF_WEEK = rc.REF_WEEK          # 16
FQ_START = rc.FQ_START          # 41
N_CLASSES = rc.N_CLASSES        # 180
K = rc.K                        # 10
HEAD_CAP = rc.HEAD_CAP          # 150

# oracle degradation constants (verbatim, error_decomposition_by_group / oracle_ceiling_dar)
DELTA_DEG = 0.15
N_MIN = 30
QUARTER = 13                    # weeks between light periodic refreshes (ARM 68)

# R3 accumulating oracle anchor (our-detection + oracle-repair uses a DIFFERENT
# protocol -- 50/50 split -- so it is a REFERENCE only, not an rc anchor to assert).
R3_ACCUM_ORACLE = 0.7019


# --------------------------------------------------------------------------- #
# ORACLE degradation ground-truth: per-week set of degraded apps, from the
# FULL-WINDOW deployed-head predictions on the CE inference dir.
# --------------------------------------------------------------------------- #
def _per_class_f1_full(true, pred):
    f1 = np.full(N_CLASSES, np.nan)
    for c in range(N_CLASSES):
        tm, pm = true == c, pred == c
        if tm.sum() == 0:
            continue
        tp = int(np.sum(tm & pm)); fp = int(np.sum(~tm & pm)); fn = int(np.sum(tm & ~pm))
        d = 2 * tp + fp + fn
        f1[c] = 2 * tp / d if d > 0 else 0.0
    return f1


def build_oracle_flags(fwd_weeks):
    """Returns {c: sorted[oracle-flagged forward weeks]} and per_week {w: set(apps)}."""
    dref = np.load(os.path.join(INF_DIR, f'WEEK-2022-{REF_WEEK:02d}.npz'))
    f1_ref = _per_class_f1_full(dref['true_labels'].astype(np.int64),
                                dref['pred_labels'].astype(np.int64))
    per_week = {}
    for w in fwd_weeks:
        d = np.load(os.path.join(INF_DIR, f'WEEK-2022-{w:02d}.npz'))
        true = d['true_labels'].astype(np.int64)
        pred = d['pred_labels'].astype(np.int64)
        f1t = _per_class_f1_full(true, pred)
        ntrue = np.bincount(true, minlength=N_CLASSES)
        present = (ntrue >= N_MIN) & np.isfinite(f1_ref) & (f1_ref > 0)
        drop = f1_ref - f1t
        deg = present & (drop > DELTA_DEG)
        per_week[w] = set(int(c) for c in np.where(deg)[0])
    flagged_weeks = {c: sorted(w for w in fwd_weeks if c in per_week[w])
                     for c in range(N_CLASSES)}
    return flagged_weeks, per_week


# --------------------------------------------------------------------------- #
# eval_split against an ARBITRARY flag set (rc.eval_split hardcodes panel flags).
# We hold out K current-week shots for each currently-flagged repairable app so
# the flagged app's current regime is represented and eval never sees those rows.
# --------------------------------------------------------------------------- #
def oracle_eval_split(w, flagged_now, K=K, seed=rc.SEL_SEED):
    emb_e, lab_e = jr.load_week(w)
    rng = np.random.default_rng(seed)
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


def _paid_shots(bank_idx, bank_f, cc, u, K=K):
    """K paid shots for oracle-flagged (app cc, week u) from the historical bank,
    deterministic per (cc,u) -- byte-identical selection to rc.prep_targeted."""
    ii = bank_idx.get((u, cc))
    if ii is None or len(ii) == 0:
        return None
    r2 = np.random.RandomState((cc * 1000 + u) % (2 ** 31))
    return bank_f[ii[r2.choice(len(ii), min(K, len(ii)), replace=False)]]


# --------------------------------------------------------------------------- #
# ARM 66: oracle_windowed -- oracle flags + windowed/forgetting paid bank.
# --------------------------------------------------------------------------- #
def prep_oracle_windowed(w, oflags, per_week, bank_f, bank_idx, src_by_class,
                         K, head_cap, seed, win):
    flagged_now = per_week.get(w, set())
    emb_e, lab_e, held, repairable, shots = oracle_eval_split(w, flagged_now, K, seed)
    Xb, yb = rc._source_rows(src_by_class, bank_f, head_cap, seed)
    lo = w - win
    for cc in range(N_CLASSES):
        rows = []
        for u in oflags[cc]:
            if u >= w:
                break
            if u < lo:                       # older than window -> forget
                continue
            ps = _paid_shots(bank_idx, bank_f, cc, u, K)
            if ps is not None:
                rows.append(ps)
        if rows:
            r = np.vstack(rows)
            Xb.append(r); yb.append(np.full(len(r), cc))
    for c, sidx in shots.items():
        Xb.append(emb_e[sidx].astype(np.float32)); yb.append(np.full(len(sidx), c))
    return rc._finalize(w, Xb, yb, emb_e, lab_e, held, len(repairable))


# --------------------------------------------------------------------------- #
# ARM 67: exp2_accumulate -- oracle flags + ACCUMULATE all prior flagged weeks.
# --------------------------------------------------------------------------- #
def prep_exp2_accumulate(w, oflags, per_week, bank_f, bank_idx, src_by_class,
                         K, head_cap, seed):
    flagged_now = per_week.get(w, set())
    emb_e, lab_e, held, repairable, shots = oracle_eval_split(w, flagged_now, K, seed)
    Xb, yb = rc._source_rows(src_by_class, bank_f, head_cap, seed)
    for cc in range(N_CLASSES):
        rows = []
        for u in oflags[cc]:
            if u >= w:
                break
            ps = _paid_shots(bank_idx, bank_f, cc, u, K)
            if ps is not None:
                rows.append(ps)
        if rows:
            r = np.vstack(rows)
            Xb.append(r); yb.append(np.full(len(r), cc))
    for c, sidx in shots.items():
        Xb.append(emb_e[sidx].astype(np.float32)); yb.append(np.full(len(sidx), c))
    return rc._finalize(w, Xb, yb, emb_e, lab_e, held, len(repairable))


# --------------------------------------------------------------------------- #
# ARM 68: quarterly_refresh -- exp2_accumulate + light periodic refresh of
# NON-jumped apps (K fresh current-week labels once every QUARTER weeks).
# The quarterly buys ACCUMULATE across quarters. Refresh weeks are the fixed
# grid REF_WEEK+QUARTER, +2*QUARTER, ... (weeks 29, 42, ... for REF_WEEK=16).
# Refreshed rows are held out of eval so a refresh never leaks into scoring.
# --------------------------------------------------------------------------- #
def _quarter_weeks_upto(w):
    """Fixed refresh grid: multiples of QUARTER after REF_WEEK, strictly < w for
    prior buys and == w for the current-week refresh."""
    return [u for u in range(REF_WEEK + QUARTER, 53, QUARTER) if u <= w]


def prep_quarterly_refresh(w, oflags, per_week, bank_f, bank_idx, src_by_class,
                           K, head_cap, seed):
    flagged_now = per_week.get(w, set())
    emb_e, lab_e, held, repairable, shots = oracle_eval_split(w, flagged_now, K, seed)
    Xb, yb = rc._source_rows(src_by_class, bank_f, head_cap, seed)
    # (a) accumulating oracle-flagged paid shots (== exp2_accumulate)
    for cc in range(N_CLASSES):
        rows = []
        for u in oflags[cc]:
            if u >= w:
                break
            ps = _paid_shots(bank_idx, bank_f, cc, u, K)
            if ps is not None:
                rows.append(ps)
        if rows:
            r = np.vstack(rows)
            Xb.append(r); yb.append(np.full(len(r), cc))
    for c, sidx in shots.items():
        Xb.append(emb_e[sidx].astype(np.float32)); yb.append(np.full(len(sidx), c))
    # (b) light periodic refresh of NON-jumped apps on the quarter grid.
    #     For each prior quarter week u < w: buy K fresh shots for apps NOT
    #     oracle-flagged at u (from the bank). For the current week if it is a
    #     quarter week: buy K held-out current-week shots for non-flagged apps.
    for u in _quarter_weeks_upto(w):
        deg_u = per_week.get(u, set())
        if u < w:
            for cc in range(N_CLASSES):
                if cc in deg_u:
                    continue
                # deterministic quarterly selection, disjoint seed space from
                # the (cc*1000+u) event-driven paid shots.
                ii = bank_idx.get((u, cc))
                if ii is None or len(ii) == 0:
                    continue
                r2 = np.random.RandomState((cc * 1000 + u + 700000) % (2 ** 31))
                r = ii[r2.choice(len(ii), min(K, len(ii)), replace=False)]
                Xb.append(bank_f[r]); yb.append(np.full(len(r), cc))
        else:  # u == w: current-week refresh, held out of eval
            rng = np.random.default_rng(seed * 100000 + w + 700000)
            for cc in range(N_CLASSES):
                if cc in deg_u:
                    continue
                ci = np.where((lab_e == cc) & ~held)[0]
                if len(ci) < 5:
                    continue
                kc = min(K, len(ci) - 2)
                sidx = ci[rng.choice(len(ci), kc, replace=False)]
                held[sidx] = True
                Xb.append(emb_e[sidx].astype(np.float32)); yb.append(np.full(len(sidx), cc))
    return rc._finalize(w, Xb, yb, emb_e, lab_e, held, len(repairable))


# --------------------------------------------------------------------------- #
# sanity arm: reproduce rc.prep_targeted (== MEDIC, panel flags) to assert anchor.
# --------------------------------------------------------------------------- #
def run_sanity(weeks, ctx, n_jobs, head_max_iter):
    panel = ctx['panel']; bank_f = ctx['bank_f']
    payloads = [rc.prep_targeted(panel, w, bank_f, ctx['bank_idx'],
                                 ctx['src_by_class']) for w in weeks]
    res = Parallel(n_jobs=n_jobs, backend='loky')(
        delayed(rc.fit_eval_lr)(p, head_max_iter) for p in payloads)
    return {w: v for w, v, _ in res}


# --------------------------------------------------------------------------- #
def run_arm(arm, weeks, ctx, args):
    bank_f = ctx['bank_f']; bank_idx = ctx['bank_idx']
    src_by_class = ctx['src_by_class']
    oflags = ctx['oflags']; per_week = ctx['oracle_per_week']
    K, cap, seed = args.K, args.head_cap, args.sel_seed
    t0 = time.time()

    if arm.startswith('oracle_windowed_w'):
        win = int(arm.rsplit('_w', 1)[1])
        payloads = [prep_oracle_windowed(w, oflags, per_week, bank_f, bank_idx,
                                         src_by_class, K, cap, seed, win) for w in weeks]
    elif arm == 'exp2_accumulate':
        payloads = [prep_exp2_accumulate(w, oflags, per_week, bank_f, bank_idx,
                                         src_by_class, K, cap, seed) for w in weeks]
    elif arm == 'quarterly_refresh':
        payloads = [prep_quarterly_refresh(w, oflags, per_week, bank_f, bank_idx,
                                           src_by_class, K, cap, seed) for w in weeks]
    else:
        raise ValueError(arm)

    n_rep = {p[0]: p[5] for p in payloads}
    res = Parallel(n_jobs=args.n_jobs, backend='loky')(
        delayed(rc.fit_eval_lr)(p, args.head_max_iter) for p in payloads)
    curve = {w: v for w, v, _ in res}
    print(f'[{arm}] done {len(weeks)} wk in {time.time()-t0:.0f}s  '
          f'FQ={np.mean([curve[w] for w in weeks if w>=FQ_START]):.4f}', flush=True)
    return curve, n_rep


ARMS = ['oracle_windowed_w5', 'oracle_windowed_w10', 'oracle_windowed_w20',
        'exp2_accumulate', 'quarterly_refresh']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--arm', default='all', help="'all' or comma-list of: " + ','.join(ARMS))
    ap.add_argument('--quick', action='store_true', help='2-week smoke: weeks 42,48')
    ap.add_argument('--K', type=int, default=10)
    ap.add_argument('--head_cap', type=int, default=150)
    ap.add_argument('--sel_seed', type=int, default=42)
    ap.add_argument('--head_max_iter', type=int, default=200)
    ap.add_argument('--n_jobs', type=int, default=12)
    ap.add_argument('--no_sanity', action='store_true')
    ap.add_argument('--out_json', default='results/critics/jumpstay_repair.json')
    args = ap.parse_args()

    weeks = [42, 48] if args.quick else list(range(17, 53))
    arms = ARMS if args.arm == 'all' else [a.strip() for a in args.arm.split(',')]
    for a in arms:
        assert a in ARMS, f'unknown arm {a}'

    print('[ctx] assembling bank + oracle flags ...', flush=True)
    ctx = rc.build_context(quick=False)
    # bank/index over ALL forward weeks so paid shots exist regardless of eval weeks.
    fwd_all = ctx['panel']['fwd_all']
    oflags, oracle_per_week = build_oracle_flags(fwd_all)
    ctx['oflags'] = oflags
    ctx['oracle_per_week'] = oracle_per_week
    n_deg = sorted({c for s in oracle_per_week.values() for c in s})
    print(f"[oracle] {len(n_deg)} distinct degraded apps over the year; "
          f"per-week counts e.g. "
          f"{ {w: len(oracle_per_week[w]) for w in list(fwd_all)[:4]} }", flush=True)

    def fq(cur):
        v = [cur[w] for w in weeks if w >= FQ_START]
        return float(np.mean(v)) if v else float('nan')

    def whole(cur):
        return float(np.mean([cur[w] for w in weeks]))

    out_path = ROOT / args.out_json
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out = dict(config=dict(inference_dir=INF_DIR, reference_week=REF_WEEK,
                           K=args.K, head_cap=args.head_cap, sel_seed=args.sel_seed,
                           head_max_iter=args.head_max_iter, quick=args.quick,
                           quarter=QUARTER, delta_deg=DELTA_DEG, n_min=N_MIN,
                           r3_accum_oracle_reference=R3_ACCUM_ORACLE,
                           protocol='p2 all-180 macro-F1, week16 subsample, buys '
                                    'excluded, fwd 17..52, FQ 41..52, cold LR head, '
                                    'source cap 150/app, K=10, ORACLE degradation '
                                    'flags (f1_ref-f1_true>0.15, Ntrue>=30)'),
               per_week={}, n_repairable={}, summary={})

    # ---- sanity: reproduce MEDIC anchor before trusting new arms ----
    if not args.no_sanity and not args.quick:
        print('\n=== SANITY: reproduce rc.prep_targeted (MEDIC, panel flags) ===', flush=True)
        sc = run_sanity(weeks, ctx, args.n_jobs, args.head_max_iter)
        sfq = fq(sc)
        print(f'[sanity] MEDIC FQ = {sfq:.4f} (anchor medic_lr {rc.ANCHORS["medic_lr"]:.3f})', flush=True)
        rc.assert_anchor('medic_lr', sfq)
        out['sanity_medic_lr_fq'] = sfq

    for arm in arms:
        print(f'\n=== ARM {arm} ===', flush=True)
        curve, n_rep = run_arm(arm, weeks, ctx, args)
        out['per_week'][arm] = {str(w): curve[w] for w in weeks}
        out['n_repairable'][arm] = {str(w): n_rep[w] for w in weeks}
        out['summary'][arm] = dict(final_quarter=fq(curve), whole=whole(curve))
        json.dump(out, open(out_path, 'w'), indent=2)
        print(f'[json] -> {args.out_json} (arm {arm} saved)', flush=True)

    print('\n==== FQ (41-52) macro-F1 ====')
    print(f'  {"accum_oracle_R3 (ref)":26s} {R3_ACCUM_ORACLE:.4f}')
    for arm in ARMS:
        if arm in out['summary']:
            s = out['summary'][arm]
            print(f"  {arm:26s} FQ {s['final_quarter']:.4f}  whole {s['whole']:.4f}")


if __name__ == '__main__':
    main()
