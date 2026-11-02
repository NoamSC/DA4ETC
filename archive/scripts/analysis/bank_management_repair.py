#!/usr/bin/env python
"""
Bank-management repair: does FORGETTING (non-accumulating / windowed banks) close
the gap to flat, and does windowing help the Maha CENTROID more than the LR head?
====================================================================================

HYPOTHESIS
  Flat beats MEDIC/prototype because flat FORGETS: it refreshes labels so a later
  drift erases stale ones, whereas MEDIC/prototype ACCUMULATE a bank mixing pre- and
  post-drift regimes -- especially bad for a centroid/Mahalanobis head, whose mean
  gets smeared across regimes. Two bank-mechanism experiments test this.

PROTOCOL (P2, matched to scripts/analysis/arcface_maintenance.py)
  - all-180 macro-F1 (absent app -> 0), week-16 vanilla-embedding 10% subsample,
    buyer purchases excluded, forward weeks 17..52, FQ = weeks 41..52.
  - Cold per-week head refit (independent across weeks, joblib-parallel).
  - Source cap 150/app; K=10 paid shots per previously-flagged (class,week);
    current-week flagged shots held out from eval.
  - BBSE monitor PANEL flag schedule (figs/isolation_w16/isolation_scores_cache.npz);
    identical to what MEDIC uses. (flags_v5_week16.npz disagrees ~20% and does NOT
    reproduce anchors -- do NOT use it.)
  - Embedder = CE week-16 vanilla (REPAIR_INF_DIR default below). The Maha arms use
    the SAME embeddings; only bank assembly + head form change across arms.

ANCHORS (references printed in the table, not recomputed)
  CE untouched 0.573 | CE+MEDIC (LR accumulate) 0.670 | CE flat 0.727 |
  ArcFace+Maha (accumulate) 0.672.

ARMS (select with --arm; JSON is written incrementally so a timeout keeps
finished arms)
  flat                 : LR head, BUDGET random buys/week (accumulate). ~ CE flat 0.727.
  medic_lr_accumulate  : LR head, accumulating paid bank (source + all prior flagged
                         (class,week) shots). == MEDIC. ~ 0.670.
  targeted_refresh_lr  : EXP 1. LR head. Source for ALL apps (cap 150 = "old labels
                         for non-degraded") + fresh CURRENT-week bought labels ONLY
                         for FLAGGED apps, NON-ACCUMULATING: a flagged app's fresh
                         labels REPLACE its prior fresh labels (most-recent-week only).
  windowed_lr          : EXP 2. LR head. Per-app drift-triggered 5-week window:
                         first flag at w0 -> collect fresh weeks w0..w0+4 then FREEZE;
                         a NEW flag at w2>w0+4 CLEARS the app's prior window and starts
                         a fresh w2..w2+4. Bank = source + per-app most-recent window.
  medic_maha_accumulate: Maha (tied-cov Gaussian) head, accumulating paid bank. The
                         centroid counterpart of MEDIC. ~ 0.672.
  windowed_maha        : EXP 2 for the centroid: same drift-triggered 5-week window,
                         Maha head. Prediction of the smeared-mean hypothesis: windowing
                         should help the centroid MORE than the LR head.
  rolling5_maha        : CONTROL. Maha head, rolling window of the last 5 weeks of
                         fresh labels (forget >5wk-old, NO drift trigger) -- separates
                         "windowing" from "drift-triggered reset".

OUTPUTS
  results/critics/bank_management_repair.{json,md}
  figs/critics/fig_bank_management_repair.png

RUN (CPU-only via slurm cpu-killable, NO gpu gres)
  python scripts/analysis/bank_management_repair.py --arm all
  python scripts/analysis/bank_management_repair.py --arm windowed_maha
  python scripts/analysis/bank_management_repair.py --quick   # 4-week smoke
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

# CE week-16 vanilla embedder (the canonical MEDIC/flat backbone). Anchors are
# defined on this embedder.
_DEFAULT_DIR = 'results/inference_auditfix/week_16_vanilla_bs64'
INF_DIR = os.environ.get('REPAIR_INF_DIR', str(ROOT / _DEFAULT_DIR))
os.environ.setdefault('REPAIR_INF_DIR', INF_DIR)
os.environ.setdefault('JR_REF_WEEK', '16')
INF_DIR = os.environ['REPAIR_INF_DIR']

import joint_repair_allflagged as jr             # noqa: E402
import repair_core as rc                          # noqa: E402  (shared primitives)
from joblib import Parallel, delayed             # noqa: E402

REF_WEEK = rc.REF_WEEK          # 16
FQ_START = rc.FQ_START
N_CLASSES = rc.N_CLASSES

# reference anchors printed in the table (rc.ANCHORS is the single source of truth)
ANCHORS = {
    'flat':                  ('CE flat',                    rc.ANCHORS['flat']),
    'medic_lr_accumulate':   ('CE MEDIC (LR accumulate)',   rc.ANCHORS['medic_lr']),
    'targeted_refresh_lr':   ('CE flat',                    rc.ANCHORS['flat']),
    'windowed_lr':           ('CE MEDIC (LR accumulate)',   rc.ANCHORS['medic_lr']),
    'medic_maha_accumulate': ('CE Maha accumulate',         rc.ANCHORS['arcface_maha_fq']),
    'windowed_maha':         ('CE Maha accumulate',         rc.ANCHORS['arcface_maha_fq']),
    'rolling5_maha':         ('CE Maha accumulate',         rc.ANCHORS['arcface_maha_fq']),
}
ARMS = list(ANCHORS.keys())

# which head each arm uses -> stamped into the JSON so a stale/mismatched arm
# value can never be silently kept across --arm runs (BUG 1 hardening).
# NOTE: use '_maha' IN the name, not endswith('_maha') -- the arm
# 'medic_maha_accumulate' does NOT end in '_maha', and the old
# `arm.endswith('_maha')` dispatch therefore silently ran the LR head on it,
# producing the byte-identical medic_lr / medic_maha contamination the audit
# found (BUG 1 root cause).
def _arm_head(arm):
    return 'maha' if '_maha' in arm else 'lr'


ARM_HEAD = {a: _arm_head(a) for a in ARMS}


# --------------------------------------------------------------------------- #
# Heads + eval-split + source-rows + finalize live in repair_core (rc) and are
# called directly. Only the three experiment-specific prep_* (targeted_refresh /
# windowed / rolling5) live here; they build on rc.eval_split / rc._source_rows /
# rc._finalize so the eval rows + source composition are byte-identical to
# MEDIC-accumulate (== rc.prep_targeted).
# --------------------------------------------------------------------------- #
def prep_targeted_refresh(w, panel, bank_f, bank_idx, src_by_class,
                          K, head_cap, seed):
    """EXP 1. Source for ALL apps + fresh CURRENT-week bought labels ONLY for
    FLAGGED apps, NON-ACCUMULATING: only the MOST-RECENT week's fresh labels per
    flagged app. 'Current week' for app c = the latest flagged week u < w (its
    paid shots for that week come from the bank; if c is flagged at w itself, we
    use the current-week held shots). No older fresh rows are kept."""
    flagged_weeks = panel['flagged_weeks']
    emb_e, lab_e, held, repairable, shots = rc.eval_split(panel, w, K, seed)
    Xb, yb = rc._source_rows(src_by_class, bank_f, head_cap, seed)
    for cc in range(N_CLASSES):
        prior = [u for u in flagged_weeks[cc] if u < w]
        if not prior:
            continue
        u = prior[-1]                       # most-recent prior flagged week only
        ii = bank_idx.get((u, cc))
        if ii is None or len(ii) == 0:
            continue
        r2 = np.random.RandomState((cc * 1000 + u) % (2**31))
        r = ii[r2.choice(len(ii), min(K, len(ii)), replace=False)]
        Xb.append(bank_f[r]); yb.append(np.full(len(r), cc))
    for c, sidx in shots.items():           # current-week fresh for apps flagged now
        Xb.append(emb_e[sidx].astype(np.float32)); yb.append(np.full(len(sidx), c))
    return rc._finalize(w, Xb, yb, emb_e, lab_e, held, len(repairable))


def _window_weeks(flagged_c, w, win=5):
    """Drift-triggered window rule for one app given its sorted flagged weeks that
    are < w. Returns the list of fresh weeks currently RETAINED for the app.

    First flag at w0 -> retain w0..w0+4 (5-week window) then FREEZE. If flagged
    AGAIN at some w2 > w0+4 -> CLEAR prior window, start new w2..w2+4. So at query
    week w we keep only the window opened by the LATEST drift-onset flag (a flag
    that is not inside the previous open window)."""
    prior = [u for u in flagged_c if u < w]
    if not prior:
        return []
    w0 = prior[0]                           # find the latest onset
    for u in prior:
        if u > w0 + (win - 1):              # a flag past the open window = new onset
            w0 = u
    hi = w0 + (win - 1)
    return [u for u in prior if w0 <= u <= hi]


def prep_windowed(w, panel, bank_f, bank_idx, src_by_class,
                  K, head_cap, seed, win=5):
    """EXP 2. Source + per-app most-recent-drift 5-week window of paid shots
    (drift-triggered reset). Bank forgets the first-jump regime once a second
    drift opens a fresh window."""
    flagged_weeks = panel['flagged_weeks']
    emb_e, lab_e, held, repairable, shots = rc.eval_split(panel, w, K, seed)
    Xb, yb = rc._source_rows(src_by_class, bank_f, head_cap, seed)
    for cc in range(N_CLASSES):
        wk = _window_weeks(flagged_weeks[cc], w, win)
        rows = []
        for u in wk:
            ii = bank_idx.get((u, cc))
            if ii is None or len(ii) == 0:
                continue
            r2 = np.random.RandomState((cc * 1000 + u) % (2**31))
            rows.append(ii[r2.choice(len(ii), min(K, len(ii)), replace=False)])
        if rows:
            r = np.concatenate(rows)
            Xb.append(bank_f[r]); yb.append(np.full(len(r), cc))
    for c, sidx in shots.items():
        Xb.append(emb_e[sidx].astype(np.float32)); yb.append(np.full(len(sidx), c))
    return rc._finalize(w, Xb, yb, emb_e, lab_e, held, len(repairable))


def prep_rolling5(w, panel, bank_f, bank_idx, src_by_class,
                  K, head_cap, seed, win=5):
    """CONTROL. Source + paid shots for previously-flagged (class,week) restricted
    to the LAST `win` weeks (forget >win-wk-old fresh labels), NO drift trigger.
    Isolates 'windowing' from 'drift-triggered reset'."""
    flagged_weeks = panel['flagged_weeks']
    emb_e, lab_e, held, repairable, shots = rc.eval_split(panel, w, K, seed)
    Xb, yb = rc._source_rows(src_by_class, bank_f, head_cap, seed)
    lo = w - win
    for cc in range(N_CLASSES):
        rows = []
        for u in flagged_weeks[cc]:
            if u >= w:
                break
            if u < lo:                       # older than the rolling window -> forget
                continue
            ii = bank_idx.get((u, cc))
            if ii is None or len(ii) == 0:
                continue
            r2 = np.random.RandomState((cc * 1000 + u) % (2**31))
            rows.append(ii[r2.choice(len(ii), min(K, len(ii)), replace=False)])
        if rows:
            r = np.concatenate(rows)
            Xb.append(bank_f[r]); yb.append(np.full(len(r), cc))
    for c, sidx in shots.items():
        Xb.append(emb_e[sidx].astype(np.float32)); yb.append(np.full(len(sidx), c))
    return rc._finalize(w, Xb, yb, emb_e, lab_e, held, len(repairable))


# --------------------------------------------------------------------------- #
# arm runner
# --------------------------------------------------------------------------- #
def run_arm(arm, weeks, ctx, args):
    """Build payloads (main process) then fit heads (joblib). Returns
    {week: macroF1} and {week: n_repairable}."""
    panel = ctx['panel']; bank_f = ctx['bank_f']
    bank_idx = ctx['bank_idx']; src_by_class = ctx['src_by_class']
    src_X = ctx['src_X']; src_lab = ctx['src_lab']
    K, cap, seed = args.K, args.head_cap, args.sel_seed
    t0 = time.time()

    if arm == 'flat':
        payloads = [rc.prep_flat(panel, w, src_X, src_lab, args.budget, cap,
                                 args.sel_seed, args.head_seed) for w in weeks]
    elif arm == 'medic_lr_accumulate' or arm == 'medic_maha_accumulate':
        # MEDIC == rc.prep_targeted (source cap + K paid shots per previously-flagged
        # (class,week), accumulating, + current-week flagged shots held from eval).
        payloads = [rc.prep_targeted(panel, w, bank_f, bank_idx,
                                     src_by_class, K, cap, seed) for w in weeks]
    elif arm == 'targeted_refresh_lr':
        payloads = [prep_targeted_refresh(w, panel, bank_f, bank_idx,
                                          src_by_class, K, cap, seed) for w in weeks]
    elif arm == 'windowed_lr' or arm == 'windowed_maha':
        payloads = [prep_windowed(w, panel, bank_f, bank_idx,
                                  src_by_class, K, cap, seed, args.win) for w in weeks]
    elif arm == 'rolling5_maha':
        payloads = [prep_rolling5(w, panel, bank_f, bank_idx,
                                  src_by_class, K, cap, seed, args.win) for w in weeks]
    else:
        raise ValueError(arm)

    n_rep = {p[0]: p[5] for p in payloads}
    use_maha = (_arm_head(arm) == 'maha')     # '_maha' in name (see _arm_head note)
    res = Parallel(n_jobs=args.n_jobs, backend='loky')(
        (delayed(rc.fit_eval_maha)(p) if use_maha
         else delayed(rc.fit_eval_lr)(p, args.head_max_iter)) for p in payloads)
    curve = {w: v for w, v, _ in res}
    print(f'[{arm}] done {len(weeks)} wk in {time.time()-t0:.0f}s  '
          f'FQ={np.mean([curve[w] for w in weeks if w>=FQ_START]):.4f}', flush=True)
    return curve, n_rep


def build_ctx(args):
    """Shared setup via repair_core (panel + bank + index). `args` is accepted for
    the existing call signature but unused (quick handled by the caller's weeks)."""
    print('[bank] assembling historical bank (via repair_core) ...', flush=True)
    ctx = rc.build_context(quick=False)
    src_emb = ctx['src_emb']
    print(f"[bank] {ctx['bank_f'].shape[0]} samples, dim {ctx['bank_f'].shape[1]}; "
          f"indexed {len(ctx['bank_idx'])} (week,class) cells", flush=True)
    return dict(panel=ctx['panel'], flagged_weeks=ctx['panel']['flagged_weeks'],
                bank_f=ctx['bank_f'], bank_idx=ctx['bank_idx'],
                src_by_class=ctx['src_by_class'], bank_w=ctx['bank_w'],
                src_X=src_emb.astype(np.float32), src_lab=ctx['src_lab'])


def load_existing(path):
    if path.exists():
        try:
            return json.load(open(path))
        except Exception:
            pass
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--arm', default='all',
                    help="'all' or comma-list of: " + ','.join(ARMS))
    ap.add_argument('--quick', action='store_true',
                    help='smoke test: weeks 30,36,42,48 only')
    ap.add_argument('--K', type=int, default=10)
    ap.add_argument('--head_cap', type=int, default=150)
    ap.add_argument('--budget', type=int, default=900)
    ap.add_argument('--win', type=int, default=5)
    ap.add_argument('--sel_seed', type=int, default=42)
    ap.add_argument('--head_seed', type=int, default=1)
    ap.add_argument('--head_max_iter', type=int, default=200)
    ap.add_argument('--n_jobs', type=int, default=12)
    ap.add_argument('--out_json', default='results/critics/bank_management_repair.json')
    ap.add_argument('--out_md', default='results/critics/bank_management_repair.md')
    ap.add_argument('--fig', default='figs/critics/fig_bank_management_repair.png')
    ap.add_argument('--no_fig', action='store_true')
    args = ap.parse_args()

    weeks = [30, 36, 42, 48] if args.quick else list(range(17, 53))
    arms = ARMS if args.arm == 'all' else [a.strip() for a in args.arm.split(',')]
    for a in arms:
        assert a in ARMS, f'unknown arm {a}'

    ctx = build_ctx(args)

    out_path = ROOT / args.out_json
    out_path.parent.mkdir(parents=True, exist_ok=True)
    existing = load_existing(out_path)
    if existing and not args.quick and existing.get('config', {}).get('quick') is False:
        out = existing
        # BUG 1 hardening: evict any stored arm whose stamped head does not match
        # ARM_HEAD (a stale/contaminated value from an older run where the maha arm
        # was byte-identical to the LR arm). Such an arm is recomputed fresh below.
        for a in list(out.get('summary', {})):
            stored_head = out['summary'][a].get('head')
            if a in ARM_HEAD and stored_head != ARM_HEAD[a]:
                out['summary'].pop(a, None)
                out.get('per_week', {}).pop(a, None)
                out.get('n_repairable', {}).pop(a, None)
                print(f'[json] evicted stale/unstamped arm {a!r} '
                      f'(head {stored_head!r} != {ARM_HEAD[a]!r})', flush=True)
    else:
        out = dict(config=dict(inference_dir=INF_DIR, reference_week=REF_WEEK,
                               K=args.K, head_cap=args.head_cap, budget=args.budget,
                               win=args.win, sel_seed=args.sel_seed,
                               head_seed=args.head_seed,
                               head_max_iter=args.head_max_iter, quick=args.quick,
                               protocol='p2 all-180 macro-F1, week16 subsample, '
                                        'buys excluded, fwd 17..52, FQ 41..52, '
                                        'BBSE monitor PANEL flags'),
                   per_week={}, n_repairable={}, summary={})

    def fq(cur):
        v = [cur[w] for w in weeks if w >= FQ_START]
        return float(np.mean(v)) if v else float('nan')

    def whole(cur):
        return float(np.mean([cur[w] for w in weeks]))

    for arm in arms:
        print(f'\n=== ARM {arm} ===', flush=True)
        curve, n_rep = run_arm(arm, weeks, ctx, args)
        out['per_week'][arm] = {str(w): curve[w] for w in weeks}
        out['n_repairable'][arm] = {str(w): n_rep[w] for w in weeks}
        anc_name, anc_val = ANCHORS[arm]
        out['summary'][arm] = dict(final_quarter=fq(curve), whole=whole(curve),
                                   head=ARM_HEAD[arm],   # stamp head (BUG 1 guard)
                                   anchor_name=anc_name, anchor=anc_val,
                                   fq_delta_vs_anchor=fq(curve) - anc_val)
        json.dump(out, open(out_path, 'w'), indent=2)   # incremental-safe
        print(f'[json] -> {args.out_json} (arm {arm} saved)', flush=True)

    write_md(out, weeks, args)
    if not args.no_fig:
        try:
            make_figure(out, weeks, args)
        except Exception as e:
            print(f'[fig] skipped: {e}', flush=True)

    print('\n==== FQ (41-52) macro-F1 ====')
    for arm in ARMS:
        if arm in out['summary']:
            s = out['summary'][arm]
            print(f"{arm:24s} FQ {s['final_quarter']:.4f}  "
                  f"(anchor {s['anchor_name']} {s['anchor']:.3f}, "
                  f"Δ {s['fq_delta_vs_anchor']:+.4f})")


def _verdict(out):
    S = out['summary']
    flat = S.get('flat', {}).get('final_quarter') or ANCHORS['flat'][1]

    def gap(arm):
        if arm not in S:
            return None
        return S[arm]['final_quarter'] - flat

    lines = []
    tr = gap('targeted_refresh_lr'); wl = gap('windowed_lr')
    wm = gap('windowed_maha'); rm = gap('rolling5_maha')
    ml = S.get('medic_lr_accumulate', {}).get('final_quarter')
    mm = S.get('medic_maha_accumulate', {}).get('final_quarter')

    forget_wins = [(a, gap(a)) for a in
                   ('targeted_refresh_lr', 'windowed_lr', 'windowed_maha',
                    'rolling5_maha') if gap(a) is not None]
    best = max(forget_wins, key=lambda x: x[1]) if forget_wins else None
    if best is not None and best[1] > -0.005:
        lines.append(f"FORGETTING closes the gap to flat: best forgetting arm "
                     f"`{best[0]}` reaches within {best[1]:+.3f} of flat "
                     f"(FQ {flat:.3f}).")
    else:
        lines.append("No forgetting variant reaches flat; the flat>=MEDIC gap is "
                      "not explained by bank staleness alone (at least not at this "
                      "budget/K).")

    # smeared-mean prediction: windowing should help Maha MORE than LR
    if wm is not None and wl is not None and mm is not None and ml is not None:
        lr_lift = S['windowed_lr']['final_quarter'] - ml
        maha_lift = S['windowed_maha']['final_quarter'] - mm
        if maha_lift > lr_lift + 0.005:
            lines.append(f"WINDOWING helps the Maha CENTROID more than the LR head "
                         f"(+{maha_lift:.3f} vs +{lr_lift:.3f} over their accumulate "
                         f"counterparts): supports the smeared-mean hypothesis.")
        else:
            lines.append(f"WINDOWING does NOT help the Maha centroid more than LR "
                         f"(Maha +{maha_lift:.3f} vs LR +{lr_lift:.3f}): smeared-mean "
                         f"prediction not confirmed.")
    if wm is not None and rm is not None:
        d = S['windowed_maha']['final_quarter'] - S['rolling5_maha']['final_quarter']
        lines.append(f"Drift-triggered vs plain rolling-5 (Maha): windowed_maha "
                     f"{d:+.3f} vs rolling5 -- {'reset matters' if abs(d)>0.005 else 'reset ~equivalent to plain rolling window'}.")
    return lines


def write_md(out, weeks, args):
    S = out['summary']
    lines = ['# Bank-management repair: does forgetting close the gap to flat?\n']
    lines.append('Protocol P2: all-180 macro-F1 (absent app -> 0), week-16 vanilla '
                 '10% embedding subsample, buyer purchases excluded, forward weeks '
                 f'{weeks[0]}..{weeks[-1]}, FQ = weeks {FQ_START}-52, cold per-week '
                 'head refit, source cap 150/app, K=10, BBSE monitor PANEL flags. '
                 f'Embedder: `{INF_DIR}`. Only bank assembly + head form change '
                 'across arms.\n')
    lines.append('## Final-quarter (weeks 41-52) macro-F1\n')
    lines.append('| Arm | Head | Bank rule | FQ macro-F1 | Whole-year | Anchor | Δ vs anchor |')
    lines.append('|---|---|---|---|---|---|---|')
    meta = {
        'flat':                  ('LR',   'random buys/wk, accumulate'),
        'medic_lr_accumulate':   ('LR',   'paid flagged bank, ACCUMULATE'),
        'targeted_refresh_lr':   ('LR',   'source-all + most-recent-week fresh (EXP1)'),
        'windowed_lr':           ('LR',   'drift-triggered 5wk window (EXP2)'),
        'medic_maha_accumulate': ('Maha', 'paid flagged bank, ACCUMULATE'),
        'windowed_maha':         ('Maha', 'drift-triggered 5wk window (EXP2)'),
        'rolling5_maha':         ('Maha', 'plain rolling last-5wk (control)'),
    }
    for arm in ARMS:
        if arm not in S:
            continue
        s = S[arm]; h, br = meta[arm]
        lines.append(f"| {arm} | {h} | {br} | {s['final_quarter']:.4f} | "
                     f"{s['whole']:.4f} | {s['anchor_name']} ({s['anchor']:.3f}) | "
                     f"{s['fq_delta_vs_anchor']:+.4f} |")
    lines.append('')
    lines.append('Reference anchors (not recomputed): CE untouched 0.573, '
                 'CE+MEDIC (LR accumulate) 0.670, CE flat 0.727, '
                 'ArcFace+Maha (accumulate) 0.672.\n')
    lines.append('## Verdict\n')
    for l in _verdict(out):
        lines.append('- ' + l)
    lines.append('')
    (ROOT / args.out_md).write_text('\n'.join(lines))
    print(f'[md] -> {args.out_md}', flush=True)


def make_figure(out, weeks, args):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    S = out['summary']
    flat_fq = S.get('flat', {}).get('final_quarter', ANCHORS['flat'][1])

    groups = [
        ('LR heads', ['medic_lr_accumulate', 'targeted_refresh_lr', 'windowed_lr']),
        ('Maha heads', ['medic_maha_accumulate', 'windowed_maha', 'rolling5_maha']),
    ]
    colors = {'accumulate': '#c0392b', 'forget': '#16a085', 'control': '#2471a3'}
    role = {'medic_lr_accumulate': 'accumulate', 'targeted_refresh_lr': 'forget',
            'windowed_lr': 'forget', 'medic_maha_accumulate': 'accumulate',
            'windowed_maha': 'forget', 'rolling5_maha': 'control'}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True)
    for ax, (title, arms) in zip(axes, groups):
        arms = [a for a in arms if a in S]
        vals = [S[a]['final_quarter'] for a in arms]
        cols = [colors[role[a]] for a in arms]
        ax.bar(range(len(arms)), vals, color=cols)
        for i, v in enumerate(vals):
            ax.text(i, v + 0.003, f'{v:.3f}', ha='center', fontsize=8)
        ax.axhline(flat_fq, ls='--', color='#d35400', lw=1.6,
                   label=f'flat ({flat_fq:.3f})')
        ax.set_xticks(range(len(arms)))
        ax.set_xticklabels(arms, rotation=25, ha='right', fontsize=7.5)
        ax.set_title(title)
        ax.grid(axis='y', alpha=0.3)
        ax.legend(fontsize=8, loc='lower right')
    axes[0].set_ylabel('FQ (weeks 41-52) macro-$F_1$')
    fig.suptitle('Bank management: forgetting variants vs accumulate vs flat '
                 '(FQ macro-F1)')
    plt.tight_layout()
    (ROOT / args.fig).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(ROOT / args.fig, dpi=200)
    plt.close(fig)
    print(f'[fig] -> {args.fig}', flush=True)


if __name__ == '__main__':
    main()
