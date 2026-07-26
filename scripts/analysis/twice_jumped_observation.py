#!/usr/bin/env python
"""
Twice-jumped-application diagnostic (critic observation).
=========================================================

Pick ONE application whose per-week per-application F1 has "jumped" (dropped
sharply) TWICE at well-separated weeks, and plot that ONE application's per-week
one-vs-rest F1 under three repair arms across forward weeks 17..52:

  1. CE + MEDIC   : CE embedder (week_16_vanilla_bs64), cold multinomial LR head,
                    ACCUMULATING targeted (MEDIC) paid bank.
  2. CE flat      : CE embedder, cold LR head, FLAT forgetting bank (budget matched).
  3. ArcFace+Maha : ArcFace embedder (week_16_arcface_bs64), Mahalanobis
                    nearest-centroid head, ACCUMULATING targeted bank (l2-normed).

The joint all-180 head is refit COLD each week (Protocol P2: all-180, week-16
vanilla embedding subsample, buyer purchases excluded, source cap 150/app,
K=10, BBSE monitor PANEL flags = MEDIC schedule). We extract ONLY the chosen
application's per-class (one-vs-rest) F1 that week from each joint fit.

Question: does the ACCUMULATING-bank repair (CE+MEDIC and/or ArcFace+Maha)
DEGRADE for this application after its SECOND jump (stale bank rows drag the
class back), while FLAT (which forgets old buys) RECOVERS?

Reuses:
  - repair_core (rc): maha_predict (the shared Maha head, BUG-2 fixed), THR/N_MIN.
  - joint_repair_allflagged (jr): macro_f1_all.
Bank assembly (assemble_targeted / assemble_flat) is a dedicated dual-embedder
variant: unlike rc.prep_*, it loads BOTH the CE and ArcFace dirs by explicit path
in one process (so both backbones coexist) and returns a 4-tuple (Xb, yb, Xe, ye)
because these arms extract ONE application's per-class F1 rather than a scalar
macro-F1. The head math (LR / Maha) is identical to the shared rc definitions.

Outputs
  results/critics/twice_jumped_observation.{json,md}
  results/critics/twice_jumped_app.json          {app_id, jump_weeks}
  figs/critics/fig_twice_jumped_observation.png

Run (CPU-only; via slurm cpu-killable NO --gres):
  python scripts/analysis/twice_jumped_observation.py
  python scripts/analysis/twice_jumped_observation.py --quick   # smoke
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

CE_DIR = str(ROOT / 'results/inference_auditfix/week_16_vanilla_bs64')
AF_DIR = str(ROOT / 'results/inference_auditfix/week_16_arcface_bs64')

# Point the shared repair machinery at the CE (vanilla) dir + ref week 16 for
# the flag panel / macro_f1 helpers. We load the two embedding dirs directly by
# path (below), independent of this default, so both backbones coexist.
os.environ.setdefault('REPAIR_INF_DIR', CE_DIR)
os.environ.setdefault('JR_REF_WEEK', '16')

import joint_repair_allflagged as jr             # noqa: E402
import repair_core as rc                          # noqa: E402  (shared head fits)
from sklearn.linear_model import LogisticRegression  # noqa: E402
from joblib import Parallel, delayed             # noqa: E402

REF_WEEK = 16
THR, N_MIN = rc.THR, rc.N_MIN
CACHE = ROOT / 'figs/isolation_w16/isolation_scores_cache.npz'

# CE MEDIC / flat / ArcFace+Maha aggregate FQ anchors (from prior runs) for the
# sanity gate. arcface+maha 0.672 is the run_part_b maha probe-mean anchor.
ANCHOR_FQ = {'CE+MEDIC': 0.670, 'CE flat': 0.727, 'ArcFace+Maha': 0.672}
FQ_START = 41


# ---------------------------------------------------------------------------
# per-week embedding loaders (direct-by-path so CE + ArcFace coexist)
# ---------------------------------------------------------------------------
_CACHE = {}


def load_dir_week(inf_dir, w):
    key = (inf_dir, w)
    if key not in _CACHE:
        # embeddings are ALREADY the 10% subsample (len == embedding_indices);
        # labels come from the full-length true_labels indexed by embedding_indices
        # (verbatim to few_shot_repair_loop.load_week_embeddings).
        d = np.load(os.path.join(inf_dir, f'WEEK-2022-{w:02d}.npz'))
        emb = d['embeddings'].astype(np.float32)
        lab = d['true_labels'][d['embedding_indices']].astype(np.int64)
        _CACHE[key] = (emb, lab)
    return _CACHE[key]


def per_class_f1(true, pred, c):
    """One-vs-rest F1 for application c (macro-F1 convention: 0 if absent)."""
    tp = int(np.sum((pred == c) & (true == c)))
    fp = int(np.sum((pred == c) & (true != c)))
    fn = int(np.sum((pred != c) & (true == c)))
    if tp + fp == 0 or tp + fn == 0:
        return 0.0
    prec = tp / (tp + fp)
    rec = tp / (tp + fn)
    return 0.0 if prec + rec == 0 else float(2 * prec * rec / (prec + rec))


# ---------------------------------------------------------------------------
# STEP 1: pick the twice-jumped application (deterministic)
# ---------------------------------------------------------------------------
def pick_twice_jumped(drop_min=0.25, sep_min=6, n_min=30, wlo=17, whi=52):
    C = np.load(CACHE)
    wn = C['week_nums'].astype(int)
    F1 = C['F1_true']         # [52,180]
    Nt = C['Ntrue']           # [52,180]
    f1ref = C['f1_ref']       # [180]
    order = np.argsort(wn)
    wn = wn[order]; F1 = F1[order]; Nt = Nt[order]
    mask = (wn >= wlo) & (wn <= whi)
    wsel = wn[mask]
    F1s = F1[mask]; Nts = Nt[mask]
    n_classes = F1s.shape[1]

    cands = []
    for c in range(n_classes):
        f = F1s[:, c]; nt = Nts[:, c]
        drops = []  # (week_after, magnitude)
        for i in range(1, len(f)):
            d = f[i - 1] - f[i]
            if d >= drop_min and nt[i - 1] >= n_min and nt[i] >= n_min:
                drops.append((int(wsel[i]), float(d)))
        # find two well-separated drops maximizing total magnitude
        best = None
        for a in range(len(drops)):
            for b in range(a + 1, len(drops)):
                if drops[b][0] - drops[a][0] >= sep_min:
                    tot = drops[a][1] + drops[b][1]
                    if best is None or tot > best[0]:
                        best = (tot, drops[a][0], drops[b][0])
        if best is not None:
            cands.append((best[0], c, best[1], best[2], f.copy(), nt.copy()))
    # rank by total magnitude desc, tie-break lowest class index
    cands.sort(key=lambda x: (-x[0], x[1]))
    return cands, wsel, f1ref


# ---------------------------------------------------------------------------
# STEP 2: dual-embedder bank assembly + per-class F1 (see module docstring for
# why this is not rc.prep_* -- both dirs coexist in-process; 4-tuple payloads)
# ---------------------------------------------------------------------------
_PANEL = {}


def is_flagged(w, c):
    R, Nt, row_of = _PANEL['R'], _PANEL['Nt'], _PANEL['row_of']
    if w not in row_of:
        return False
    return R[row_of[w], c] > THR and Nt[row_of[w], c] >= N_MIN


def build_flag_schedule():
    P = np.load(CACHE)
    wn = P['week_nums']; R = P['R_corr']; Nt = P['Ntrue']
    row_of = {int(wn[i]): i for i in range(len(wn))}
    _PANEL.update(R=R, Nt=Nt, row_of=row_of)
    fwd_all = sorted(int(w) for w in wn if w > REF_WEEK and int(w) in row_of)
    flagged_weeks = {c: [w for w in fwd_all if is_flagged(w, c)]
                     for c in range(180)}
    return fwd_all, flagged_weeks


def build_bank(inf_dir, fwd_all):
    se, sl = load_dir_week(inf_dir, REF_WEEK)
    BE = [se.astype(np.float32)]; BL = [sl.copy()]; BW = [np.full(len(sl), REF_WEEK)]
    for w in fwd_all:
        e, l = load_dir_week(inf_dir, w)
        BE.append(e.astype(np.float32)); BL.append(l); BW.append(np.full(len(l), w))
    bank_f = np.vstack(BE); bank_l = np.concatenate(BL); bank_w = np.concatenate(BW)
    order = np.lexsort((bank_l, bank_w))
    bank_idx = {}
    for r in order:
        bank_idx.setdefault((int(bank_w[r]), int(bank_l[r])), []).append(r)
    bank_idx = {k: np.asarray(v) for k, v in bank_idx.items()}
    src_by_class = {cc: np.where((bank_w == REF_WEEK) & (bank_l == cc))[0]
                    for cc in np.unique(bank_l[bank_w == REF_WEEK])}
    return (bank_f, bank_l, bank_w), bank_idx, src_by_class


def assemble_targeted(inf_dir, w, flagged_weeks, bank, bank_idx, src_by_class,
                      K, head_cap, seed):
    """Accumulating MEDIC bank (Xb, yb) + held-out eval for week w."""
    bank_f = bank[0]
    n_classes = 180
    emb_e, lab_e = load_dir_week(inf_dir, w)
    rng = np.random.default_rng(seed)

    paid_rows = {}
    for cc in range(n_classes):
        rows = []
        for u in flagged_weeks[cc]:
            if u >= w:
                break
            ii = bank_idx.get((u, cc))
            if ii is None or len(ii) == 0:
                continue
            r2 = np.random.RandomState((cc * 1000 + u) % (2**31))
            rows.append(ii[r2.choice(len(ii), min(K, len(ii)), replace=False)])
        if rows:
            paid_rows[cc] = np.concatenate(rows)

    Xb, yb = [], []
    for cc, ii in src_by_class.items():
        jj = ii[rng.choice(len(ii), min(head_cap, len(ii)), replace=False)]
        Xb.append(bank_f[jj]); yb.append(np.full(len(jj), cc))
    for cc, ii in paid_rows.items():
        Xb.append(bank_f[ii]); yb.append(np.full(len(ii), cc))

    flagged_now = [c for c in range(n_classes) if is_flagged(w, c)]
    repairable = [c for c in flagged_now if (lab_e == c).sum() >= 15]
    held = np.zeros(len(emb_e), bool)
    for c in repairable:
        ci = np.where(lab_e == c)[0]
        kc = min(K, max(5, len(ci) - 10))
        sidx = ci[rng.choice(len(ci), kc, replace=False)]
        held[sidx] = True
        Xb.append(emb_e[sidx].astype(np.float32)); yb.append(np.full(kc, c))

    Xb = np.vstack(Xb).astype(np.float64); yb = np.concatenate(yb)
    em = ~held
    return Xb, yb, emb_e[em].astype(np.float64), lab_e[em]


def assemble_flat(inf_dir, w, src_X, src_lab, budget, head_cap, sel_seed, head_seed):
    """Flat forgetting bank (Xb, yb) + held-out eval for week w."""
    emb_e, lab_e = load_dir_week(inf_dir, w)
    rng = np.random.default_rng(head_seed)
    Xb, yb = [], []
    for cc in np.unique(src_lab):
        ii = np.where(src_lab == cc)[0]
        ii = ii[rng.choice(len(ii), min(head_cap, len(ii)), replace=False)]
        Xb.append(src_X[ii]); yb.append(np.full(len(ii), cc))
    for u in range(REF_WEEK + 1, w):
        e_u, l_u = load_dir_week(inf_dir, u)
        srng = np.random.default_rng(sel_seed * 100000 + u)
        buy = srng.choice(len(e_u), min(budget, len(e_u)), replace=False)
        Xb.append(e_u[buy].astype(np.float32)); yb.append(l_u[buy].astype(np.int64))
    srng = np.random.default_rng(sel_seed * 100000 + w)
    buy = srng.choice(len(emb_e), min(budget, len(emb_e)), replace=False)
    held = np.zeros(len(emb_e), bool); held[buy] = True
    Xb.append(emb_e[buy].astype(np.float32)); yb.append(lab_e[buy].astype(np.int64))
    Xb = np.vstack(Xb).astype(np.float64); yb = np.concatenate(yb)
    em = ~held
    return Xb, yb, emb_e[em].astype(np.float64), lab_e[em]


# --- per-arm fit workers: return (macro_f1_all, chosen_app_F1) --------------
def fit_lr(payload, target_app, head_max_iter):
    """CE + multinomial LR head; extract the chosen app's per-class F1 too.
    Head math is repair_core.fit_eval_lr (the single shared definition); we recompute
    the prediction here only to pull out per_class_f1(target_app)."""
    w, Xb, yb, Xe, ye = payload
    clf = LogisticRegression(max_iter=head_max_iter, C=1.0,
                             class_weight='balanced', solver='lbfgs',
                             n_jobs=1).fit(Xb, yb)
    pred = clf.predict(Xe)
    return w, jr.macro_f1_all(ye, pred, np.arange(180)), per_class_f1(ye, pred, target_app)


def fit_maha(payload, target_app):
    """ArcFace Maha nearest-centroid on the l2-normed accumulating bank, via the
    shared repair_core.maha_predict (shrink 0.1, BUG-2 fix: every present class
    keeps a centroid). Extracts the chosen app's per-class F1."""
    w, Xb, yb, Xe, ye = payload
    pred = rc.maha_predict(Xb, yb, Xe, l2norm_feats=True)
    return w, jr.macro_f1_all(ye, pred, np.arange(180)), per_class_f1(ye, pred, target_app)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--quick', action='store_true')
    ap.add_argument('--K', type=int, default=10)
    ap.add_argument('--head_cap', type=int, default=150)
    ap.add_argument('--budget', type=int, default=900)
    ap.add_argument('--sel_seed', type=int, default=42)
    ap.add_argument('--head_seed', type=int, default=1)
    ap.add_argument('--head_max_iter', type=int, default=200)
    ap.add_argument('--n_jobs', type=int, default=12)
    ap.add_argument('--app', type=int, default=None,
                    help='override the auto-picked application id')
    args = ap.parse_args()

    weeks = [30, 36, 42, 48] if args.quick else list(range(17, 53))

    # -------- STEP 1: pick app --------
    cands, wsel, f1ref = pick_twice_jumped()
    if not cands:
        # relax the rule and report closest
        cands, wsel, f1ref = pick_twice_jumped(drop_min=0.15, sep_min=4)
        relaxed = True
    else:
        relaxed = False
    if args.app is not None:
        rec = next((c for c in cands if c[1] == args.app), None)
        if rec is None:
            raise SystemExit(f'app {args.app} not among twice-jump candidates')
        chosen = rec
    else:
        chosen = cands[0]
    app = int(chosen[1]); jw1 = int(chosen[2]); jw2 = int(chosen[3])
    traj = chosen[4].tolist(); ntraj = chosen[5].tolist()
    print(f'[step1] chosen app={app} jumps@weeks {jw1},{jw2} '
          f'(total drop {chosen[0]:.3f}) relaxed={relaxed}', flush=True)
    top5 = [dict(app=int(c[1]), total_drop=round(c[0], 3),
                 jump_weeks=[int(c[2]), int(c[3])]) for c in cands[:5]]

    json.dump({'app_id': app, 'jump_weeks': [jw1, jw2]},
              open(ROOT / 'results/critics/twice_jumped_app.json', 'w'), indent=2)

    # -------- STEP 2: flags + banks --------
    fwd_all, flagged_weeks = build_flag_schedule()
    print('[step2] banks: CE ...', flush=True)
    ce_bank, ce_idx, ce_src = build_bank(CE_DIR, fwd_all)
    print(f'    CE bank {ce_bank[0].shape}', flush=True)
    print('[step2] banks: ArcFace ...', flush=True)
    af_bank, af_idx, af_src = build_bank(AF_DIR, fwd_all)
    print(f'    AF bank {af_bank[0].shape}', flush=True)

    ce_src_emb, ce_src_lab = load_dir_week(CE_DIR, REF_WEEK)

    # ---- arm payloads ----
    t0 = time.time()
    ce_medic_pl = [(w, *assemble_targeted(CE_DIR, w, flagged_weeks, ce_bank,
                    ce_idx, ce_src, args.K, args.head_cap, args.sel_seed))
                   for w in weeks]
    ce_flat_pl = [(w, *assemble_flat(CE_DIR, w, ce_src_emb.astype(np.float32),
                   ce_src_lab, args.budget, args.head_cap, args.sel_seed,
                   args.head_seed)) for w in weeks]
    af_maha_pl = [(w, *assemble_targeted(AF_DIR, w, flagged_weeks, af_bank,
                   af_idx, af_src, args.K, args.head_cap, args.sel_seed))
                  for w in weeks]
    print(f'[step2] payloads assembled in {time.time()-t0:.0f}s', flush=True)

    t0 = time.time()
    r1 = Parallel(n_jobs=args.n_jobs, backend='loky')(
        delayed(fit_lr)(p, app, args.head_max_iter) for p in ce_medic_pl)
    r2 = Parallel(n_jobs=args.n_jobs, backend='loky')(
        delayed(fit_lr)(p, app, args.head_max_iter) for p in ce_flat_pl)
    r3 = Parallel(n_jobs=args.n_jobs, backend='loky')(
        delayed(fit_maha)(p, app) for p in af_maha_pl)
    print(f'[step2] fits done in {time.time()-t0:.0f}s', flush=True)

    ce_medic = {w: (macro, f1) for w, macro, f1 in r1}
    ce_flat = {w: (macro, f1) for w, macro, f1 in r2}
    af_maha = {w: (macro, f1) for w, macro, f1 in r3}

    arms = {'CE+MEDIC': ce_medic, 'CE flat': ce_flat, 'ArcFace+Maha': af_maha}
    app_f1 = {name: {w: d[w][1] for w in weeks} for name, d in arms.items()}
    agg_fq = {name: float(np.mean([d[w][0] for w in weeks if w >= FQ_START]))
              for name, d in arms.items()}

    # sanity gate on aggregate FQ macro-F1
    gate = {}
    for name in arms:
        anc = ANCHOR_FQ[name]
        off = abs(agg_fq[name] - anc)
        gate[name] = dict(fq=round(agg_fq[name], 4), anchor=anc,
                          off=round(off, 4), wildly_off=bool(off > 0.05))

    # verdict: dip after 2nd jump vs recovery, on the chosen app's F1
    def post_jump_trend(cur):
        after = [cur[w] for w in weeks if w >= jw2]
        just_before = [cur[w] for w in weeks if jw1 <= w < jw2]
        b = float(np.mean(just_before)) if just_before else float('nan')
        a = float(np.mean(after)) if after else float('nan')
        return b, a, a - b

    trends = {name: post_jump_trend(app_f1[name]) for name in arms}
    medic_dip = trends['CE+MEDIC'][2] < -0.02
    maha_dip = trends['ArcFace+Maha'][2] < -0.02
    flat_recover = trends['CE flat'][2] > trends['CE+MEDIC'][2] and \
        trends['CE flat'][2] > -0.02
    verdict = (
        f"After the 2nd jump (week {jw2}), on app {app}: "
        f"CE+MEDIC {trends['CE+MEDIC'][0]:.3f}->{trends['CE+MEDIC'][1]:.3f} "
        f"(d {trends['CE+MEDIC'][2]:+.3f}), "
        f"ArcFace+Maha {trends['ArcFace+Maha'][0]:.3f}->{trends['ArcFace+Maha'][1]:.3f} "
        f"(d {trends['ArcFace+Maha'][2]:+.3f}), "
        f"CE flat {trends['CE flat'][0]:.3f}->{trends['CE flat'][1]:.3f} "
        f"(d {trends['CE flat'][2]:+.3f}). "
        + ("The accumulating-bank arm(s) "
           + ", ".join([n for n, dp in [('CE+MEDIC', medic_dip),
                        ('ArcFace+Maha', maha_dip)] if dp])
           + " DIP after the 2nd jump"
           if (medic_dip or maha_dip) else
           "Neither accumulating-bank arm clearly dips after the 2nd jump")
        + (f"; FLAT {'recovers/holds' if flat_recover else 'does not recover'}."))
    print('[verdict]', verdict, flush=True)

    out = dict(
        config=dict(ce_dir=CE_DIR, arcface_dir=AF_DIR, reference_week=REF_WEEK,
                    K=args.K, head_cap=args.head_cap, budget=args.budget,
                    sel_seed=args.sel_seed, head_seed=args.head_seed,
                    protocol='P2 all-180 head, per-week cold refit; per-app F1 '
                             'extracted for the chosen twice-jumped app'),
        chosen=dict(app_id=app, jump_weeks=[jw1, jw2],
                    total_drop=round(float(chosen[0]), 4),
                    relaxed_rule=relaxed,
                    f1_ref=round(float(f1ref[app]), 4),
                    F1_true_trajectory={int(wsel[i]): round(float(traj[i]), 4)
                                        for i in range(len(wsel))},
                    Ntrue_trajectory={int(wsel[i]): int(ntraj[i])
                                      for i in range(len(wsel))},
                    top5_candidates=top5),
        weeks=weeks,
        per_week_app_f1={name: {str(w): round(app_f1[name][w], 4) for w in weeks}
                         for name in arms},
        per_week_macro_f1={name: {str(w): round(arms[name][w][0], 4) for w in weeks}
                           for name in arms},
        aggregate_fq_macro_f1={name: round(agg_fq[name], 4) for name in arms},
        sanity_gate=gate,
        post_2nd_jump_trend={name: dict(
            before=round(trends[name][0], 4), after=round(trends[name][1], 4),
            delta=round(trends[name][2], 4)) for name in arms},
        verdict=verdict)
    Path(ROOT / 'results/critics').mkdir(parents=True, exist_ok=True)
    json.dump(out, open(ROOT / 'results/critics/twice_jumped_observation.json', 'w'),
              indent=2)
    print('[json] -> results/critics/twice_jumped_observation.json', flush=True)

    write_md(out, weeks, arms, app_f1, jw1, jw2, app, gate, verdict)
    make_figure(app_f1, weeks, jw1, jw2, app)


def write_md(out, weeks, arms, app_f1, jw1, jw2, app, gate, verdict):
    L = []
    L.append(f'# Twice-jumped application diagnostic (app {app})\n')
    L.append(f'Chosen application **{app}** jumps (>=0.25 F1 drop) at weeks '
             f'**{jw1}** and **{jw2}**. Below: that ONE application\'s per-week '
             'one-vs-rest F1 under three repair arms, joint all-180 head refit '
             'cold each week (Protocol P2).\n')
    L.append('## Top-5 twice-jump candidates (auditable)\n')
    L.append('| app | total drop | jump weeks |')
    L.append('|---|---|---|')
    for c in out['chosen']['top5_candidates']:
        L.append(f"| {c['app']} | {c['total_drop']:.3f} | {c['jump_weeks']} |")
    L.append('')
    L.append('## Aggregate FQ macro-F1 sanity gate\n')
    L.append('| arm | FQ macro-F1 | anchor | off | wildly off? |')
    L.append('|---|---|---|---|---|')
    for name in arms:
        g = gate[name]
        L.append(f"| {name} | {g['fq']:.4f} | {g['anchor']:.3f} | {g['off']:.4f} "
                 f"| {'YES' if g['wildly_off'] else 'no'} |")
    L.append('')
    L.append('## Chosen-app per-week F1\n')
    L.append('| week | ' + ' | '.join(arms.keys()) + ' |')
    L.append('|---|' + '---|' * len(arms))
    for w in weeks:
        L.append(f'| {w} | ' + ' | '.join(f'{app_f1[n][w]:.3f}' for n in arms) + ' |')
    L.append('')
    L.append('## Verdict\n')
    L.append(verdict + '\n')
    (ROOT / 'results/critics/twice_jumped_observation.md').write_text('\n'.join(L))
    print('[md] -> results/critics/twice_jumped_observation.md', flush=True)


def make_figure(app_f1, weeks, jw1, jw2, app):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7.4, 4.6))
    style = {'CE+MEDIC': dict(color='#145a32', marker='o', ms=4, lw=2.0),
             'CE flat': dict(color='#16a085', marker='^', ms=4, lw=1.8),
             'ArcFace+Maha': dict(color='#2471a3', marker='s', ms=4, lw=1.8)}
    for name, cur in app_f1.items():
        ws = sorted(cur)
        ax.plot(ws, [cur[w] for w in ws], label=name, **style[name])
    for jw, lab in [(jw1, '1st jump'), (jw2, '2nd jump')]:
        ax.axvline(jw, ls='--', color='#c0392b', alpha=0.7, lw=1.3)
        ax.text(jw + 0.2, 0.02, lab, rotation=90, fontsize=7,
                color='#c0392b', va='bottom')
    ax.set_xlabel('Week of 2022')
    ax.set_ylabel(f'App {app} one-vs-rest $F_1$')
    ax.set_title(f'Application {app}: per-week F1 under three repair arms\n'
                 f'(jumped twice: weeks {jw1}, {jw2})')
    ax.set_ylim(-0.02, 1.02)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc='best', framealpha=0.9)
    plt.tight_layout()
    (ROOT / 'figs/critics').mkdir(parents=True, exist_ok=True)
    fig.savefig(ROOT / 'figs/critics/fig_twice_jumped_observation.png', dpi=200)
    plt.close(fig)
    print('[fig] -> figs/critics/fig_twice_jumped_observation.png', flush=True)


if __name__ == '__main__':
    main()
