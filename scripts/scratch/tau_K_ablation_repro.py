#!/usr/bin/env python
"""RE-ANCHOR Table IV component-ablation + detector-value decomposition at tau=0.10
(new wk16 backbone, clip+mask). The shipped repro anchored these at the OLD
count-calibrated tau=0.22 arm (full narrow FQ=0.7536); the paper's operating point
is now tau=0.10 (full narrow FQ~0.773 on R_rlls). This driver rebuilds the RLLS
detection panel at tau=0.10 exactly as medic_fullrlls_maintenance.py --tau_labelfree
0.10 does (Rsh = R_rlls - 0.10 + THR; flagged iff R_rlls>0.10), then computes every
required arm on that panel with the SHARED repair_core / labelprior / estimator
machinery, so every number is protocol-identical to the shipped harness.

Protocol: FQ = weeks 41-52, all-180 macro-F1, W16 source, cold balanced LR head,
RLLS current-week prior (narrow), buys held out of eval. Same as medic_fullrlls.

Writes ONLY under results/critics_repro/ (constraint). Nothing under
results/critics/ or paper/ is touched.

RUN (CPU-only, cpu-killable NO gres):
  python scripts/scratch/tau0p10_ablation_detector_repro.py [--quick]
"""
import argparse, json, os, sys, time
from pathlib import Path
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import numpy as np

ROOT = Path('/home/anatbr/students/noamshakedc/da4etc')
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'scripts/analysis'))

# ---- NEW-backbone repro embedder + panels (same as the repro slurm files) -----
INFDIR = 'results/inference/cesnet_mm_repro_w16_vanilla'
os.environ.setdefault('REPAIR_INF_DIR', str(ROOT / INFDIR))
os.environ.setdefault('JR_REF_WEEK', '16')
os.environ.setdefault('JR_PANEL', str(ROOT / 'figs_repro/isolation_scores_cache.npz'))
os.environ.setdefault('MEDIC_EST_CACHE', str(ROOT / 'figs_repro/estimator_variants_cache.npz'))

import warnings; warnings.filterwarnings('ignore')
import repair_core as rc                        # noqa: E402
import labelprior_repair as LP                  # noqa: E402
import medic_prior_estimators as PE             # noqa: E402
import medic_fullrlls_maintenance as MF         # noqa: E402
import joint_repair_allflagged as jr            # noqa: E402
from joblib import Parallel, delayed            # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402

N = rc.N_CLASSES; REF = rc.REF_WEEK; FQ = rc.FQ_START; THR = rc.THR; NMIN = rc.N_MIN
TAU = 0.22
KSHOTS = int(os.environ.get('ABL_K', '2'))    # per-flag label depth (2 legacy, 5 = new shipped)
OUT_ABL = ROOT / f'results/critics_repro/ablation_table_tau0p22_K{KSHOTS}_repro.json'
OUT_DV = ROOT / f'results/critics_repro/detector_value_tau0p22_K{KSHOTS}_repro.json'


# --------------------------------------------------------------------------- #
# Panels
# --------------------------------------------------------------------------- #
def build_rlls_tau_panel(bbse_panel, tau):
    """RLLS detection panel at a FIXED operating point tau on R_rlls (label-free
    tau), identical to medic_fullrlls_maintenance --tau_labelfree."""
    est = os.environ['MEDIC_EST_CACHE']
    c = np.load(est)
    wn = c['week_nums'].astype(int); R = c['R_rlls']
    row_of = {int(wn[i]): i for i in range(len(wn))}
    Nt = np.zeros_like(R)
    for i, w in enumerate(wn):
        if int(w) in bbse_panel['row_of']:
            Nt[i] = bbse_panel['Nt'][bbse_panel['row_of'][int(w)]]
    fwd = sorted(w for w in wn if w > REF and w in row_of)
    Rsh = R - tau + THR                      # is_flagged: Rsh>THR <=> R_rlls>tau
    panel = dict(R=Rsh, Nt=Nt, row_of=row_of, fwd_all=fwd)
    panel['flagged_weeks'] = {cc: [w for w in fwd if rc.is_flagged(panel, w, cc)]
                              for cc in range(N)}
    nfl = sum(len(v) for v in panel['flagged_weeks'].values())
    return panel, nfl


def build_bbse_countmatched_panel(bbse_panel, match_count):
    """BBSE detection panel thresholded so it fires exactly `match_count` flags
    over forward weeks (count-matched to the RLLS-at-tau panel), same recipe the
    shipped harness uses to make RLLS count-match BBSE, run in reverse."""
    R = bbse_panel['R']; Nt = bbse_panel['Nt']; row_of = bbse_panel['row_of']
    fwd = bbse_panel['fwd_all']
    cands = [R[row_of[w], cc] for w in fwd for cc in range(N)
             if Nt[row_of[w], cc] >= NMIN and np.isfinite(R[row_of[w], cc])]
    cands.sort(reverse=True)
    thr = cands[min(match_count, len(cands)) - 1]
    Rsh = R - thr + THR
    panel = dict(R=Rsh, Nt=Nt, row_of=row_of, fwd_all=fwd)
    panel['flagged_weeks'] = {cc: [w for w in fwd if rc.is_flagged(panel, w, cc)]
                              for cc in range(N)}
    nfl = sum(len(v) for v in panel['flagged_weeks'].values())
    return panel, nfl, thr


# --------------------------------------------------------------------------- #
# Workers (identical to medic_fullrlls_maintenance)
# --------------------------------------------------------------------------- #
def medic_worker(pack, Xval, yval, max_iter, use_prior=True):
    w, Xb, yb, Xe, ye = pack['w'], pack['Xb'], pack['yb'], pack['Xe'], pack['ye']
    clf = LP.fit_lr(Xb, yb, balanced=True, max_iter=max_iter)
    if not use_prior:
        return w, float(LP.eval_with_prior(clf, Xe, ye))     # no logit adjustment
    pis = LP._prior_from_counts(np.bincount(yb, minlength=N), eps=1e-6)
    pit = PE.estimate_priors(clf, Xval, yval, Xe)['rlls']
    return w, float(LP.eval_with_prior(clf, Xe, ye, pi_t=pit, pi_s=pis))


def medic_worker_bbseprior(pack, Xval, yval, max_iter):
    """MEDIC head + BBSE-hard current-week prior (BBSE both stages)."""
    w, Xb, yb, Xe, ye = pack['w'], pack['Xb'], pack['yb'], pack['Xe'], pack['ye']
    clf = LP.fit_lr(Xb, yb, balanced=True, max_iter=max_iter)
    pis = LP._prior_from_counts(np.bincount(yb, minlength=N), eps=1e-6)
    pit = LP.bbse_target_prior(clf, Xval, yval, Xe, clf.classes_.astype(int))
    return w, float(LP.eval_with_prior(clf, Xe, ye, pi_t=pit, pi_s=pis))


def flat_worker(pack, max_iter):
    w, Xb, yb, Xe, ye = pack['w'], pack['Xb'], pack['yb'], pack['Xe'], pack['ye']
    clf = LP.fit_lr(Xb, yb, balanced=True, max_iter=max_iter)
    return w, float(LP.eval_with_prior(clf, Xe, ye))


def run_parallel(worker, packs, n_jobs, *wargs):
    res = Parallel(n_jobs=n_jobs, backend='loky')(delayed(worker)(p, *wargs) for p in packs)
    return {w: v for w, v in res}


def pack_targeted(panel, weeks, ctx, K=rc.K):
    return [MF.pack_of(rc.prep_targeted(panel, w, ctx['bank_f'], ctx['bank_idx'],
                                        ctx['src_by_class'], K=K, seed=rc.SEL_SEED))
            for w in weeks]


def pack_targeted_windowed(panel, weeks, ctx, W):
    packs = []
    for w in weeks:
        fw = {cc: [u for u in panel['flagged_weeks'][cc] if u > w - W]
              for cc in range(N)}
        wp = dict(panel, flagged_weeks=fw)
        packs.append(MF.pack_of(rc.prep_targeted(wp, w, ctx['bank_f'], ctx['bank_idx'],
                                                 ctx['src_by_class'], seed=rc.SEL_SEED)))
    return packs


# ---- warm-start head (verbatim from ablation_arms.run_warm) ------------------
def src_means(ctx):
    se, sl = ctx['src_emb'], ctx['src_lab']
    M = np.tile(se.mean(0), (N, 1)).astype(np.float64)
    for c in np.unique(sl):
        M[int(c)] = se[sl == c].mean(0)
    return M


def pad_all_classes(Xb, yb, M):
    present = set(int(c) for c in np.unique(yb))
    missing = [c for c in range(N) if c not in present]
    if not missing:
        return Xb, yb
    return (np.vstack([Xb, M[missing]]), np.concatenate([yb, np.array(missing, dtype=yb.dtype)]))


def run_warm(packs, M, Xval, yval, n_iter):
    warm = LogisticRegression(warm_start=True, max_iter=n_iter, C=1.0,
                              class_weight='balanced', solver='lbfgs', n_jobs=1)
    out = {}
    for pk in packs:
        w = pk['w']
        Xb, yb = pk['Xb'].astype(np.float64), pk['yb']
        Xe, ye = pk['Xe'].astype(np.float64), pk['ye']
        pis = LP._prior_from_counts(np.bincount(yb, minlength=N), eps=1e-6)
        Xp, yp = pad_all_classes(Xb, yb, M)
        warm.fit(Xp, yp)
        pit = PE.estimate_priors(warm, Xval, yval, Xe)['rlls']
        out[w] = float(LP.eval_with_prior(warm, Xe, ye, pi_t=pit, pi_s=pis))
    return out


# ---- detector-value helpers (from detector_value_experiments) ---------------
def prep_flat_sched(panel, w, src_X, src_lab, budget_by_week, head_cap=rc.HEAD_CAP,
                    sel_seed=rc.SEL_SEED, head_seed=rc.HEAD_SEED):
    emb_e, lab_e = jr.load_week(w)
    rng = np.random.default_rng(head_seed)
    Xb, yb = [], []
    for cc in np.unique(src_lab):
        ii = np.where(src_lab == cc)[0]
        ii = ii[rng.choice(len(ii), min(head_cap, len(ii)), replace=False)]
        Xb.append(src_X[ii]); yb.append(np.full(len(ii), cc))
    for u in range(REF + 1, w):
        b = int(budget_by_week.get(u, 0))
        if b <= 0:
            continue
        e_u, l_u = jr.load_week(u)
        srng = np.random.default_rng(sel_seed * 100000 + u)
        buy = srng.choice(len(e_u), min(b, len(e_u)), replace=False)
        Xb.append(e_u[buy].astype(np.float32)); yb.append(l_u[buy].astype(np.int64))
    b = int(budget_by_week.get(w, 0))
    held = np.zeros(len(emb_e), bool)
    if b > 0:
        srng = np.random.default_rng(sel_seed * 100000 + w)
        buy = srng.choice(len(emb_e), min(b, len(emb_e)), replace=False)
        held[buy] = True
        Xb.append(emb_e[buy].astype(np.float32)); yb.append(lab_e[buy].astype(np.int64))
    return rc._finalize(w, Xb, yb, emb_e, lab_e, held, None)


def targeted_labels_per_week(panel, fwd_weeks, K):
    per_wk = {}
    for u in fwd_weeks:
        _, _, _, _, shots = rc.eval_split(panel, u, K=K, seed=rc.SEL_SEED)
        per_wk[u] = int(sum(len(s) for s in shots.values()))
    return per_wk


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--quick', action='store_true')
    ap.add_argument('--n_jobs', type=int, default=16)
    ap.add_argument('--head_max_iter', type=int, default=200)
    args = ap.parse_args()
    weeks = [42, 48] if args.quick else list(range(17, 53))
    eval_weeks = [42, 48] if args.quick else list(range(FQ, 53))
    fwd_weeks = list(range(REF + 1, 53))

    print(f'[cfg] tau={TAU} REF={REF} weeks {weeks[0]}..{weeks[-1]} FQ {FQ}..52 inf={INFDIR}', flush=True)
    print('[ctx] bank + BBSE panel ...', flush=True)
    ctx = rc.build_context(quick=False)
    bbse = ctx['panel']
    nbbse = sum(len(bbse['flagged_weeks'][cc]) for cc in range(N))
    rpanel, nrlls = build_rlls_tau_panel(bbse, TAU)
    bpanel, nbmatch, bthr = build_bbse_countmatched_panel(bbse, nrlls)
    print(f'[flags] BBSE-default={nbbse}  RLLS@tau{TAU}={nrlls}  '
          f'BBSE-countmatched={nbmatch} (thr={bthr:.4f})', flush=True)

    # RLLS validation split (rng 7, <=80/class) -- identical recipe everywhere.
    src, slab = ctx['src_emb'], ctx['src_lab']
    rng = np.random.default_rng(7); vm = np.zeros(len(slab), bool)
    for cc in np.unique(slab):
        ii = np.where(slab == cc)[0]
        vm[ii[rng.choice(len(ii), min(80, len(ii)), replace=False)]] = True
    Xval, yval = src[vm].astype(np.float32), slab[vm].astype(np.int64)

    def fqm(cur):
        v = [cur[w] for w in eval_weeks if w in cur]
        return float(np.mean(v)) if v else float('nan')

    # ===================================================================== #
    # PART A: Table IV component ablation @ tau=0.10
    # ===================================================================== #
    arms = {}

    # (0) FULL MEDIC-narrow -- SANITY ANCHOR (must be ~0.773)
    t0 = time.time()
    mpacks = pack_targeted(rpanel, weeks, ctx, K=KSHOTS)
    arms['full'] = run_parallel(medic_worker, mpacks, args.n_jobs, Xval, yval,
                                args.head_max_iter, True)
    fq_full = fqm(arms['full'])
    print(f'[full  ] FQ={fq_full:.4f}  ({time.time()-t0:.0f}s)', flush=True)
    if not args.quick and KSHOTS == 2 and abs(fq_full - 0.728) > 0.006:
        print(f'[FATAL] anchor {fq_full:.4f} != 0.728 (|d|>0.006). Aborting.', flush=True)
        # still dump what we have for inspection
        OUT_ABL.parent.mkdir(parents=True, exist_ok=True)
        json.dump(dict(ABORTED=True, fq_full=fq_full, tau=TAU, n_flags_rlls=int(nrlls)),
                  open(OUT_ABL, 'w'), indent=2)
        sys.exit(1)

    # (1) - prior correction (RLLS detect kept, no logit adjustment) -> reuse mpacks
    t0 = time.time()
    arms['no_prior'] = run_parallel(medic_worker, mpacks, args.n_jobs, Xval, yval,
                                    args.head_max_iter, False)
    print(f'[noprior] FQ={fqm(arms["no_prior"]):.4f}  ({time.time()-t0:.0f}s)', flush=True)

    # (2) windowed 5 weeks (not accumulated)
    t0 = time.time()
    wpacks = pack_targeted_windowed(rpanel, weeks, ctx, 5)
    arms['windowed5'] = run_parallel(medic_worker, wpacks, args.n_jobs, Xval, yval,
                                     args.head_max_iter, True)
    del wpacks
    print(f'[window5] FQ={fqm(arms["windowed5"]):.4f}  ({time.time()-t0:.0f}s)', flush=True)

    # (3) BBSE both stages: BBSE-countmatched detection + BBSE-hard prior
    t0 = time.time()
    bpacks = pack_targeted(bpanel, weeks, ctx, K=KSHOTS)
    arms['bbse_both'] = run_parallel(medic_worker_bbseprior, bpacks, args.n_jobs,
                                     Xval, yval, args.head_max_iter)
    del bpacks
    print(f'[bbse_bo] FQ={fqm(arms["bbse_both"]):.4f}  ({time.time()-t0:.0f}s)', flush=True)

    # (4) K=1 label per flag
    t0 = time.time()
    k1packs = pack_targeted(rpanel, weeks, ctx, K=1)
    arms['K1'] = run_parallel(medic_worker, k1packs, args.n_jobs, Xval, yval,
                              args.head_max_iter, True)
    del k1packs
    print(f'[K1     ] FQ={fqm(arms["K1"]):.4f}  ({time.time()-t0:.0f}s)', flush=True)

    # (5) warm-started refit (30 iters/wk)
    t0 = time.time()
    M = src_means(ctx)
    arms['warm30'] = run_warm(mpacks, M, Xval, yval, 30)
    print(f'[warm30 ] FQ={fqm(arms["warm30"]):.4f}  ({time.time()-t0:.0f}s)', flush=True)

    # ===================================================================== #
    # PART B: detector-value decomposition @ tau=0.10
    # (K=10 narrow yearly total, uniform-const vs uniform-timing-matched)
    # ===================================================================== #
    NW = len(fwd_weeks)
    per_wk = targeted_labels_per_week(rpanel, fwd_weeks, KSHOTS)
    yearly = int(sum(per_wk.values()))
    B_const = max(1, round(yearly / NW))
    print(f'[DV] K=2 yearly={yearly}  /wk={yearly/NW:.1f}  B_const={B_const}', flush=True)

    # narrow (already have per-week arms['full'] on eval_weeks)
    dv_narrow = fq_full
    # uniform timing-matched: per-week budget = narrow's actual buys that week
    t0 = time.time()
    sched = {u: per_wk.get(u, 0) for u in fwd_weeks}
    smpacks = [MF.pack_of(prep_flat_sched(bbse, w, ctx['src_emb'], ctx['src_lab'], sched))
               for w in eval_weeks]
    dv_matched = float(np.mean([v for _, v in
                     run_parallel(flat_worker, smpacks, args.n_jobs, args.head_max_iter).items()]))
    del smpacks
    # uniform constant rate
    cmpacks = [MF.pack_of(rc.prep_flat(bbse, w, ctx['src_emb'], ctx['src_lab'], budget=B_const))
               for w in eval_weeks]
    dv_const = float(np.mean([v for _, v in
                   run_parallel(flat_worker, cmpacks, args.n_jobs, args.head_max_iter).items()]))
    del cmpacks
    total_val = dv_narrow - dv_const
    temporal_val = dv_matched - dv_const
    within_val = dv_narrow - dv_matched
    print(f'[DV] narrow={dv_narrow:.4f} matched={dv_matched:.4f} const={dv_const:.4f}  '
          f'total={total_val:+.4f} temporal={temporal_val:+.4f} within={within_val:+.4f}  '
          f'({time.time()-t0:.0f}s)', flush=True)

    # ===================================================================== #
    # PART C: uniform budget sweep -> crossover where uniform reaches 0.773
    # ===================================================================== #
    Bgrid = [400, 700] if args.quick else [250, 400, 550, 700, 850, 1000, 1300, 1700, 2200]
    uniform = {}
    for B in Bgrid:
        t0 = time.time()
        up = [MF.pack_of(rc.prep_flat(bbse, w, ctx['src_emb'], ctx['src_lab'], budget=B))
              for w in eval_weeks]
        f1 = float(np.mean([v for _, v in
                   run_parallel(flat_worker, up, args.n_jobs, args.head_max_iter).items()]))
        uniform[B] = f1
        print(f'[uniform B={B:5d}] FQ={f1:.4f}  ({time.time()-t0:.0f}s)', flush=True)

    def uniform_labels_to_reach(target):
        pts = sorted(uniform.items())
        if pts[0][1] >= target:
            return float(pts[0][0])
        for (b0, f0), (b1, f1) in zip(pts, pts[1:]):
            if f0 < target <= f1:
                frac = (target - f0) / (f1 - f0) if f1 > f0 else 1.0
                return float(b0 + frac * (b1 - b0))
        return None
    xover_uniform = uniform_labels_to_reach(fq_full)

    # ---- write outputs -------------------------------------------------- #
    fq = {k: fqm(v) for k, v in arms.items()}
    ablation = dict(
        protocol='FQ 41-52, all-180 macro-F1, W16 source, cold balanced LR + RLLS prior; '
                 'buys held out. tau=0.10 label-free operating point on R_rlls '
                 '(Rsh=R-0.10+THR). NEW wk16 backbone (clip+mask), inf=%s.' % INFDIR,
        tau=TAU, n_flags_rlls=int(nrlls), n_flags_bbse_countmatched=int(nbmatch),
        bbse_countmatch_thr=float(bthr), weeks=weeks, eval_weeks=eval_weeks,
        full_medic_narrow_fq=fq_full,
        arms={
            'MEDIC-narrow (full)':
                dict(fq=fq['full'], delta_vs_full=0.0),
            '- prior correction (RLLS detect, no logit adj)':
                dict(fq=fq['no_prior'], delta_vs_full=fq['no_prior'] - fq_full),
            'labels windowed 5wk (not accumulated)':
                dict(fq=fq['windowed5'], delta_vs_full=fq['windowed5'] - fq_full),
            'BBSE both stages (detect + prior)':
                dict(fq=fq['bbse_both'], delta_vs_full=fq['bbse_both'] - fq_full),
            f'K=1 label per flag (vs K={KSHOTS})':
                dict(fq=fq['K1'], delta_vs_full=fq['K1'] - fq_full),
            'warm-started refit (30 iters/wk)':
                dict(fq=fq['warm30'], delta_vs_full=fq['warm30'] - fq_full),
        },
        per_week={k: {str(w): v[w] for w in weeks if w in v} for k, v in arms.items()},
    )
    OUT_ABL.parent.mkdir(parents=True, exist_ok=True)
    json.dump(ablation, open(OUT_ABL, 'w'), indent=2)
    print(f'[json] -> {OUT_ABL}', flush=True)

    dv = dict(
        protocol=ablation['protocol'], tau=TAU, n_flags_rlls=int(nrlls),
        eval_weeks=eval_weeks, n_forward_weeks=NW,
        K=KSHOTS, yearly_total=yearly, labels_per_week=yearly / NW, B_const=B_const,
        narrow_fq=dv_narrow, uniform_matched_fq=dv_matched, uniform_const_fq=dv_const,
        total_detector_value=total_val,
        temporal_gating_value=temporal_val,
        within_week_alloc_value=within_val,
        uniform_budget_sweep={str(b): f for b, f in uniform.items()},
        crossover_uniform_labels_per_week_to_reach_full=xover_uniform,
        narrow_labels_per_week=yearly / NW,
        crossover_multiplier=(xover_uniform / (yearly / NW)) if xover_uniform else None,
    )
    json.dump(dv, open(OUT_DV, 'w'), indent=2)
    print(f'[json] -> {OUT_DV}', flush=True)

    # ---- console summary ------------------------------------------------ #
    print('\n==== Table IV @ tau=0.10 (FQ 41-52 all-180 macro-F1) ====')
    print(f'  {"MEDIC-narrow FULL":45s} {fq_full:.4f}   (anchor, expect ~0.773)')
    for name, d in ablation['arms'].items():
        if name.startswith('MEDIC-narrow'):
            continue
        print(f'  {name:45s} {d["fq"]:.4f}   d={d["delta_vs_full"]:+.4f}')
    print(f'\n  narrow labels/yr @tau0.10 (K=10): {yearly}  (/wk {yearly/NW:.1f})')
    print('\n==== Detector value @ tau=0.10 ====')
    print(f'  total   (narrow - uniform_const)  = {total_val:+.4f}')
    print(f'  temporal(uniform_matched - const) = {temporal_val:+.4f}')
    print(f'  within  (narrow - uniform_matched)= {within_val:+.4f}')
    print(f'\n  uniform crosses full(0.773) at ~{xover_uniform} labels/wk'
          if xover_uniform else '\n  uniform never reaches full in the swept grid')


if __name__ == '__main__':
    main()
