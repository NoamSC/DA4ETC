#!/usr/bin/env python
"""
Labeling-cost-per-year comparison ("the big table of the things that matter")
=============================================================================

On CESNET-TLS-Year22 (Week-16 reference, forward weeks 17-52), we ask the single
operationally honest question: *to keep the 180-class catalogue healthy over one
year, how many target labels does each maintenance strategy spend?*

We reuse the EXACT per-(class,week) panel of the Sec. VI isolation ablation
(figs/isolation_w16/isolation_scores_cache.npz): per-class true F1, reference F1,
sample counts, and the three detectors' scores (ours = BBSE-corrected entropy
residual; naive = uncorrected; MFWDD = feature-weighted embedding drift).

Ground truth (identical to the isolation ablation):
  degraded(c,t)  iff  f1_ref(c) - f1_true(c,t) > DELTA_DEG  and  Ntrue >= N_MIN
  healthy(c,t)   iff  f1_ref(c) - f1_true(c,t) <= EPS_HEALTHY
A *degradation episode* for class c = a maximal run of consecutive evaluable weeks
in which c is degraded.  A repair (prototype recompute) at the episode onset fixes
the class for the rest of that episode, so EACH EPISODE costs K labels exactly once
-- persistence is free.  False alarms recur weekly (a healthy class wrongly flagged
must be checked every week it trips), so they are counted per class-week.

Strategies compared (all normalised to a 52-week year):
  * UDA / TTA (DANN, TENT, CoTTA, AdaBN): 0 target labels (and <=0 accuracy).
  * Periodic full retrain: R retrains/yr x FULL_RETRAIN labels.
  * Global-detector-triggered retrain (e.g. MFWDD): a global drift detector
    cannot reliably isolate WHICH class broke (per-class AUROC ~0.72 vs ours
    ~0.88; at ours' recall it would false-flag ~70% of healthy classes, and its
    per-class recall caps at ~0.62 because the embedding-drift statistic is
    undefined on small regions).  So its only safe response to an alarm is a
    full catalogue retrain.  We therefore charge it the SAME labels as a periodic
    full retrain at whatever cadence the operator picks -- the point is the
    PER-ALARM cost (a full retrain) vs ours (K labels on one class), not how
    often each fires (on a continuously drifting stream both fire constantly).
  * Ours (BBSE monitor + few-shot repair): K labels per detected episode plus
    K labels per false alarm.  recall and bleed read at ours' operating point.

Outputs:  results/labeling_cost/labeling_cost_per_year.json  +  a printed table.
"""
import argparse, json, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, '.')

DELTA_DEG   = 0.15
EPS_HEALTHY = 0.05
N_MIN       = 30
WEEKS_YEAR  = 52
# Ours' mean-F1 is computed by substituting the MEASURED per-class post-repair F1 of
# every monitor-flagged-and-degraded class INTO THE SAME softmax isolation panel the
# other strategies use (operational hybrid: softmax head for healthy classes, NCM
# few-shot repair for the broken ones). The per-(class,week) repair F1 comes from the
# all-flagged joint-repair run (results/repair/joint_repair_allflagged_v01: 124 classes
# repaired, ~48/week, stable classes +0.011 -> no cumulative poaching). NOT the
# NCM-180-space +0.0405 lift, which lives on a different (lower) base than the panel.
ALLFLAGGED_METRICS = 'results/repair/joint_repair_allflagged_v01/metrics.json'
DATASET_ROOT = '/home/anatbr/dataset/CESNET-TLS-Year22_v2'
# Frozen Week-16 source inference (per-class predictions) -> overall-accuracy panel.
# Accuracy is computed in RECALL space (per-class TP/support), the SAME space as the
# repair's measured `after_ncm_recall`, so the ours-accuracy substitution never mixes
# metric spaces. Averaged per-week (macro over weeks) to match the macro-F1 column.
INFERENCE_DIR = 'results/inference_auditfix/week_16_vanilla_bs64'
# Fallback (if the all-flagged run is absent): the 3 measured teleporters.
REPAIRED_F1_FALLBACK = {49: 0.86, 57: 0.88, 140: 0.43}
# Full-catalogue retrain label budget (Week-16 train.parquet, ~46k/class x 180).
PER_CLASS_RETRAIN = 46_000
N_CLASSES         = 180
FULL_RETRAIN      = PER_CLASS_RETRAIN * N_CLASSES        # ~8.26M


def episodes_per_class(deg, present):
    """List of episode lengths per class = maximal runs of degraded evaluable weeks."""
    n_ep = 0
    classes_hit = 0
    for c in range(deg.shape[1]):
        idx = np.where(present[:, c])[0]
        if len(idx) == 0:
            continue
        seq = deg[idx, c].astype(int)
        runs, run = [], 0
        for v in seq:
            if v:
                run += 1
            elif run > 0:
                runs.append(run); run = 0
        if run > 0:
            runs.append(run)
        n_ep += len(runs)
        if runs:
            classes_hit += 1
    return n_ep, classes_hit


def decay_curve(F1_true, f1_ref, present):
    """macro-F1 as a function of age = weeks since (re)training. age 0 = reference."""
    ref = float(np.nanmean(f1_ref[np.isfinite(f1_ref) & (f1_ref > 0)]))
    ages, macro = [0], [ref]
    for t in range(F1_true.shape[0]):
        ages.append(t + 1)
        macro.append(float(np.nanmean(F1_true[t][present[t]])))
    return np.array(ages), np.array(macro)


def mean_f1_at_cadence(ages, macro, period_wk, horizon):
    """mean macro-F1 over `horizon` deployed weeks if retrained every `period_wk` weeks.
    Week w has age (w % period_wk)+1, so the first deployed week after a retrain is
    age 1 (never age 0, the reference week, which is not a deployed week).
    IDEALISED: every retrain recovers to ~peak and re-decays along the same week-16
    forward-drift shape -- optimistic for the retrain strategies."""
    amax = ages.max()
    return float(np.mean([np.interp(min((w % period_wk) + 1, amax), ages, macro)
                          for w in range(horizon)]))


def _panel_mean(F, present):
    wk = [np.nanmean(F[t][present[t]]) for t in range(F.shape[0]) if present[t].sum() > 0]
    return float(np.mean(wk))


def load_allflagged_repair():
    """{(class_idx, week): post-repair NCM F1} for every flagged, non-false-alarm class
    from the all-flagged joint-repair run. None if unavailable."""
    if not Path(ALLFLAGGED_METRICS).exists():
        return None
    try:
        sys.path.insert(0, '.')
        from data_utils.cesnet_labels import load_label_mapping
        name2idx, _ = load_label_mapping(Path(DATASET_ROOT))   # name -> idx
    except Exception:
        return None
    H = json.load(open(ALLFLAGGED_METRICS)).get('repaired_class_history', {})
    rep = {}
    for name, entries in H.items():
        idx = name2idx.get(name)
        if idx is None:
            continue
        for e in entries:
            if e.get('is_false_alarm'):
                continue
            f1 = e['after_ncm_f1']['mean'] if isinstance(e['after_ncm_f1'], dict) else e['after_ncm_f1']
            rep[(int(idx), int(e['week']))] = f1
    return rep or None


def ours_panel_meanf1(F1_true, drop, present, week_nums_fwd, deploy_if_helps=True):
    """ours' mean macro-F1 in the SAME softmax panel space: the deployed hybrid serves
    healthy classes with the softmax head and every flagged-and-degraded class with its
    MEASURED few-shot repair F1 (all-flagged joint-repair run). deploy_if_helps=True
    keeps a repair only where it beats the current model (the K labels let the operator
    verify); False deploys every repair (conservative floor). Falls back to the 3
    measured teleporters if the all-flagged run is absent."""
    rep = load_allflagged_repair()
    F = F1_true.copy()
    if rep is not None:
        for t, w in enumerate(week_nums_fwd):
            for c in range(F.shape[1]):
                if present[t, c] and np.isfinite(drop[t, c]) and drop[t, c] > DELTA_DEG \
                   and (c, int(w)) in rep:
                    v = rep[(c, int(w))]
                    F[t, c] = max(F[t, c], v) if deploy_if_helps else v
        return _panel_mean(F, present), 'all-flagged'
    for c, rf in REPAIRED_F1_FALLBACK.items():
        for t in range(F.shape[0]):
            if present[t, c] and np.isfinite(drop[t, c]) and drop[t, c] > DELTA_DEG:
                F[t, c] = max(F[t, c], rf)
    return _panel_mean(F, present), '3-teleporter-fallback'


def load_repaired_recall():
    """{(class_idx, week): post-repair NCM recall} for flagged, non-false-alarm classes.
    Recall (not F1) so the ours-accuracy substitution stays in accuracy space."""
    if not Path(ALLFLAGGED_METRICS).exists():
        return {}
    try:
        from data_utils.cesnet_labels import load_label_mapping
        name2idx, _ = load_label_mapping(Path(DATASET_ROOT))
    except Exception:
        return {}
    H = json.load(open(ALLFLAGGED_METRICS)).get('repaired_class_history', {})
    rep = {}
    for name, entries in H.items():
        idx = name2idx.get(name)
        if idx is None:
            continue
        for e in entries:
            if e.get('is_false_alarm'):
                continue
            r = e['after_ncm_recall']
            rep[(int(idx), int(e['week']))] = r['mean'] if isinstance(r, dict) else r
    return rep


def _per_class_tp_n(inference_dir, week, n_classes):
    """(TP, N) over n_classes from a frozen-inference week file; (None, None) if absent."""
    f = Path(inference_dir) / f'WEEK-2022-{int(week):02d}.npz'
    if not f.exists():
        return None, None
    d = np.load(f)
    t, p = d['true_labels'], d['pred_labels']
    TP = np.zeros(n_classes); N = np.zeros(n_classes)
    for c in range(n_classes):
        m = t == c
        N[c] = m.sum()
        if N[c] > 0:
            TP[c] = (p[m] == c).sum()
    return TP, N


def accuracy_panel(inference_dir, week_nums_fwd, present, f1_ref, n_classes, reference_week):
    """Frozen overall-accuracy panel from per-class predictions. Returns
    (TP[t,c], N[t,c], acc_ref, acc_week[t]) where acc_ref is the in-distribution
    source-week accuracy (decay age 0) and acc_week is per-forward-week present-masked
    overall accuracy. None if the inference dir is unavailable."""
    if not Path(inference_dir).exists():
        return None
    TPr, Nr = _per_class_tp_n(inference_dir, reference_week, n_classes)
    if TPr is None:
        return None
    presR = (Nr >= N_MIN) & np.isfinite(f1_ref) & (f1_ref > 0)
    acc_ref = float(TPr[presR].sum() / max(Nr[presR].sum(), 1))
    n_fwd = len(week_nums_fwd)
    TP = np.zeros((n_fwd, n_classes)); N = np.zeros((n_fwd, n_classes))
    acc_week = np.full(n_fwd, np.nan)
    for t, w in enumerate(week_nums_fwd):
        a, b = _per_class_tp_n(inference_dir, w, n_classes)
        if a is None:
            continue
        TP[t], N[t] = a, b
        m = present[t]
        if N[t][m].sum() > 0:
            acc_week[t] = TP[t][m].sum() / N[t][m].sum()
    return TP, N, acc_ref, acc_week


def ours_panel_acc(TP, N, drop, present, week_nums_fwd, R_corr, thr):
    """ours' mean overall accuracy (per-week-averaged): the deployed hybrid serves every
    flagged-and-degraded class (detector score R_corr>thr) with its MEASURED post-repair
    recall, all others with the frozen head. deploy-if-helps (max). Same panel as F1."""
    rep = load_repaired_recall()
    TPm = TP.copy()
    for t, w in enumerate(week_nums_fwd):
        for c in range(TPm.shape[1]):
            if present[t, c] and np.isfinite(drop[t, c]) and drop[t, c] > DELTA_DEG \
               and R_corr[t, c] > thr and (c, int(w)) in rep:
                TPm[t, c] = max(TPm[t, c], rep[(c, int(w))] * N[t, c])
    aw = [TPm[t][present[t]].sum() / N[t][present[t]].sum()
          for t in range(TPm.shape[0]) if N[t][present[t]].sum() > 0]
    return float(np.mean(aw))


def mean_acc_at_cadence(acc_ref, acc_week, period_wk):
    """Idealised retrain mean accuracy: same age=(w%period)+1 interpolation as macro-F1,
    over the accuracy decay curve (age 0 = acc_ref = in-distribution Week-16 peak)."""
    ages = np.array([0] + [t + 1 for t in range(len(acc_week))])
    curve = np.array([acc_ref] + [a if np.isfinite(a) else acc_ref for a in acc_week])
    amax = ages.max()
    return float(np.mean([np.interp(min((w % period_wk) + 1, amax), ages, curve)
                          for w in range(len(acc_week))]))


def ours_operating_point(R_corr, deg, healthy, present, thr):
    """(recall over degraded cells, natural bleed over healthy cells) at threshold thr."""
    flagged = (R_corr > thr) & present
    rec = float((flagged & deg).sum() / max(deg.sum(), 1))
    bleed = float((flagged & healthy).sum() / max(healthy.sum(), 1))
    return rec, bleed


def thr_for_recall(R_corr, deg, present, target_recall):
    """Highest threshold whose recall over degraded cells is >= target (precision side)."""
    pos = R_corr[deg & present]
    pos = pos[np.isfinite(pos)]
    n_pos = int(deg.sum())
    if len(pos) == 0 or n_pos == 0:
        return np.inf
    best_thr, best_err = np.inf, 1e9
    for thr in np.unique(pos):
        rec = (pos > thr).sum() / n_pos
        err = abs(rec - target_recall)
        if err < best_err:
            best_err, best_thr = err, float(thr)
    return best_thr


def mfwdd_retrain_cadence(S_mfwdd, present, yr, n_sigmas=(0.5, 1.0, 1.5, 2.0)):
    """MFWDD as a GLOBAL weekly drift detector: per-week mean drift over evaluable
    classes; a retrain is triggered on each rising crossing of a healthy baseline
    (calmest 6 forward weeks + n_sigma). The count is THRESHOLD-DEPENDENT, so we
    return the full range across n_sigmas (report as 'order 5-10x/yr', not a crisp
    point) plus the n_sigma=1 central value."""
    g = []
    for t in range(S_mfwdd.shape[0]):
        m = present[t] & np.isfinite(S_mfwdd[t])
        g.append(float(np.mean(S_mfwdd[t][m])) if m.sum() else np.nan)
    g = np.array(g)
    base = np.sort(g[np.isfinite(g)])[:6]
    out = {}
    for ns in n_sigmas:
        thr = base.mean() + ns * base.std()
        fired = g > thr
        edges = int(np.sum(fired[1:] & ~fired[:-1])) + (1 if fired[0] else 0)
        out[ns] = edges * yr
    return out, base.mean() + 1.0 * base.std()


def threshold_at_recall(scores, gt_pos_mask, present, target_recall):
    """Threshold achieving recall closest to target over evaluable degraded cells.
    Recall is measured exactly as (flagged & degraded)/degraded with strict '>'."""
    pos = scores[gt_pos_mask & present]
    pos = pos[np.isfinite(pos)]
    n_pos = int(gt_pos_mask.sum())
    if len(pos) == 0 or n_pos == 0:
        return np.inf, 0.0
    cand = np.unique(pos)
    best_thr, best_err = np.inf, 1e9
    for thr in cand:
        rec = float((pos > thr).sum() / n_pos)
        err = abs(rec - target_recall)
        if err < best_err:
            best_err, best_thr = err, thr
    rec = float((pos > best_thr).sum() / n_pos)
    return float(best_thr), rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cache', default='figs/isolation_w16/isolation_scores_cache.npz')
    ap.add_argument('--metrics', default='figs/isolation_w16/isolation_metrics_fwd.json',
                    help="canonical operating points (recall / natural_bleed) from the "
                         "Sec. VI isolation ablation -- used verbatim for consistency")
    ap.add_argument('--reference_week', type=int, default=16)
    ap.add_argument('--target_recall', type=float, default=0.78,
                    help="shared detection recall for the MFWDD firing analysis")
    ap.add_argument('--K', type=int, nargs='+', default=[10, 50],
                    help="few-shot labels per flagged class")
    ap.add_argument('--periodic', type=int, nargs='+', default=[1, 4, 12],
                    help="reference periodic-retrain schedules per year")
    ap.add_argument('--inference_dir', default=INFERENCE_DIR,
                    help="frozen source per-class predictions, for the accuracy column")
    ap.add_argument('--allflagged_metrics', default=ALLFLAGGED_METRICS,
                    help="all-flagged joint-repair metrics.json for this source week "
                         "(supplies the measured post-repair F1/recall for ours' rows)")
    ap.add_argument('--output_name', default='labeling_cost_per_year.json',
                    help="output JSON filename (set per source week to avoid clobber)")
    ap.add_argument('--lean_recall', type=float, default=0.55,
                    help="target degradation recall for the LEAN (higher-threshold, "
                         "fewer-false-alarms) operating point; its labels/F1/acc are "
                         "computed from the panel at the matching threshold")
    ap.add_argument('--lean_K', type=int, default=10,
                    help="few-shot labels per class for the lean operating point")
    ap.add_argument('--output_dir', default='results/labeling_cost')
    args = ap.parse_args()
    # source-week-specific repair metrics (Week-16 default; Week-1 via --allflagged_metrics).
    # load_allflagged_repair / load_repaired_recall read this module global.
    globals()['ALLFLAGGED_METRICS'] = args.allflagged_metrics

    z = np.load(args.cache, allow_pickle=True)
    wn = z['week_nums']
    fwd = wn > args.reference_week
    wnf = wn[fwd]
    F1t = z['F1_true'][fwd]
    Nt  = z['Ntrue'][fwd]
    f1ref = z['f1_ref']
    R_corr  = z['R_corr'][fwd]     # ours
    S_mfwdd = z['S_mfwdd'][fwd]    # MFWDD
    n_fwd = len(wnf)
    yr = WEEKS_YEAR / n_fwd        # per-year scale factor

    # present mask identical to the isolation ablation (Ntrue>=N_MIN & f1_ref>0)
    present = (Nt >= N_MIN) & np.isfinite(f1ref)[None, :] & (f1ref[None, :] > 0)
    drop = f1ref[None, :] - F1t
    deg     = present & np.isfinite(drop) & (drop > DELTA_DEG)
    healthy = present & np.isfinite(drop) & (drop <= EPS_HEALTHY)

    n_episodes, n_classes_hit = episodes_per_class(deg, present)
    deg_cw = int(deg.sum())
    heal_cw = int(healthy.sum())

    # ── ours: CANONICAL operating point from the isolation ablation ───────────
    # recall (over degraded cells) and natural_bleed (clean-calibrated per-class
    # false-alarm rate on genuinely healthy classes) are taken verbatim so the
    # labeling table is consistent with the published Sec. VI numbers.
    op = json.load(open(args.metrics))['operating_point']
    recall_ours = float(op['ours']['recall'])
    bleed_ours  = float(op['ours']['natural_bleed'])         # clean-week FA rate (4.9%)
    bleed_ours_ls = float(op['ours']['labelshift_bleed'])    # FA under benign label shift

    # repairs = detected episodes (persistence free); false alarms = per class-week.
    detected_episodes  = recall_ours * n_episodes
    fa_classweeks_ours = bleed_ours * heal_cw
    fa_classweeks_ls   = bleed_ours_ls * heal_cw             # stressed-regime FA

    # ── MFWDD diagnostics (justify "must retrain", do NOT manufacture a retrain count).
    # Its per-class recall caps at ~0.62 (statistic undefined on small regions) and at
    # the most permissive useful threshold it false-flags the majority of healthy
    # classes -- so it cannot target a repair and its only safe response is a full
    # retrain.  We therefore charge MFWDD the periodic-retrain budget (cadence chosen
    # by the operator), NOT a per-week strawman.
    thr_mf, recall_mf = threshold_at_recall(S_mfwdd, deg, present, args.target_recall)
    flagged_mf = (S_mfwdd > thr_mf) & present
    bleed_mf  = float((flagged_mf & healthy).sum() / max(healthy.sum(), 1))
    # MFWDD as a global weekly drift detector -> retrains/yr (THRESHOLD-DEPENDENT range)
    mf_range, mf_thr = mfwdd_retrain_cadence(S_mfwdd, present, yr)
    mf_retrains_yr = mf_range[1.0]                    # central (n_sigma=1) value
    mf_period_wk = max(1, int(round(WEEKS_YEAR / mf_retrains_yr)))

    # ── mean macro-F1 over the year delivered by each strategy (softmax panel) ─
    ages, macro = decay_curve(F1t, f1ref, present)
    f1_frozen = mean_f1_at_cadence(ages, macro, period_wk=n_fwd + 1, horizon=n_fwd)
    f1_ours, ours_src   = ours_panel_meanf1(F1t, drop, present, wnf, deploy_if_helps=True)
    f1_ours_floor, _    = ours_panel_meanf1(F1t, drop, present, wnf, deploy_if_helps=False)
    f1_mfwdd  = mean_f1_at_cadence(ages, macro, mf_period_wk, n_fwd)
    f1_periodic = {r: mean_f1_at_cadence(ages, macro, max(1, round(WEEKS_YEAR / r)), n_fwd)
                   for r in args.periodic}

    # ── LEAN operating point: a higher detector threshold (lower recall, far fewer
    # false alarms) -> a cheaper place to run the SAME algorithm. (The opposite, a
    # *lower* threshold, is strictly dominated here: the canonical point already
    # repairs every repairable degraded class, so dropping the threshold only adds
    # false-alarm labels at no F1 gain. The informative knob is the precision side.)
    thr_canon = float(op['ours']['thr'])
    thr_lean  = thr_for_recall(R_corr, deg, present, args.lean_recall)
    rec_lean, bleed_lean = ours_operating_point(R_corr, deg, healthy, present, thr_lean)
    det_lean = rec_lean * n_episodes
    fa_lean  = bleed_lean * heal_cw
    f1_lean, _ = ours_panel_meanf1(F1t, drop, present, wnf, deploy_if_helps=True)  # same panel
    # F1 at the lean threshold (gate substitution on detection at thr_lean):
    F_lean = F1t.copy(); rep_f1 = load_allflagged_repair()
    if rep_f1 is not None:
        for t, w in enumerate(wnf):
            for c in range(F_lean.shape[1]):
                if present[t, c] and np.isfinite(drop[t, c]) and drop[t, c] > DELTA_DEG \
                   and R_corr[t, c] > thr_lean and (c, int(w)) in rep_f1:
                    F_lean[t, c] = max(F_lean[t, c], rep_f1[(c, int(w))])
    f1_lean = _panel_mean(F_lean, present)

    # ── accuracy column (overall accuracy, per-week-averaged; recall-space repair) ──
    acc = accuracy_panel(args.inference_dir, wnf, present, f1ref, N_CLASSES, args.reference_week)
    if acc is not None:
        TP_acc, N_acc, acc_ref, acc_week = acc
        acc_frozen = float(np.nanmean(acc_week))
        acc_ours   = ours_panel_acc(TP_acc, N_acc, drop, present, wnf, R_corr, thr_canon)
        acc_lean   = ours_panel_acc(TP_acc, N_acc, drop, present, wnf, R_corr, thr_lean)
        acc_mfwdd  = mean_acc_at_cadence(acc_ref, acc_week, mf_period_wk)
        acc_periodic = {r: mean_acc_at_cadence(acc_ref, acc_week, max(1, round(WEEKS_YEAR / r)))
                        for r in args.periodic}
        acc_ceiling = acc_ref
    else:
        acc_frozen = acc_ours = acc_lean = acc_mfwdd = acc_ceiling = None
        acc_periodic = {r: None for r in args.periodic}

    out = {
        'config': dict(reference_week=args.reference_week, forward_weeks=int(n_fwd),
                       weeks=[int(w) for w in wnf], year_scale=yr,
                       target_recall=args.target_recall, DELTA_DEG=DELTA_DEG,
                       EPS_HEALTHY=EPS_HEALTHY, N_MIN=N_MIN,
                       per_class_retrain=PER_CLASS_RETRAIN, full_retrain=FULL_RETRAIN),
        'ground_truth': dict(degraded_classweeks=deg_cw, healthy_classweeks=heal_cw,
                             episodes_horizon=n_episodes, classes_degraded=n_classes_hit,
                             episodes_per_year=round(n_episodes * yr, 1),
                             classes_degraded_frac=round(n_classes_hit / N_CLASSES, 3)),
        'ours': dict(recall=recall_ours, bleed_natural=bleed_ours,
                     bleed_labelshift=bleed_ours_ls,
                     detected_episodes_per_year=round(detected_episodes * yr, 1),
                     false_alarms_per_year=round(fa_classweeks_ours * yr, 1),
                     false_alarms_per_year_labelshift=round(fa_classweeks_ls * yr, 1)),
        'mfwdd': dict(recall_cap=recall_mf, bleed_at_recall_cap=bleed_mf,
                      retrains_per_year_central=round(mf_retrains_yr, 1),
                      retrains_per_year_range={str(k): round(v, 1) for k, v in mf_range.items()},
                      retrain_period_wk=mf_period_wk, global_threshold=mf_thr,
                      note='global drift detector: cannot isolate -> full retrain per alarm; '
                           'cadence is threshold-dependent (order 5-10x/yr)'),
        'ours_lean': dict(target_recall=args.lean_recall, threshold=round(thr_lean, 4),
                          recall=round(rec_lean, 3), bleed_natural=round(bleed_lean, 4),
                          detected_episodes_per_year=round(det_lean * yr, 1),
                          false_alarms_per_year=round(fa_lean * yr, 1), K=args.lean_K,
                          note='higher-threshold precision operating point; a LOWER '
                               'threshold is dominated (adds false-alarm labels, no F1 gain)'),
        'mean_macro_f1_year': dict(
            uda_tta=round(f1_frozen, 3),          # <=0 gain; TENT/CoTTA lower
            ours=round(f1_ours, 3),               # all-flagged repair, deploy-if-helps
            ours_lean=round(f1_lean, 3),          # higher-threshold precision point
            ours_floor=round(f1_ours_floor, 3),   # deploy every repair (conservative)
            ours_source=ours_src,
            ours_lift=round(f1_ours - f1_frozen, 4),
            mfwdd_retrain_idealised=round(f1_mfwdd, 3),
            periodic_idealised={r: round(v, 3) for r, v in f1_periodic.items()},
            frozen=round(f1_frozen, 3), retrain_ceiling=round(float(macro[0]), 3),
            note='frozen/ours measured on the softmax isolation panel; retrain rows are '
                 'IDEALISED (recover to ~peak each retrain, week-16 decay shape)'),
        'mean_accuracy_year': (None if acc is None else dict(
            uda_tta=round(acc_frozen, 3), ours=round(acc_ours, 3),
            ours_lean=round(acc_lean, 3),
            ours_lift=round(acc_ours - acc_frozen, 4),
            mfwdd_retrain_idealised=round(acc_mfwdd, 3),
            periodic_idealised={r: round(v, 3) for r, v in acc_periodic.items()},
            frozen=round(acc_frozen, 3), retrain_ceiling=round(acc_ceiling, 3),
            note='overall accuracy, present-masked, per-week-averaged (matches the macro-F1 '
                 'column); ours substitutes measured post-repair recall, same panel; retrain '
                 'rows IDEALISED as for macro-F1')),
        'labels_per_year': {},
    }

    L = out['labels_per_year']
    L['uda_tta'] = 0
    L['mfwdd_retrain'] = int(round(mf_retrains_yr) * FULL_RETRAIN)
    for r in args.periodic:
        L[f'periodic_retrain_x{r}'] = int(r * FULL_RETRAIN)
    for K in args.K:
        actions    = detected_episodes + fa_classweeks_ours       # repairs + natural FA
        actions_ls = detected_episodes + fa_classweeks_ls         # repairs + label-shift FA
        # upper bound: charge K every degraded class-week (no persistence credit)
        ub = (deg_cw + fa_classweeks_ours)
        L[f'ours_K{K}'] = int(round((actions * yr) * K))
        L[f'ours_K{K}_labelshift_bleed'] = int(round((actions_ls * yr) * K))
        L[f'ours_K{K}_upperbound_per_classweek'] = int(round((ub * yr) * K))
        L[f'ours_K{K}_repairs_only'] = int(round((detected_episodes * yr) * K))
        L[f'ours_K{K}_fa_only'] = int(round((fa_classweeks_ours * yr) * K))
    # lean (precision) operating point labels: panel-derived recall/bleed at thr_lean
    L[f'ours_lean_K{args.lean_K}'] = int(round((det_lean + fa_lean) * yr * args.lean_K))

    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    with open(Path(args.output_dir) / args.output_name, 'w') as f:
        json.dump(out, f, indent=2)

    # ── pretty print ──────────────────────────────────────────────────────────
    print(f"\n=== CESNET-TLS-Year22  ref-wk{args.reference_week}  forward {n_fwd} wk "
          f"-> /yr x{yr:.2f} ===")
    print(f"Ground truth: {deg_cw} degraded class-weeks, {heal_cw} healthy; "
          f"{n_episodes} degradation episodes across {n_classes_hit}/{N_CLASSES} classes "
          f"(~{n_episodes*yr:.0f} episodes/yr)")
    print(f"Ours  @recall {recall_ours:.2f}: bleed {bleed_ours:.3f} (LS {bleed_ours_ls:.3f}) "
          f"-> {detected_episodes*yr:.0f} repairs/yr + {fa_classweeks_ours*yr:.0f} FA/yr")
    rng = '/'.join(f'{mf_range[s]:.0f}' for s in (0.5, 1.0, 1.5, 2.0))
    print(f"MFWDD recall caps at {recall_mf:.2f} (bleed {bleed_mf:.3f}); global drift "
          f"detector triggers {rng} retrains/yr at n_sigma=0.5/1/1.5/2 (order 5-10x/yr)")
    print(f"Mean macro-F1/yr (panel): frozen/UDA {f1_frozen:.3f} | ours {f1_ours:.3f} "
          f"(+{f1_ours-f1_frozen:.3f}; floor {f1_ours_floor:.3f}, src={ours_src}) | "
          f"MFWDD-retrain~{f1_mfwdd:.3f}(ideal) | ceiling {macro[0]:.3f}")
    print(f"\nLean (precision) point: recall {rec_lean:.2f} bleed {bleed_lean:.3f} "
          f"(thr {thr_lean:.3f}); F1 {f1_lean:.3f}"
          + (f" acc {acc_lean:.3f}" if acc is not None else ""))
    if acc is not None:
        print(f"Mean accuracy/yr: frozen/UDA {acc_frozen:.3f} | ours {acc_ours:.3f} "
              f"(+{acc_ours-acc_frozen:.3f}) | MFWDD-retrain~{acc_mfwdd:.3f}(ideal) | "
              f"ceiling {acc_ceiling:.3f}")
    print(f"\nFull retrain = {FULL_RETRAIN:,} labels (180 x {PER_CLASS_RETRAIN:,})\n")
    hdr = f"{'strategy':34s}{'labels/yr':>16s}{'x retrain':>12s}{'meanF1':>9s}{'meanAcc':>9s}"
    print(hdr); print('-' * len(hdr))
    one = FULL_RETRAIN
    f1map = {'uda_tta': f1_frozen, 'mfwdd_retrain': f1_mfwdd,
             f'ours_lean_K{args.lean_K}': f1_lean}
    accmap = ({'uda_tta': acc_frozen, 'mfwdd_retrain': acc_mfwdd,
               f'ours_lean_K{args.lean_K}': acc_lean} if acc is not None else {})
    for r, v in f1_periodic.items():
        f1map[f'periodic_retrain_x{r}'] = v
        if acc is not None:
            accmap[f'periodic_retrain_x{r}'] = acc_periodic[r]
    for K in args.K:
        f1map[f'ours_K{K}'] = f1_ours
        if acc is not None:
            accmap[f'ours_K{K}'] = acc_ours
    for k, v in L.items():
        if k.endswith('_repairs_only') or k.endswith('_fa_only') \
           or k.endswith('_labelshift_bleed') or k.endswith('_upperbound_per_classweek'):
            continue
        f1s = f"{f1map[k]:.3f}" if k in f1map else "  -  "
        accs_ = f"{accmap[k]:.3f}" if k in accmap else "  -  "
        print(f"{k:34s}{v:>16,}{v/one:>11.3%}{f1s:>9s}{accs_:>9s}")
    print()


if __name__ == '__main__':
    main()
