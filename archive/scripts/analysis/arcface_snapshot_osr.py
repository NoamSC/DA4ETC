#!/usr/bin/env python
"""
arcface_snapshot_osr.py -- "detect then repair" OSR on the ArcFace SNAPSHOT embedder.
=====================================================================================

Embedder = results/inference_auditfix/week_16_arcface_bs64 (best_model_SNAPSHOT.pth;
forward weeks 16-52). Two phases, selectable, incremental-safe JSON.

PHASE 1 -- DETECTION benchmark
  Which detector best flags DEGRADED application-weeks on the arcface-snapshot
  embedder. OSR scores (energy / maxlogit / Mahalanobis / NNDR / OpenMax / PostMax /
  NCM-disagreement) are precomputed as per-region residuals by
  scripts/analysis/osr_methods.py --arcface (cache osr_partA_cache_w16arc.npz);
  we reuse that cache (no re-inference). PLUS the EXISTING SOLUTION baselines:
  BBSE-corrected entropy residual ("ours", the paper's detector) and the
  uncorrected/naive residual (both already in the same cache).
  Ground-truth degraded app-week = f1_ref[c] - F1_true[w,c] > 0.15 with Ntrue>=30.
  Metric = AUROC over forward weeks 17-52. Rank all methods.
  NOTE: energy/maxlogit are LABEL-SHIFT-NAIVE (high raw AUROC but flag benign
  high-volume apps); reported but flagged in the writeup.

PHASE 2 -- REPAIR driven by the best OSR detector, vs existing (flat + MEDIC)
  Targeted repair via repair_core (buy K labels/flagged app-week, cold LR head
  refit on paid bank, all-180 macro-F1 P2, purchases excluded, FQ 41-52).
  Arms x K in {1,2,10}:
    flat   (existing)                 anchors K1 0.618 / K2 0.639 / K10 0.727
    MEDIC  (BBSE-flagged targeted)    anchors K1 0.646 / K2 0.653 / K10 0.670
    OSR-arcface-flagged targeted      (the new arm; energy detector, budget-matched)
  BUDGET matching: the OSR arm flags the SAME number of (week,class) pairs as BBSE
  over the forward weeks (top-N by OSR residual), so both targeted arms buy the
  same total labels and the only difference is WHICH targets each detector picks.
  Optional bonus: arcface + genuine-Maha repair head (repair_core.fit_eval_maha).

  KEY QUESTION: at LOW budget (K=1,2) where targeting beats flat, does the arcface
  OSR detector beat the BBSE detector (MEDIC)? At K=10 all targeting loses to flat.

Outputs
  results/critics/arcface_snapshot_osr.{json,md}
  figs/critics/fig_arcface_snapshot_osr.png
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve

ROOT = Path('/home/anatbr/students/noamshakedc/da4etc')
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts/analysis'))

ARC_INF_DIR = 'results/inference_auditfix/week_16_arcface_bs64'
REF_WEEK = 16
DELTA_DEG = 0.15
N_MIN = 30
EPS_HEALTHY = 0.05

OSR_CACHE = ROOT / 'results/critics/osr_partA_cache_w16arc.npz'
ISO_CACHE = ROOT / 'figs/isolation_w16/isolation_scores_cache.npz'
OUT_JSON = ROOT / 'results/critics/arcface_snapshot_osr.json'
OUT_MD = ROOT / 'results/critics/arcface_snapshot_osr.md'
OUT_FIG = ROOT / 'figs/critics/fig_arcface_snapshot_osr.png'

# methods that are label-shift-naive (raw AUROC inflated by benign volume apps)
NAIVE_METHODS = {'energy', 'maxlogit', 'maha', 'nndr', 'postmax', 'msp'}
LABELS = {
    'ours': 'BBSE residual (existing detector)',
    'naive': 'uncorrected residual (existing)',
    'msp': 'MSP', 'energy': 'energy*', 'maxlogit': 'MaxLogit*',
    'maha': 'Mahalanobis*', 'ncm_disag': 'NCM-vs-logits disagreement',
    'nndr': 'NNDR*', 'postmax': 'PostMax (EVT)*',
    'openmax': 'OpenMax (EVT) [prior]',
}


def far_at_tpr(y, sc, t=0.95):
    fpr, tpr, _ = roc_curve(y, sc)
    ok = tpr >= t
    return float(fpr[ok][0]) if ok.any() else 1.0


# ══════════════════════════════════════════════════════════════════════════
# PHASE 1 -- detection ranking (reuse osr_partA_cache_w16arc.npz)
# ══════════════════════════════════════════════════════════════════════════
def phase1():
    if not OSR_CACHE.exists():
        raise SystemExit(
            f"missing {OSR_CACHE}; run osr_methods.py --arcface --inference_dir "
            f"{ARC_INF_DIR} --reference_week 16 --suffix _w16arc first.")
    z = np.load(OSR_CACHE, allow_pickle=True)
    week_nums = z['week_nums']
    F1_true = z['F1_true']          # [36,180]
    Ntrue = z['Ntrue']             # [36,180]
    f1_ref = z['f1_ref']           # [180]
    OSR_KEYS = ['maxlogit', 'maha', 'ncm_disag', 'nndr', 'postmax']
    S = {k: z[f'S_{k}'] for k in ['ours', 'naive', 'energy', 'msp'] + OSR_KEYS}

    drop = f1_ref[None, :] - F1_true
    present = (Ntrue >= N_MIN) & np.isfinite(f1_ref)[None, :] & (f1_ref[None, :] > 0)
    gt_deg = present & (drop > DELTA_DEG)
    gt_healthy = present & (drop <= EPS_HEALTHY)
    eval_mask = gt_deg | gt_healthy

    detection = {}
    order = ['ours', 'naive', 'msp', 'energy', 'maxlogit', 'maha',
             'ncm_disag', 'nndr', 'postmax']
    for k in order:
        sc = S[k]
        m = eval_mask & np.isfinite(sc)
        y = gt_deg[m].astype(int)
        s = sc[m]
        if y.sum() == 0 or y.sum() == m.sum():
            detection[k] = dict(auroc=float('nan'), auprc=float('nan'),
                                far95=float('nan'), n_eval=int(m.sum()),
                                label_shift_naive=k in NAIVE_METHODS)
            continue
        detection[k] = dict(auroc=float(roc_auc_score(y, s)),
                            auprc=float(average_precision_score(y, s)),
                            far95=far_at_tpr(y, s, 0.95),
                            n_eval=int(m.sum()), n_pos=int(y.sum()),
                            label_shift_naive=k in NAIVE_METHODS)
    detection['openmax'] = dict(auroc=0.748, auprc=0.627, far95=0.860,
                                n_eval=None, note='from openmax_failfast.md',
                                label_shift_naive=False)

    rank = sorted([k for k in detection if np.isfinite(detection[k]['auroc'])],
                  key=lambda k: -detection[k]['auroc'])
    # best CALIBRATED (label-shift-aware) OSR method = the one we carry to Phase 2
    calibrated = [k for k in rank if k not in NAIVE_METHODS
                  and k not in ('ours', 'naive')]
    best_calibrated = calibrated[0] if calibrated else None
    best_osr_raw = next((k for k in rank if k not in ('ours', 'naive')), None)

    print("[P1] detection ranking (arcface snapshot):")
    for k in rank:
        d = detection[k]
        tag = ' [label-shift-naive]' if d.get('label_shift_naive') else ''
        print(f"    {k:12s} AUROC {d['auroc']:.3f}  FAR@95 {d['far95']:.3f}{tag}")

    return dict(
        config=dict(inference_dir=ARC_INF_DIR, reference_week=REF_WEEK,
                    delta_deg=DELTA_DEG, n_min=N_MIN,
                    forward_weeks=[int(w) for w in week_nums],
                    cache=str(OSR_CACHE)),
        ground_truth=dict(degraded=int(gt_deg.sum()),
                          healthy=int(gt_healthy.sum())),
        detection=detection, ranking=rank,
        best_calibrated_osr=best_calibrated, best_osr_raw=best_osr_raw)


# ══════════════════════════════════════════════════════════════════════════
# PHASE 2 -- targeted repair (flat / MEDIC / OSR-arcface), budget sweep
# ══════════════════════════════════════════════════════════════════════════
def _osr_flagged_weeks(osr_key, n_budget):
    """Build flagged_weeks[c] from an OSR per-(week,class) residual, budget-matched
    to the BBSE flag count: pick the top-n_budget finite (week,class) pairs by OSR
    residual (higher = more degraded), subject to the SAME class-present gate
    (Ntrue>=N_MIN) BBSE uses. Returns flagged_weeks dict keyed by class."""
    z = np.load(OSR_CACHE, allow_pickle=True)
    week_nums = z['week_nums'].astype(int)   # [36] actual week numbers 17..52
    Ntrue = z['Ntrue']
    S = z[f'S_{osr_key}']                     # [36,180]
    present = Ntrue >= N_MIN
    cand = []
    for i in range(S.shape[0]):
        for c in range(S.shape[1]):
            if present[i, c] and np.isfinite(S[i, c]):
                cand.append((S[i, c], int(week_nums[i]), c))
    cand.sort(reverse=True)                   # highest residual first
    chosen = cand[:n_budget]
    flagged = {c: [] for c in range(S.shape[1])}
    for _, w, c in chosen:
        flagged[c].append(w)
    for c in flagged:
        flagged[c] = sorted(flagged[c])
    return flagged, len(chosen)


def _make_osr_panel(rc, base_panel, osr_flagged):
    """Clone the BBSE panel but override its (week,class) flag decisions with the
    OSR-flag schedule. is_flagged() in repair_core reads R>THR & Nt>=N_MIN; we set
    R to +inf on OSR-flagged (w,c) and -inf elsewhere so is_flagged mirrors OSR,
    while keeping row_of / Nt / fwd_all identical (same class-present gate)."""
    R = np.full_like(base_panel['R'], -np.inf)
    row_of = base_panel['row_of']
    for c, weeks in osr_flagged.items():
        for w in weeks:
            if w in row_of:
                R[row_of[w], c] = np.inf
    panel = dict(base_panel)
    panel['R'] = R
    panel['flagged_weeks'] = {c: [w for w in base_panel['fwd_all']
                                  if rc.is_flagged(panel, w, c)]
                              for c in range(rc.N_CLASSES)}
    return panel


def phase2(Ks, quick, osr_key, do_maha):
    os.environ.setdefault('REPAIR_INF_DIR', ARC_INF_DIR)
    os.environ.setdefault('JR_REF_WEEK', str(REF_WEEK))
    import repair_core as rc

    ctx = rc.build_context(quick=quick)
    weeks = ctx['weeks']
    panel = ctx['panel']

    # BBSE flag budget (over the same forward weeks in the panel) -> budget-match OSR
    n_bbse = sum(len(panel['flagged_weeks'][c]) for c in range(rc.N_CLASSES))
    osr_flagged, n_osr = _osr_flagged_weeks(osr_key, n_bbse)
    osr_panel = _make_osr_panel(rc, panel, osr_flagged)
    print(f"[P2] BBSE flags={n_bbse}  OSR({osr_key}) budget-matched flags={n_osr}")

    results = {'arms': {}, 'config': dict(
        inference_dir=ARC_INF_DIR, reference_week=REF_WEEK, quick=quick,
        weeks=weeks, osr_detector=osr_key, bbse_flag_budget=int(n_bbse),
        osr_flag_budget=int(n_osr), Ks=Ks,
        anchors=dict(flat={'1': 0.618, '2': 0.639, '10': 0.727},
                     medic={'1': 0.646, '2': 0.653, '10': 0.670}))}

    for K in Ks:
        print(f"\n[P2] ===== K={K} =====")
        # Budget-MATCH flat to MEDIC at this K: total MEDIC fresh labels =
        # sum over flagged (class,week) of min(K, available_that_week in bank),
        # then flat per-week budget = round(total / n_weeks). Mirrors
        # error_decomposition_by_flagged.py (b = round(T_medic / n_weeks)).
        medic_total = 0
        for cc in range(rc.N_CLASSES):
            for u in panel['flagged_weeks'][cc]:
                ii = ctx['bank_idx'].get((u, cc))
                if ii is None or len(ii) == 0:
                    continue
                medic_total += min(K, len(ii))
        flat_budget = max(1, round(medic_total / len(weeks)))
        print(f"[P2] K={K} MEDIC fresh labels={medic_total} over {len(weeks)} "
              f"weeks -> flat budget-matched {flat_budget}/wk")

        curves = {'flat': {}, 'medic': {}, 'osr': {}}
        if do_maha:
            curves['osr_maha'] = {}
        for w in weeks:
            # flat: random buys, forgetting bank, LR head. Budget-matched to the
            # MEDIC total at THIS K (recomputed per K), NOT fixed BUDGET/week.
            pf = rc.prep_flat(panel, w, ctx['src_emb'], ctx['src_lab'],
                              budget=flat_budget, head_cap=rc.HEAD_CAP)
            curves['flat'][w] = rc.fit_eval_lr(pf)[1]

            # MEDIC: BBSE-flagged targeted, K shots/flagged (class,week), LR head
            pm = rc.prep_targeted(panel, w, ctx['bank_f'], ctx['bank_idx'],
                                  ctx['src_by_class'], K=K, head_cap=rc.HEAD_CAP)
            curves['medic'][w] = rc.fit_eval_lr(pm)[1]

            # OSR-arcface-flagged targeted, K shots/flagged (class,week), LR head
            po = rc.prep_targeted(osr_panel, w, ctx['bank_f'], ctx['bank_idx'],
                                  ctx['src_by_class'], K=K, head_cap=rc.HEAD_CAP)
            curves['osr'][w] = rc.fit_eval_lr(po)[1]

            # bonus: OSR-flagged targeted with genuine Maha head (arcface geometry)
            if do_maha:
                curves['osr_maha'][w] = rc.fit_eval_maha(po, l2norm_feats=True)[1]

            line = "  ".join(f"{a} {curves[a][w]:.3f}" for a in curves)
            print(f"  wk {w:2d}: {line}")

        arm_res = {}
        for a in curves:
            arm_res[a] = dict(
                fq=rc.fq(curves[a], weeks), whole=rc.whole(curves[a], weeks),
                per_week={str(w): curves[a][w] for w in weeks})
        results['arms'][str(K)] = arm_res
        print(f"[P2] K={K} FQ: " +
              "  ".join(f"{a} {arm_res[a]['fq']:.3f}" for a in arm_res))

        # anchor sanity gate at K=10 (full runs only; anchors are FQ over 17..52)
        if K == 10 and not quick:
            try:
                rc.assert_anchor('flat', arm_res['flat']['fq'], tol=0.02)
                print(f"[P2] anchor OK: flat K10 FQ {arm_res['flat']['fq']:.3f} "
                      f"~ 0.727")
            except AssertionError as e:
                print(f"[P2] ANCHOR WARN flat: {e}")
            # MEDIC anchor 0.670
            if abs(arm_res['medic']['fq'] - 0.670) > 0.02:
                print(f"[P2] ANCHOR WARN medic K10 FQ {arm_res['medic']['fq']:.3f} "
                      f"vs 0.670")
            else:
                print(f"[P2] anchor OK: medic K10 FQ {arm_res['medic']['fq']:.3f} "
                      f"~ 0.670")

    return results


# ══════════════════════════════════════════════════════════════════════════
# writeup + figure
# ══════════════════════════════════════════════════════════════════════════
def write_outputs(state):
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_FIG.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_JSON, 'w') as f:
        json.dump(state, f, indent=2)

    p1 = state.get('phase1')
    p2 = state.get('phase2')
    lines = ['# ArcFace-snapshot OSR: detect-then-repair vs the existing solution\n']

    if p1:
        det = p1['detection']
        rank = p1['ranking']
        lines.append(f"Embedder = `{p1['config']['inference_dir']}` "
                     f"(ArcFace SNAPSHOT), reference week {REF_WEEK}, forward "
                     f"weeks 17-52. Ground-truth degraded app-week = "
                     f"f1_ref - F1_true > {DELTA_DEG} with Ntrue >= {N_MIN}. "
                     f"{p1['ground_truth']['degraded']} degraded vs "
                     f"{p1['ground_truth']['healthy']} healthy app-weeks.\n")
        lines.append("## Phase 1 -- detection AUROC ranking "
                     "(OSR methods vs existing BBSE detector)\n")
        lines.append("| rank | method | AUROC | AUPRC | FAR@95 | label-shift-naive |")
        lines.append("|---|---|---|---|---|---|")
        for i, k in enumerate(rank, 1):
            d = det[k]
            fa = f"{d['far95']:.3f}" if np.isfinite(d.get('far95', np.nan)) else 'n/a'
            ap = f"{d['auprc']:.3f}" if np.isfinite(d.get('auprc', np.nan)) else 'n/a'
            nv = 'YES' if d.get('label_shift_naive') else '-'
            lines.append(f"| {i} | {LABELS.get(k, k)} | {d['auroc']:.3f} | "
                         f"{ap} | {fa} | {nv} |")
        lines.append("")
        lines.append("`*` label-shift-naive scores (energy/MaxLogit/Maha/NNDR/"
                     "PostMax/MSP): high raw AUROC but they fire on benign "
                     "high-volume apps, not true degradation. The BBSE residual "
                     "(existing detector) is the only label-shift-CORRECTED score.\n")
        bbse = det['ours']['auroc']
        beat = [k for k in rank if det[k]['auroc'] > bbse and k not in ('ours',)]
        lines.append(f"- BBSE residual (existing) AUROC = **{bbse:.3f}**.")
        lines.append(f"- Best label-shift-naive OSR AUROC = "
                     f"**{det[p1['best_osr_raw']]['auroc']:.3f}** "
                     f"({LABELS.get(p1['best_osr_raw'], p1['best_osr_raw'])}).")
        lines.append(f"- Methods with higher RAW AUROC than BBSE: "
                     + (", ".join(f"{LABELS.get(k,k)} ({det[k]['auroc']:.3f})"
                                  for k in beat) if beat else "none") + ".")
        lines.append(f"- Carried to Phase-2 targeting: `{state.get('osr_detector')}` "
                     f"(top label-shift-naive OSR by AUROC).\n")

    if p2:
        cfg = p2['config']
        lines.append("## Phase 2 -- targeted repair vs flat & MEDIC "
                     "(FQ 41-52 all-180 macro-F1)\n")
        lines.append(f"OSR detector = `{cfg['osr_detector']}`, budget-matched to "
                     f"BBSE ({cfg['osr_flag_budget']} vs {cfg['bbse_flag_budget']} "
                     f"(week,class) flags). Cold LR head on paid bank, purchases "
                     f"excluded, all-180 macro-F1.\n")
        lines.append("| K | flat (existing) | MEDIC (BBSE-targeted) | "
                     "OSR-arcface-targeted | best targeting vs flat |")
        lines.append("|---|---|---|---|---|")
        arms = p2['arms']
        anc = cfg['anchors']
        for K in cfg['Ks']:
            a = arms[str(K)]
            flat = a['flat']['fq']; medic = a['medic']['fq']; osr = a['osr']['fq']
            best_t = max(medic, osr)
            lines.append(f"| {K} | {flat:.3f} | {medic:.3f} | {osr:.3f} | "
                         f"{best_t - flat:+.3f} |")
        lines.append("")
        if 'osr_maha' in arms[str(cfg['Ks'][0])]:
            lines.append("Bonus arm (OSR-flagged + genuine ArcFace-Maha head):")
            lines.append("| K | OSR-arcface + Maha head |")
            lines.append("|---|---|")
            for K in cfg['Ks']:
                lines.append(f"| {K} | {arms[str(K)]['osr_maha']['fq']:.3f} |")
            lines.append("")

        # verdict
        lines.append("## Verdict\n")
        low = [K for K in cfg['Ks'] if K in (1, 2)]
        osr_beats_medic = [K for K in low
                           if arms[str(K)]['osr']['fq'] > arms[str(K)]['medic']['fq']]
        anything_beats_flat = [K for K in cfg['Ks']
                               if max(arms[str(K)]['medic']['fq'],
                                      arms[str(K)]['osr']['fq']) > arms[str(K)]['flat']['fq']]
        if osr_beats_medic:
            lines.append(f"- At LOW budget K={osr_beats_medic}, the ArcFace OSR "
                         f"detector BEATS the existing BBSE detector (MEDIC) as a "
                         f"repair-targeting signal.")
        else:
            lines.append("- The ArcFace OSR detector does NOT beat the existing BBSE "
                         "detector (MEDIC) as a repair-targeting signal at any low "
                         "budget tested.")
        if anything_beats_flat:
            lines.append(f"- Targeting beats flat at K={anything_beats_flat} "
                         f"(low-budget regime, as expected).")
        else:
            lines.append("- No targeted arm beats flat at any K tested "
                         "(flat dominates -> broad-drift regime).")
        lines.append("- At K=10 all targeting is expected to lose to flat "
                     "(broad drift); this ties OSR to the budget-crossover result.\n")

    OUT_MD.write_text("\n".join(lines))
    print(f"[md] -> {OUT_MD}")

    # figure
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))
    if p1:
        det = p1['detection']; rank = p1['ranking']
        vals = [det[k]['auroc'] for k in rank]
        cols = ['#2c7bb6' if k == 'ours' else
                ('#e07b39' if k == 'naive' else
                 ('#d7191c' if det[k].get('label_shift_naive') else '#7b3294'))
                for k in rank]
        axes[0].bar(range(len(rank)), vals, color=cols)
        axes[0].axhline(det['ours']['auroc'], ls='--', color='#2c7bb6', lw=1.2,
                        label=f"BBSE existing {det['ours']['auroc']:.3f}")
        axes[0].axhline(0.5, ls=':', color='gray', lw=0.8)
        axes[0].set_xticks(range(len(rank)))
        axes[0].set_xticklabels([LABELS.get(k, k) for k in rank],
                                rotation=35, ha='right', fontsize=8)
        axes[0].set_ylabel('AUROC (degraded vs healthy app-weeks)')
        axes[0].set_ylim(0.4, 1.0)
        axes[0].set_title('(a) Detection: OSR vs existing BBSE\n'
                          '(ArcFace snapshot, red* = label-shift-naive)')
        for i, v in enumerate(vals):
            axes[0].text(i, v + 0.008, f'{v:.2f}', ha='center', fontsize=7)
        axes[0].legend(fontsize=8)
    if p2:
        cfg = p2['config']; arms = p2['arms']
        Ks = cfg['Ks']
        for arm, col, mk, lab in [
                ('flat', '#1a9641', 'o', 'flat (existing)'),
                ('medic', '#e07b39', 's', 'MEDIC (BBSE-targeted)'),
                ('osr', '#7b3294', '^', 'OSR-arcface-targeted')]:
            axes[1].plot(Ks, [arms[str(K)][arm]['fq'] for K in Ks],
                         marker=mk, color=col, label=lab, lw=2)
        if 'osr_maha' in arms[str(Ks[0])]:
            axes[1].plot(Ks, [arms[str(K)]['osr_maha']['fq'] for K in Ks],
                         marker='D', color='#d7191c', ls='--',
                         label='OSR + ArcFace-Maha head')
        axes[1].set_xticks(Ks)
        axes[1].set_xlabel('K (labels bought per flagged app-week)')
        axes[1].set_ylabel('FQ (41-52) all-180 macro-F1')
        axes[1].set_title('(b) Repair: flat vs MEDIC vs OSR-targeted')
        axes[1].legend(fontsize=8)
        axes[1].grid(alpha=0.3)
    plt.tight_layout()
    for ext in ('png', 'pdf'):
        fig.savefig(str(OUT_FIG).replace('.png', f'.{ext}'), dpi=180)
    plt.close(fig)
    print(f"[fig] -> {OUT_FIG}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--phase', choices=['1', '2', 'both'], default='both')
    ap.add_argument('--Ks', type=int, nargs='+', default=[1, 2, 10])
    ap.add_argument('--quick', action='store_true',
                    help='4-week probe (smoke) instead of full 17-52')
    ap.add_argument('--osr_detector', default=None,
                    help='OSR key for Phase-2 targeting; default = best '
                         'label-shift-naive detector from Phase 1 (or energy)')
    ap.add_argument('--maha_bonus', action='store_true',
                    help='add OSR-flagged + genuine ArcFace-Maha repair head')
    args = ap.parse_args()

    # incremental-safe: load prior JSON so a phase-2-only rerun keeps phase-1
    state = {}
    if OUT_JSON.exists():
        try:
            state = json.load(open(OUT_JSON))
        except Exception:
            state = {}

    if args.phase in ('1', 'both'):
        state['phase1'] = phase1()

    osr_key = args.osr_detector
    if osr_key is None:
        osr_key = (state.get('phase1', {}).get('best_osr_raw') or 'energy')
    state['osr_detector'] = osr_key

    if args.phase in ('2', 'both'):
        state['phase2'] = phase2(args.Ks, args.quick, osr_key, args.maha_bonus)

    write_outputs(state)
    print("[done]")


if __name__ == '__main__':
    main()
