#!/usr/bin/env python
"""Compute the five currently-derivable maintenance-table (tab:maint) cells so no
cell is left blank. Writes results/critics/multimodal_empty_cells.{md,json}.

All macro-F1 use the P2 protocol (all-180 macro-F1 on the 10% embedded subsample:
true_labels[embedding_indices] vs pred_labels[embedding_indices]); whole=weeks 17-52,
FQ=weeks 41-52. Multimodal gap anchors: static FQ=0.573, weekly-retrain FQ=0.806.
FS-Net anchors: static FQ=0.534, weekly-retrain FQ=0.816.
"""
import json
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression

ROOT = Path('/home/anatbr/students/noamshakedc/da4etc')
N = 180
WEEKS = list(range(17, 53))
FQ_WEEKS = [w for w in WEEKS if w >= 41]

VAN_DIR = ROOT / 'results/inference_auditfix/week_16_vanilla_bs64'
RT_DIR = ROOT / 'results/inference/weekly_retrain_diagonal'
RT_FWD = ROOT / 'results/inference/retrain_w42_fwd'
ISO_CACHE = ROOT / 'figs/isolation_w16/isolation_scores_cache.npz'
FSNET_DIR = ROOT / 'results/inference/fsnet_source16'

# multimodal anchors
MM_STATIC_FQ = 0.573
MM_RETRAIN_FQ = 0.806
# fsnet anchors
FS_STATIC_FQ = 0.534
FS_RETRAIN_FQ = 0.816


def p2(true, pred):
    f1 = np.zeros(N)
    for c in range(N):
        tm, pm = true == c, pred == c
        tp = int(np.sum(tm & pm)); fp = int(np.sum(~tm & pm)); fn = int(np.sum(tm & ~pm))
        d = 2 * tp + fp + fn
        f1[c] = 2 * tp / d if d > 0 else 0.0
    return float(np.mean(f1))


def sub_info(w):
    v = np.load(VAN_DIR / f'WEEK-2022-{w:02d}.npz')
    return v['true_labels'], v['embedding_indices']


def curve_dir(dirname):
    """P2 per-week on the embedding subsample, aligned to vanilla npz (fig_maintenance_p2)."""
    out = {}
    for w in WEEKS:
        p = Path(dirname) / f'WEEK-2022-{w:02d}.npz'
        if not p.exists():
            continue
        d = np.load(p)
        t_v, sub = sub_info(w)
        t, pr = d['true_labels'], d['pred_labels']
        if len(t) == len(t_v) and np.array_equal(t, t_v):
            t, pr = t[sub], pr[sub]
        elif len(t) == len(sub):
            pass
        out[w] = p2(t, pr)
    return out


# ---- per-week P2 arrays for eval-bootstrap (score arrays, not point F1) --------
def week_true_pred(dirname, w):
    """Return (true_sub, pred_sub) on the embedding subsample for a week, or None."""
    p = Path(dirname) / f'WEEK-2022-{w:02d}.npz'
    if not p.exists():
        return None
    d = np.load(p)
    t_v, sub = sub_info(w)
    t, pr = d['true_labels'], d['pred_labels']
    if len(t) == len(t_v) and np.array_equal(t, t_v):
        return t[sub], pr[sub]
    if len(t) == len(sub):
        return t, pr
    return t, pr


def bootstrap_curve(week_arrays, weeks_subset, B=1000, seed=0):
    """B=1000 eval-bootstrap over the pooled per-week (true,pred) rows for a set of
    weeks. Resample rows WITHIN each week (preserving per-week n), recompute each
    week's P2, average across weeks -> one macro-F1 per bootstrap. Return std."""
    rng = np.random.default_rng(seed)
    vals = []
    prepared = [(t, pr) for w in weeks_subset if (a := week_arrays.get(w)) for t, pr in [a]]
    for _ in range(B):
        wk = []
        for t, pr in prepared:
            n = len(t)
            idx = rng.integers(0, n, n)
            wk.append(p2(t[idx], pr[idx]))
        vals.append(np.mean(wk))
    return float(np.std(vals))


def gap_closed(fq, static_fq, retrain_fq):
    return (fq - static_fq) / (retrain_fq - static_fq)


# ============================================================================
# Row 1: MONTHLY FULL RETRAIN (multimodal). Held-forward staircase like
# sixmonth(), but retrain period = 4 weeks. A cohort retrained at calendar week r
# is held forward until the next retrain. We use the diagonal NPZs as the
# "freshly retrained this week" value; forward-held weeks reuse the cohort's
# aged inference. We only have diagonal (age-0) NPZs + the single w42-forward
# aging chain (retrain_w42_fwd). Following fig_grand_comparison rt8 and
# fig_maintenance_p2 sixmonth: the retrain-week value = diagonal[r]; the held
# weeks decay per the ONLY measured forward-aging chain available (w42_fwd),
# applied as an age-indexed drop from the cohort's own age-0 diagonal value.
# ============================================================================
def held_forward_monthly(period=4):
    froz = curve_dir(VAN_DIR)
    diag = curve_dir(RT_DIR)
    fwd = curve_dir(RT_FWD)          # retrain@42 held forward: weeks 43..52
    # measured forward-aging drop profile from the w42 cohort (age 1.. relative to
    # its age-0 diagonal value at week 42).
    base42 = diag.get(42, np.nan)
    aging = {}   # age -> drop (age-0 -> 0)
    aging[0] = 0.0
    for w in sorted(fwd):
        age = w - 42
        aging[age] = base42 - fwd[w]
    max_age = max(aging)
    ages = np.array(sorted(aging))
    drops = np.array([aging[a] for a in ages])
    # retrain calendar weeks: every `period` starting at first WEEK (17).
    retrain_weeks = list(range(WEEKS[0], WEEKS[-1] + 1, period))
    out = {}
    for w in WEEKS:
        r = max([rw for rw in retrain_weeks if rw <= w], default=WEEKS[0])
        age = min(w - r, int(ages.max()))
        if w in diag and age == 0:
            out[w] = diag[w]
        elif r in diag:
            out[w] = diag[r] - float(np.interp(age, ages, drops))
        else:
            out[w] = froz.get(w, np.nan)
    return out, retrain_weeks, ages, drops


# ============================================================================
# Row 2: DETECTION-TRIGGERED RETRAIN (multimodal). Full retrain fired only on
# MFWDD rising-crossing weeks (n_sigma=1 central value, labeling_cost_per_year
# mfwdd_retrain_cadence), held forward otherwise, over the diagonal NPZs.
# ============================================================================
def mfwdd_fire_weeks(n_sigma=1.0):
    z = np.load(ISO_CACHE, allow_pickle=True)
    wn = z['week_nums']
    fwd = wn > 16
    wnf = [int(x) for x in wn[fwd]]
    S = z['S_mfwdd'][fwd]
    Nt = z['Ntrue'][fwd]
    f1ref = z['f1_ref']
    present = (Nt >= 30) & np.isfinite(f1ref)[None, :] & (f1ref[None, :] > 0)
    g = []
    for t in range(S.shape[0]):
        m = present[t] & np.isfinite(S[t])
        g.append(float(np.mean(S[t][m])) if m.sum() else np.nan)
    g = np.array(g)
    base = np.sort(g[np.isfinite(g)])[:6]
    thr = base.mean() + n_sigma * base.std()
    fired = g > thr
    edges = [wnf[t] for t in range(len(wnf))
             if (fired[t] and (t == 0 or not fired[t - 1]))]
    return edges, wnf


def held_forward_detection(fire_weeks):
    froz = curve_dir(VAN_DIR)
    diag = curve_dir(RT_DIR)
    fwd = curve_dir(RT_FWD)
    base42 = diag.get(42, np.nan)
    aging = {0: 0.0}
    for w in sorted(fwd):
        aging[w - 42] = base42 - fwd[w]
    ages = np.array(sorted(aging)); drops = np.array([aging[a] for a in ages])
    # retrain fires at week 17 (initial deploy) then on each MFWDD crossing.
    rweeks = sorted(set([WEEKS[0]] + [w for w in fire_weeks if w in WEEKS]))
    out = {}
    for w in WEEKS:
        r = max([rw for rw in rweeks if rw <= w], default=WEEKS[0])
        age = min(w - r, int(ages.max()))
        if w in diag and age == 0:
            out[w] = diag[w]
        elif r in diag:
            out[w] = diag[r] - float(np.interp(age, ages, drops))
        else:
            out[w] = froz.get(w, np.nan)
    return out, rweeks


# ============================================================================
# Row 5: FS-Net retrain-every-6-months. Mirror the multimodal 6-month convention
# (two retrains/year, held forward). FS-Net weekly-retrain-oracle = cold LR head
# refit per week on that week's own embeddings. 6-month analog: fit the LR head
# ONCE at the retrain week on that week's embeddings, HOLD IT FORWARD (no weekly
# refit) applied to each later week's embeddings. Two retrains: week 17 and
# week 42 (mirrors multimodal RETRAIN_WK=42 sixmonth). Weeks 17-41 use the
# week-17 head; weeks 42-52 use the week-42 head.
# ============================================================================
def load_fsnet_week(w):
    z = np.load(FSNET_DIR / f'WEEK-2022-{w:02d}.npz')
    emb = z['embeddings']; eidx = z['embedding_indices']
    lab_sub = z['true_labels'][eidx]
    return emb, lab_sub


def fsnet_head_at(train_week, cap=150, seeds=(1, 2)):
    """Fit cold LR head on train_week's embedding subsample (cap rows/class),
    averaged over seeds -> return list of fitted clfs (one per seed)."""
    emb, lab = load_fsnet_week(train_week)
    clfs = []
    for sd in seeds:
        rng = np.random.default_rng(sd)
        Xs, ys = [], []
        for c in range(N):
            idx = np.where(lab == c)[0]
            if len(idx) == 0:
                continue
            if len(idx) > cap:
                idx = rng.choice(idx, cap, replace=False)
            Xs.append(emb[idx]); ys.append(np.full(len(idx), c))
        X = np.concatenate(Xs); Y = np.concatenate(ys)
        clf = LogisticRegression(max_iter=200, C=1.0, class_weight='balanced',
                                 solver='lbfgs', n_jobs=1).fit(X, Y)
        clfs.append(clf)
    return clfs


def fsnet_sixmonth(retrain_weeks=(17, 42), seeds=(1, 2)):
    """Held-forward FS-Net LR heads: fit once per retrain week, apply forward."""
    heads = {rw: fsnet_head_at(rw, seeds=seeds) for rw in retrain_weeks}
    curve = {}
    week_arrays = {}   # for bootstrap: pooled (true, avg-pred) per week
    for w in WEEKS:
        r = max([rw for rw in retrain_weeks if rw <= w], default=retrain_weeks[0])
        emb, lab = load_fsnet_week(w)
        # average P2 across seeds; also build a single representative (seed0) pred
        # array for bootstrap.
        f1s = []
        preds0 = None
        for i, clf in enumerate(heads[r]):
            pr = clf.predict(emb)
            f1s.append(p2(lab, pr))
            if i == 0:
                preds0 = pr
        curve[w] = float(np.mean(f1s))
        week_arrays[w] = (lab, preds0)
    return curve, week_arrays, retrain_weeks


def summarize(curve, week_arrays, static_fq, retrain_fq, do_boot=True, seed=0):
    ws = [w for w in WEEKS if w in curve and np.isfinite(curve[w])]
    whole = float(np.mean([curve[w] for w in ws]))
    fqws = [w for w in ws if w >= 41]
    fq = float(np.mean([curve[w] for w in fqws]))
    res = {'whole': whole, 'fq': fq,
           'gap_closed_fq': gap_closed(fq, static_fq, retrain_fq),
           'weeks': len(ws)}
    if do_boot and week_arrays is not None:
        res['whole_std'] = bootstrap_curve(week_arrays, ws, B=1000, seed=seed)
        res['fq_std'] = bootstrap_curve(week_arrays, fqws, B=1000, seed=seed + 1)
    return res


def main():
    results = {}

    # ---- Row 1: monthly full retrain (multimodal) ----
    c1, rw1, ages, drops = held_forward_monthly(period=4)
    # per-week (true,pred) arrays for bootstrap: retrain-week rows come from diag,
    # held rows are aged point-values (no row-level array) so bootstrap uses the
    # underlying diagonal week's rows as the resampling source for retrain weeks;
    # for held (interpolated) weeks we bootstrap using the source cohort week's rows.
    wa1 = {}
    for w in WEEKS:
        r = max([x for x in rw1 if x <= w], default=WEEKS[0])
        src = w if (w in rw1) else r   # retrain-week -> own diag; held -> cohort diag
        wa1[w] = week_true_pred(RT_DIR, src)
    r1 = summarize(c1, wa1, MM_STATIC_FQ, MM_RETRAIN_FQ)
    r1['retrain_weeks'] = rw1
    r1['label_budget_note'] = ('~100M/yr row: full retrain every 4 weeks '
                               '(13 retrains/yr) on full weekly train set')
    results['row1_monthly_full_retrain_multimodal'] = r1

    # ---- Row 2: detection-triggered retrain (multimodal) ----
    fire, wnf = mfwdd_fire_weeks(n_sigma=1.0)
    c2, rw2 = held_forward_detection(fire)
    wa2 = {}
    for w in WEEKS:
        r = max([x for x in rw2 if x <= w], default=WEEKS[0])
        src = w if (w in rw2) else r
        wa2[w] = week_true_pred(RT_DIR, src)
    r2 = summarize(c2, wa2, MM_STATIC_FQ, MM_RETRAIN_FQ)
    r2['mfwdd_fire_weeks'] = fire
    r2['retrain_weeks'] = rw2
    r2['label_budget_note'] = ('~50M/yr row: full retrain fired only on MFWDD '
                               f'rising crossings (n_sigma=1): {len(rw2)} retrains/yr')
    results['row2_detection_triggered_retrain_multimodal'] = r2

    # ---- Row 3: open-set-triggered repair (arcface detector) ----
    k5 = json.load(open(ROOT / 'results/critics/decouple_arcface_detector_k5.json'))
    k10 = json.load(open(ROOT / 'results/critics/decouple_arcface_detector_k10.json'))
    def arc_row(dd):
        row = dd['rows'][0]
        arc = row['arcface_targeted_arc']   # arcface detector + arcface eval (open-set)
        fq = arc['fq']; whole = arc['whole']
        return {'K': row['k'], 'total_labels': arc['total_labels'],
                'fq': fq, 'whole': whole,
                'gap_closed_fq': gap_closed(fq, MM_STATIC_FQ, MM_RETRAIN_FQ)}
    r3_k5 = arc_row(k5); r3_k10 = arc_row(k10)
    results['row3_openset_triggered_repair_multimodal'] = {
        'K5': r3_k5, 'K10': r3_k10,
        'chosen': 'K5',
        'chosen_reason': ('paper convention reports the smaller-budget K=5 '
                          'operating point for the arcface open-set "we tried" row; '
                          'both fall well below static-vs-retrain, gap NEGATIVE.'),
        'source': 'decouple_arcface_detector_k{5,10}.json arcface_targeted_arc'}

    # ---- Row 4: prototype few-shot repair (arcface + Maha) ----
    proto = json.load(open(ROOT / 'results/critics/maintenance_ce_vs_arcface_proto.json'))
    pfq = proto['final_quarter']['ArcFace + prototype (Maha)']
    pwhole = proto['whole_year']['ArcFace + prototype (Maha)']
    r4 = {'K': proto['K'], 'paid_labels': proto['paid_labels_bought'],
          'fq': pfq, 'whole': pwhole,
          'gap_closed_fq': gap_closed(pfq, MM_STATIC_FQ, MM_RETRAIN_FQ),
          'source': 'maintenance_ce_vs_arcface_proto.json ArcFace + prototype (Maha)'}
    results['row4_prototype_fewshot_repair_multimodal'] = r4

    # ---- Row 5: FS-Net retrain-every-6-months ----
    c5, wa5, rw5 = fsnet_sixmonth(retrain_weeks=(17, 42), seeds=(1, 2))
    r5 = summarize(c5, wa5, FS_STATIC_FQ, FS_RETRAIN_FQ, seed=10)
    # label budget: mirror multimodal 6-month convention = weekly-retrain budget / 26.
    fs_boot = json.load(open(ROOT / 'results/critics/backbone_fsnet_maintenance_bootstrap.json'))
    weekly_budget = fs_boot['budgets']['retrain_oracle']
    r5['retrain_weeks'] = list(rw5)
    r5['weekly_retrain_budget'] = weekly_budget
    r5['label_budget_6mo'] = weekly_budget / 26.0
    r5['label_budget_note'] = ('two retrains/yr (weeks 17,42) held forward; head = cold '
                               'LR on that week embedding subsample (cap150, seeds[1,2]); '
                               'budget = weekly-retrain oracle budget / 26')
    results['row5_fsnet_retrain_6months'] = r5

    return results


def latex_cell(whole, whole_std, fq, fq_std, gap_pct, labels_str):
    """Ready-to-paste tab:maint fragment: whole & FQ & gap% & labels."""
    def pm(v, s):
        return f"${v:.3f}\\pm{s:.3f}$" if s is not None else f"${v:.3f}$"
    return (f"{pm(whole, whole_std)} & {pm(fq, fq_std)} & "
            f"{gap_pct:.0f}\\% & {labels_str}")


def write_outputs(r):
    outj = ROOT / 'results/critics/multimodal_empty_cells.json'
    json.dump(r, open(outj, 'w'), indent=2)

    lines = []
    L = lines.append
    L("# Five currently-derivable maintenance-table (tab:maint) cells\n")
    L("Protocol: P2 all-180 macro-F1 on the 10% embedding subsample "
      "(true_labels[embedding_indices] vs pred_labels[embedding_indices]); "
      "whole = weeks 17-52, FQ = weeks 41-52.\n")
    L("Multimodal gap anchors: static FQ=0.573, weekly-retrain FQ=0.806. "
      "FS-Net anchors: static FQ=0.534, weekly-retrain FQ=0.816.\n")

    r1 = r['row1_monthly_full_retrain_multimodal']
    L("\n## Row 1 -- Monthly full retrain (multimodal, ~100M labels)\n")
    L(f"- retrain weeks: {r1['retrain_weeks']}")
    L(f"- whole = {r1['whole']:.4f} +/- {r1['whole_std']:.4f}")
    L(f"- FQ    = {r1['fq']:.4f} +/- {r1['fq_std']:.4f}")
    L(f"- gap-closed (FQ) = {100*r1['gap_closed_fq']:.1f}%")
    L(f"- {r1['label_budget_note']}")
    L("- LaTeX: " + latex_cell(r1['whole'], r1['whole_std'], r1['fq'],
                               r1['fq_std'], 100*r1['gap_closed_fq'], "$\\sim$100M"))

    r2 = r['row2_detection_triggered_retrain_multimodal']
    L("\n## Row 2 -- Detection-triggered retrain (multimodal, ~50M labels)\n")
    L(f"- MFWDD fire weeks (n_sigma=1): {r2['mfwdd_fire_weeks']}")
    L(f"- retrain weeks (incl. deploy@17): {r2['retrain_weeks']}")
    L(f"- whole = {r2['whole']:.4f} +/- {r2['whole_std']:.4f}")
    L(f"- FQ    = {r2['fq']:.4f} +/- {r2['fq_std']:.4f}")
    L(f"- gap-closed (FQ) = {100*r2['gap_closed_fq']:.1f}%")
    L(f"- {r2['label_budget_note']}")
    L("- LaTeX: " + latex_cell(r2['whole'], r2['whole_std'], r2['fq'],
                               r2['fq_std'], 100*r2['gap_closed_fq'], "$\\sim$50M"))

    r3 = r['row3_openset_triggered_repair_multimodal']
    L("\n## Row 3 -- Open-set-triggered repair (multimodal, 'we tried')\n")
    for k in ('K5', 'K10'):
        rr = r3[k]
        L(f"- {k}: FQ={rr['fq']:.4f}  whole={rr['whole']:.4f}  "
          f"gap-closed(FQ)={100*rr['gap_closed_fq']:.1f}%  labels={rr['total_labels']}")
    L(f"- chosen: {r3['chosen']} ({r3['chosen_reason']})")
    ch = r3[r3['chosen']]
    L("- LaTeX (chosen, no bootstrap -- point value from artifact): "
      f"${ch['whole']:.3f}$ & ${ch['fq']:.3f}$ & {100*ch['gap_closed_fq']:.0f}\\% "
      f"& {ch['total_labels']:,}")

    r4 = r['row4_prototype_fewshot_repair_multimodal']
    L("\n## Row 4 -- Prototype few-shot repair (multimodal, 'we tried')\n")
    L(f"- K={r4['K']}  paid labels={r4['paid_labels']}")
    L(f"- whole = {r4['whole']:.4f}   FQ = {r4['fq']:.4f}")
    L(f"- gap-closed (FQ) = {100*r4['gap_closed_fq']:.1f}%")
    L("- LaTeX (point value from artifact): "
      f"${r4['whole']:.3f}$ & ${r4['fq']:.3f}$ & {100*r4['gap_closed_fq']:.0f}\\% "
      f"& {r4['paid_labels']:,}")

    r5 = r['row5_fsnet_retrain_6months']
    L("\n## Row 5 -- FS-Net retrain every 6 months\n")
    L(f"- retrain weeks: {r5['retrain_weeks']} (held forward, cold LR head/week)")
    L(f"- whole = {r5['whole']:.4f} +/- {r5['whole_std']:.4f}")
    L(f"- FQ    = {r5['fq']:.4f} +/- {r5['fq_std']:.4f}")
    L(f"- gap-closed (FQ) = {100*r5['gap_closed_fq']:.1f}%")
    L(f"- label budget (weekly-retrain {r5['weekly_retrain_budget']:.0f}/26) "
      f"= {r5['label_budget_6mo']:.0f}")
    L(f"- {r5['label_budget_note']}")
    L("- LaTeX: " + latex_cell(r5['whole'], r5['whole_std'], r5['fq'], r5['fq_std'],
                               100*r5['gap_closed_fq'], f"{r5['label_budget_6mo']:.0f}"))

    outm = ROOT / 'results/critics/multimodal_empty_cells.md'
    open(outm, 'w').write("\n".join(lines) + "\n")
    return outj, outm


if __name__ == '__main__':
    r = main()
    oj, om = write_outputs(r)
    print(json.dumps(r, indent=2))
    print("WROTE", om)
    print("WROTE", oj)
