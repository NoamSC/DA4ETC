#!/usr/bin/env python
"""ERROR DECOMPOSITION BY GROUP: does TARGETED repair win where it matters?

Aggregate all-180 macro-F1 over the final quarter (FQ=weeks 41-52) says FLAT
beats targeted at matched budget (flat 0.695 > ce_targeted 0.672 > arcface 0.664,
K=5).  This script asks whether the aggregate HIDES structure: does targeted
(detection + correction) help the DEGRADED applications more, while flat spreads
a little gain over ALL applications (including already-healthy ones), so flat
wins the average but targeted wins on the applications that actually degraded?
And the counter-mechanism: does targeted POACH -- refitting the head toward
degraded applications' new positions HURTS the stable applications?

Method
------
1. GROUND-TRUTH GROUPS (verbatim from ood_baseline_detector.py /
   precision_isolation_ablation.py): an (application, week) cell is
     degraded iff present and (f1_ref[app] - f1_true[app,week]) >  DELTA_DEG(0.15)
     stable   iff present and (f1_ref[app] - f1_true[app,week]) <= EPS_HEALTHY(0.05)
   present = (Ntrue >= 30) & finite f1_ref & f1_ref > 0.  f1_ref, f1_true, Ntrue
   are FULL-WINDOW (not the subsample), exactly as the paper's detector eval.

2. ARMS {untouched, flat, ce_targeted_ce, arcface_targeted_ce}.  Machinery is
   copied verbatim from decouple_arcface_detector.py (warm-start multinomial LR
   head, cap150 source, paid bank uncapped, purchases excluded from eval,
   seeds[1,2]).  Instrumented to ALSO record per-application F1 on the eval
   subsample per FQ week, so cells can be grouped.  Per-app F1 is pooled over FQ
   by concatenating each arm's eval predictions across FQ weeks, so the group
   macro-F1 is a single per-app F1 computed on the pooled FQ eval set (matches
   how the aggregate macro-F1 is a mean of per-week scalars -- we report both
   pooled-app-F1 for the group contrast and the per-week-mean scalar for the
   aggregate sanity check).

3. GROUP MACRO-F1 per arm: mean per-app F1 over apps that are degraded (in >=1
   FQ week) vs stable, plus the all-180 aggregate (sanity: reproduce ~0.695).
   Report Delta vs untouched for each group; attribute flat's aggregate edge to
   the degraded vs stable group by count-weighting.

Fit modes (--fit warm|cold):
  warm : canonical warm-start chain over weeks 17-52 (reproduces 0.695). SLOW.
  cold : independent per-week LR (source cap150 + cumulative paid bank), no warm
         state. Faster / parallelizable; used for the fast preliminary slice.
         Verify the flat aggregate lands near 0.695 before trusting cold.

CPU only.  Full run via slurm_files/run_error_decomposition_by_group.slurm.
"""
import argparse, json, os, sys, time
from pathlib import Path
import numpy as np
from scipy.special import logsumexp
from sklearn.linear_model import LogisticRegression

ROOT = "/home/anatbr/students/noamshakedc/da4etc"
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts/analysis"))

CE_INF = os.path.join(ROOT, "results/inference_auditfix/week_16_vanilla_bs64")
ARC_INF = os.path.join(ROOT, "results/inference_auditfix/week_16_arcface_bs64")
ARC_SCALE = 30.0
CE_FLAGS = os.path.join(ROOT, "results/detection_round2/flags_v5_week16.npz")

REF_WEEK = 16
N_CLASSES = 180
ALL_CLASSES = np.arange(N_CLASSES)
HEAD_CAP = 150
C_REG = 1.0
HEAD_SEEDS = [1, 2]
N_MIN_REGION = 5

# ground-truth degradation constants (verbatim, precision_isolation_ablation.py)
DELTA_DEG = 0.15
EPS_HEALTHY = 0.05
N_MIN = 30

# ------------------------------------------------------------------- data (subsample)
_CACHE = {}


def load_week(inf_dir, w):
    """(emb [n,D] float64, lab [n] int64) for the 10% embedded subsample."""
    key = (inf_dir, w)
    if key not in _CACHE:
        d = np.load(os.path.join(inf_dir, f"WEEK-2022-{w:02d}.npz"))
        emb = d["embeddings"].astype(np.float64)
        lab = d["true_labels"][d["embedding_indices"]].astype(np.int64)
        _CACHE[key] = (emb, lab)
    return _CACHE[key]


# ------------------------------------------------- FULL-WINDOW ground-truth groups
def per_class_f1_full(true, pred, num_classes):
    """Per-class F1 over the FULL window (NaN if class absent in true)."""
    f1 = np.full(num_classes, np.nan)
    for c in range(num_classes):
        tm, pm = true == c, pred == c
        tp = int(np.sum(tm & pm)); fp = int(np.sum(~tm & pm)); fn = int(np.sum(tm & ~pm))
        if tm.sum() == 0:
            continue
        d = 2 * tp + fp + fn
        f1[c] = 2 * tp / d if d > 0 else 0.0
    return f1


def build_ground_truth(fwd_weeks):
    """Per-(week,app) degraded/stable/present masks from FULL-WINDOW frozen preds.
    Returns dict week -> (gt_deg[180], gt_stable[180], present[180], f1_true[180])."""
    dref = np.load(os.path.join(CE_INF, f"WEEK-2022-{REF_WEEK:02d}.npz"))
    ref_true = dref["true_labels"].astype(np.int64)
    ref_pred = dref["pred_labels"].astype(np.int64)
    f1_ref = per_class_f1_full(ref_true, ref_pred, N_CLASSES)
    gt = {}
    for w in fwd_weeks:
        d = np.load(os.path.join(CE_INF, f"WEEK-2022-{w:02d}.npz"))
        true = d["true_labels"].astype(np.int64)
        pred = d["pred_labels"].astype(np.int64)
        f1t = per_class_f1_full(true, pred, N_CLASSES)
        ntrue = np.bincount(true, minlength=N_CLASSES)
        drop = f1_ref - f1t
        present = (ntrue >= N_MIN) & np.isfinite(f1_ref) & (f1_ref > 0)
        gt_deg = present & (drop > DELTA_DEG)
        gt_stable = present & (drop <= EPS_HEALTHY)
        gt[w] = dict(deg=gt_deg, stable=gt_stable, present=present, f1_true=f1t)
    return gt, f1_ref


# ------------------------------------------------------- ArcFace / CE detectors
def load_arc_energy_pred(w):
    d = np.load(os.path.join(ARC_INF, f"WEEK-2022-{w:02d}.npz"))
    eidx = d["embedding_indices"]
    cos = d["cosine_logits"][eidx].astype(np.float64)
    z = ARC_SCALE * cos
    energy = -logsumexp(z, axis=1)
    pred = z.argmax(1)
    return energy, pred


def build_arc_energy_residuals(fwd_weeks):
    ref_e, ref_p = load_arc_energy_pred(REF_WEEK)
    ref_mean = np.full(N_CLASSES, np.nan)
    for c in range(N_CLASSES):
        m = ref_p == c
        if int(m.sum()) >= N_MIN_REGION:
            ref_mean[c] = float(ref_e[m].mean())
    res = {}
    for w in fwd_weeks:
        e, p = load_arc_energy_pred(w)
        r = np.full(N_CLASSES, np.nan)
        for c in range(N_CLASSES):
            m = p == c
            if int(m.sum()) >= N_MIN_REGION and not np.isnan(ref_mean[c]):
                r[c] = float(e[m].mean()) - ref_mean[c]
        res[w] = r
    return res


def calibrate_arc_flags(res, fwd_weeks, target_total):
    vals = np.concatenate([res[w][~np.isnan(res[w])] for w in fwd_weeks])
    vals_sorted = np.sort(vals)[::-1]
    thr = -np.inf if target_total >= len(vals_sorted) else float(vals_sorted[target_total - 1])
    flags = {w: (~np.isnan(res[w])) & (res[w] >= thr) for w in fwd_weeks}
    return flags, thr


def load_ce_flags(fwd_weeks):
    d = np.load(CE_FLAGS)
    by_w = {int(wk): d["flags"][i].astype(bool) for i, wk in enumerate(d["weeks"])}
    return {w: by_w[w] for w in fwd_weeks}


# --------------------------------------------------------------- purchase policies
def buy_targeted(w, lab_e, flag_by_week, k):
    fl = flag_by_week[w]
    idx = []
    for c in np.where(fl)[0]:
        ci = np.where(lab_e == c)[0]
        if len(ci) == 0:
            continue
        r = np.random.default_rng(1234567 * w + int(c))
        idx.append(ci[r.choice(len(ci), min(k, len(ci)), replace=False)])
    return np.concatenate(idx) if idx else np.array([], int)


def buy_flat(w, n_e, b, sel_seed=42):
    r = np.random.default_rng(sel_seed * 100000 + w)
    return r.choice(n_e, min(b, n_e), replace=False)


# ------------------------------------------------------------- per-app F1 helpers
def per_app_f1_from_preds(true, pred, num_classes=N_CLASSES):
    """Per-app F1 (all-180, absent -> 0/NaN handled by caller). Uses same
    convention as few_shot_repair_loop.macro_f1 (absent class -> 0)."""
    f1 = np.zeros(num_classes)
    for c in range(num_classes):
        tp = int(np.sum((pred == c) & (true == c)))
        fp = int(np.sum((pred == c) & (true != c)))
        fn = int(np.sum((pred != c) & (true == c)))
        if tp + fp == 0 or tp + fn == 0:
            f1[c] = 0.0
        else:
            prec = tp / (tp + fp); rec = tp / (tp + fn)
            f1[c] = 0.0 if prec + rec == 0 else 2 * prec * rec / (prec + rec)
    return f1


# ---------------------------------------------------------------------- head refit
def _new_head(n_jobs=-1):
    return LogisticRegression(max_iter=200, C=C_REG, class_weight='balanced',
                              solver='lbfgs', n_jobs=n_jobs, warm_start=True)


def run_arm(weeks, fqw, purchase, repair_inf, fit_mode="warm"):
    """Run one arm; record per-week eval predictions (purchases excluded) on the
    subsample so we can (a) group per-app F1 and (b) reproduce the scalar P2.

    Returns dict with:
      per_week_scalar : {w: mean-over-seeds all-180 macro-F1}  (scalar sanity)
      fq_true, fq_pred: concatenated eval true/pred over FQ weeks (seed-0 head)
                        -> per-app pooled F1 for the group contrast
      total_labels
    """
    src_emb, src_lab = load_week(repair_inf, REF_WEEK)
    src_X = src_emb.astype(np.float32)
    src_by_class = {int(cc): np.where(src_lab == cc)[0] for cc in np.unique(src_lab)}
    paid_X, paid_y = [], []
    per_week_scalar = {}
    cumulative = 0
    # for the pooled-FQ group contrast we use the FIRST head seed's predictions
    fq_true_parts, fq_pred_parts = [], []
    warm_head = {s: None for s in HEAD_SEEDS}  # warm state per seed
    for w in weeks:
        _, lab_e = load_week(CE_INF, w)
        emb_r, lab_r = load_week(repair_inf, w)
        assert np.array_equal(lab_e, lab_r), f"row misalignment wk{w}"
        buy = purchase(w, lab_e)
        held = np.zeros(len(emb_r), bool); held[buy] = True
        Xcur = emb_r[buy].astype(np.float32); ycur = lab_e[buy].astype(np.int64)
        cumulative += len(buy); em = ~held
        p2a = []
        for si, seed in enumerate(HEAD_SEEDS):
            rng = np.random.default_rng(seed)
            Xb, yb = [], []
            for cc, ii in src_by_class.items():
                jj = ii[rng.choice(len(ii), min(HEAD_CAP, len(ii)), replace=False)]
                Xb.append(src_X[jj]); yb.append(np.full(len(jj), cc))
            if paid_X:
                Xb.extend(paid_X); yb.extend(paid_y)
            if len(buy):
                Xb.append(Xcur); yb.append(ycur)
            Xtr = np.vstack(Xb); ytr = np.concatenate(yb)
            if fit_mode == "warm":
                if warm_head[seed] is None:
                    warm_head[seed] = _new_head()
                try:
                    warm_head[seed].fit(Xtr, ytr)
                except Exception:
                    warm_head[seed] = _new_head(); warm_head[seed].fit(Xtr, ytr)
                warm_head[seed].max_iter = 30
                clf = warm_head[seed]
            else:  # cold independent fit
                clf = LogisticRegression(max_iter=200, C=C_REG,
                                         class_weight='balanced', solver='lbfgs',
                                         n_jobs=-1)
                clf.fit(Xtr, ytr)
            pred = clf.predict(emb_r)
            p2a.append(per_app_f1_from_preds(lab_e[em], pred[em]).mean())
            if si == 0 and w in fqw:
                fq_true_parts.append(lab_e[em].copy())
                fq_pred_parts.append(pred[em].copy())
        if len(buy):
            paid_X.append(Xcur); paid_y.append(ycur)
        per_week_scalar[w] = float(np.mean(p2a))
    fq_true = np.concatenate(fq_true_parts) if fq_true_parts else np.array([], int)
    fq_pred = np.concatenate(fq_pred_parts) if fq_pred_parts else np.array([], int)
    return dict(per_week_scalar=per_week_scalar, fq_true=fq_true, fq_pred=fq_pred,
                total_labels=cumulative)


def frozen_arm(weeks, fqw):
    """Untouched frozen head (saved pred_labels), same instrumentation."""
    per_week_scalar = {}
    fq_true_parts, fq_pred_parts = [], []
    for w in weeks:
        _, lab_e = load_week(CE_INF, w)
        d = np.load(os.path.join(CE_INF, f"WEEK-2022-{w:02d}.npz"))
        pred_e = d["pred_labels"][d["embedding_indices"]].astype(int)
        per_week_scalar[w] = per_app_f1_from_preds(lab_e, pred_e).mean()
        if w in fqw:
            fq_true_parts.append(lab_e.copy()); fq_pred_parts.append(pred_e.copy())
    return dict(per_week_scalar=per_week_scalar,
                fq_true=np.concatenate(fq_true_parts),
                fq_pred=np.concatenate(fq_pred_parts), total_labels=0)


# ------------------------------------------------------------ group decomposition
def group_membership(gt, fqw):
    """An app is DEGRADED if it is gt_deg in >=1 FQ week; STABLE if gt_stable in
    >=1 FQ week and never gt_deg; also return present-in-FQ apps. Cells that are
    neither deg nor stable (0.05<drop<=0.15 grey zone) are excluded, matching the
    detector's eval_mask."""
    ever_deg = np.zeros(N_CLASSES, bool)
    ever_stable = np.zeros(N_CLASSES, bool)
    ever_present = np.zeros(N_CLASSES, bool)
    for w in fqw:
        ever_deg |= gt[w]["deg"]
        ever_stable |= gt[w]["stable"]
        ever_present |= gt[w]["present"]
    degraded = ever_deg
    stable = ever_stable & ~ever_deg
    return degraded, stable, ever_present


def pooled_group_f1(fq_true, fq_pred, apps):
    """Mean per-app F1 (pooled over FQ eval flows) over the given app set."""
    if apps.sum() == 0:
        return float("nan")
    f1 = per_app_f1_from_preds(fq_true, fq_pred)
    return float(np.mean(f1[apps]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--fit", choices=["warm", "cold"], default="warm")
    ap.add_argument("--weeks", type=int, nargs=2, default=[17, 52])
    ap.add_argument("--out_json",
                    default=os.path.join(ROOT, "results/critics/error_decomposition_by_group.json"))
    ap.add_argument("--out_md",
                    default=os.path.join(ROOT, "results/critics/error_decomposition_by_group.md"))
    ap.add_argument("--out_fig",
                    default=os.path.join(ROOT, "figs/critics/fig_error_decomposition_by_group.png"))
    args = ap.parse_args()
    for p in (args.out_json, args.out_md, args.out_fig):
        Path(p).parent.mkdir(parents=True, exist_ok=True)

    lo, hi = args.weeks
    weeks = list(range(lo, hi + 1))
    fqw = [w for w in weeks if w >= 41] or [weeks[-1]]
    t_all = time.time()
    print(f"fit={args.fit} K={args.k} weeks={weeks[0]}..{weeks[-1]} FQ={fqw[0]}..{fqw[-1]}",
          flush=True)

    # ground-truth groups
    gt, f1_ref = build_ground_truth(weeks)
    degraded, stable, present_fq = group_membership(gt, fqw)
    n_deg_cells = int(sum(int(gt[w]["deg"].sum()) for w in weeks))
    n_stable_cells = int(sum(int(gt[w]["stable"].sum()) for w in weeks))
    print(f"GT app-week cells over {weeks[0]}..{weeks[-1]}: "
          f"{n_deg_cells} degraded / {n_stable_cells} stable", flush=True)
    print(f"FQ app groups: {int(degraded.sum())} degraded / {int(stable.sum())} stable "
          f"({int(present_fq.sum())} present in FQ)", flush=True)

    # detectors
    ce_flags = load_ce_flags(weeks)
    ce_total = int(sum(int(ce_flags[w].sum()) for w in weeks))
    arc_res = build_arc_energy_residuals(weeks)
    arc_flags, arc_thr = calibrate_arc_flags(arc_res, weeks, ce_total)
    print(f"CE flagged={ce_total}  ArcFace flagged (thr={arc_thr:.4f})="
          f"{int(sum(int(arc_flags[w].sum()) for w in weeks))}", flush=True)

    # arms
    print("running untouched (frozen) ...", flush=True)
    untouched = frozen_arm(weeks, fqw)
    print(f"  untouched done ({round(time.time()-t_all)}s)", flush=True)

    arms = {"untouched": untouched}
    arm_specs = [
        ("flat", None, CE_INF),               # budget set below to match arc-targeted
        ("ce_targeted_ce", ce_flags, CE_INF),
        ("arcface_targeted_ce", arc_flags, CE_INF),
    ]
    # compute arcface-targeted first to fix the matched flat budget (as in decouple)
    print("running arcface_targeted_ce ...", flush=True)
    arms["arcface_targeted_ce"] = run_arm(
        weeks, fqw, lambda w, l: buy_targeted(w, l, arc_flags, args.k), CE_INF, args.fit)
    T_arc = arms["arcface_targeted_ce"]["total_labels"]
    print(f"  arcface_targeted_ce done T={T_arc} ({round(time.time()-t_all)}s)", flush=True)

    print("running ce_targeted_ce ...", flush=True)
    arms["ce_targeted_ce"] = run_arm(
        weeks, fqw, lambda w, l: buy_targeted(w, l, ce_flags, args.k), CE_INF, args.fit)
    print(f"  ce_targeted_ce done T={arms['ce_targeted_ce']['total_labels']} "
          f"({round(time.time()-t_all)}s)", flush=True)

    b = int(round(T_arc / len(weeks)))
    print(f"running flat (b={b}/wk) ...", flush=True)
    arms["flat"] = run_arm(weeks, fqw, lambda w, l: buy_flat(w, len(l), b), CE_INF, args.fit)
    print(f"  flat done T={arms['flat']['total_labels']} ({round(time.time()-t_all)}s)",
          flush=True)

    # ---- aggregate scalar (sanity vs 0.695) + group macro-F1 (pooled per-app) ----
    def agg_scalar(a):
        return float(np.mean([a["per_week_scalar"][w] for w in fqw]))

    table = {}
    for name, a in arms.items():
        agg = agg_scalar(a)
        g_deg = pooled_group_f1(a["fq_true"], a["fq_pred"], degraded)
        g_sta = pooled_group_f1(a["fq_true"], a["fq_pred"], stable)
        # aggregate recomputed as pooled all-present (for attribution consistency)
        g_all_pooled = pooled_group_f1(a["fq_true"], a["fq_pred"], present_fq)
        table[name] = dict(agg_scalar=round(agg, 4),
                           group_degraded=round(g_deg, 4),
                           group_stable=round(g_sta, 4),
                           agg_pooled_present=round(g_all_pooled, 4),
                           total_labels=a["total_labels"])

    u = table["untouched"]
    for name in table:
        table[name]["delta_degraded"] = round(
            table[name]["group_degraded"] - u["group_degraded"], 4)
        table[name]["delta_stable"] = round(
            table[name]["group_stable"] - u["group_stable"], 4)
        table[name]["delta_agg"] = round(table[name]["agg_scalar"] - u["agg_scalar"], 4)

    # ---- aggregate-gap attribution: flat vs each targeted arm ----
    w_deg = int(degraded.sum()); w_sta = int(stable.sum())
    w_tot = w_deg + w_sta
    attribution = {}
    for name in ("ce_targeted_ce", "arcface_targeted_ce"):
        # decompose (flat_agg_pooled - targeted_agg_pooled) into group contributions
        d_deg = table["flat"]["group_degraded"] - table[name]["group_degraded"]
        d_sta = table["flat"]["group_stable"] - table[name]["group_stable"]
        contrib_deg = (w_deg / w_tot) * d_deg
        contrib_sta = (w_sta / w_tot) * d_sta
        attribution[name] = dict(
            flat_minus_targeted_on_degraded=round(d_deg, 4),
            flat_minus_targeted_on_stable=round(d_sta, 4),
            count_weighted_contrib_degraded=round(contrib_deg, 4),
            count_weighted_contrib_stable=round(contrib_sta, 4),
            reconstructed_gap=round(contrib_deg + contrib_sta, 4),
            actual_gap_pooled=round(
                table["flat"]["agg_pooled_present"] - table[name]["agg_pooled_present"], 4),
            actual_gap_scalar=round(
                table["flat"]["agg_scalar"] - table[name]["agg_scalar"], 4),
        )

    # ---- verdicts ----
    def wins_degraded(name):
        return table[name]["delta_degraded"] > table["flat"]["delta_degraded"]

    targeted_wins_degraded = {n: wins_degraded(n)
                              for n in ("ce_targeted_ce", "arcface_targeted_ce")}
    poaching = {n: table[n]["delta_stable"] < 0
                for n in ("ce_targeted_ce", "arcface_targeted_ce")}
    flat_edge_from_stable = {
        n: attribution[n]["count_weighted_contrib_stable"]
           > attribution[n]["count_weighted_contrib_degraded"]
        for n in ("ce_targeted_ce", "arcface_targeted_ce")}

    any_targeted_wins_deg = any(targeted_wins_degraded.values())
    if any_targeted_wins_deg:
        verdict = ("TARGETED WINS WHERE IT MATTERS: at least one targeted arm beats "
                   "flat on the DEGRADED applications, even though flat wins the "
                   "all-180 aggregate.")
    else:
        verdict = ("NO DECOMPOSITION RESCUE: flat matches/beats targeted even on the "
                   "DEGRADED applications; the aggregate loss is not a stable-app "
                   "averaging artifact.")

    result = dict(
        experiment="error_decomposition_by_group",
        fit_mode=args.fit, k=args.k,
        weeks=[weeks[0], weeks[-1]], fq_weeks=[fqw[0], fqw[-1]],
        ground_truth=dict(degraded_cells=n_deg_cells, stable_cells=n_stable_cells,
                          fq_degraded_apps=w_deg, fq_stable_apps=w_sta,
                          fq_present_apps=int(present_fq.sum()),
                          delta_deg=DELTA_DEG, eps_healthy=EPS_HEALTHY, n_min=N_MIN),
        detectors=dict(ce_total_flagged=ce_total, arc_threshold=round(arc_thr, 6)),
        reference_full_run={"flat_fq": 0.6953, "ce_targeted_ce_fq": 0.6723,
                            "arcface_targeted_ce_fq": 0.6641,
                            "note": "decouple_arcface_detector_k5.json (warm, all weeks)"},
        table=table,
        attribution=attribution,
        verdict_targeted_wins_degraded=targeted_wins_degraded,
        verdict_poaching_on_stable=poaching,
        verdict_flat_edge_is_stable_gains=flat_edge_from_stable,
        verdict=verdict,
        seconds_total=round(time.time() - t_all, 1),
    )
    json.dump(result, open(args.out_json, "w"), indent=2)

    # ---- markdown ----
    L = ["# Error decomposition by group: targeted repair vs flat (K=%d, %s fit)"
         % (args.k, args.fit), "",
         f"**Verdict: {verdict}**", "",
         f"- Groups (ground truth, FULL-window frozen preds, DELTA_DEG={DELTA_DEG}, "
         f"EPS_HEALTHY={EPS_HEALTHY}, N_MIN={N_MIN}): "
         f"{n_deg_cells} degraded / {n_stable_cells} stable app-week cells over "
         f"weeks {weeks[0]}-{weeks[-1]}.",
         f"- FQ app groups (weeks {fqw[0]}-{fqw[-1]}): {w_deg} degraded / {w_sta} stable.",
         f"- CE detector flagged {ce_total} app-weeks; ArcFace calibrated to match.",
         "",
         "| Arm | agg all-180 (scalar) | degraded group F1 | stable group F1 | "
         "Delta_agg | Delta_degraded | Delta_stable | labels |",
         "|---|---|---|---|---|---|---|---|"]
    order = ["untouched", "flat", "ce_targeted_ce", "arcface_targeted_ce"]
    for name in order:
        t = table[name]
        L.append(f"| {name} | {t['agg_scalar']:.4f} | {t['group_degraded']:.4f} | "
                 f"{t['group_stable']:.4f} | {t['delta_agg']:+.4f} | "
                 f"{t['delta_degraded']:+.4f} | {t['delta_stable']:+.4f} | "
                 f"{t['total_labels']} |")
    L += ["", "## Aggregate-gap attribution (flat minus targeted)", "",
          "| vs arm | gap on degraded | gap on stable | cw-contrib degraded | "
          "cw-contrib stable | recon gap | actual gap (scalar) |",
          "|---|---|---|---|---|---|---|"]
    for name in ("ce_targeted_ce", "arcface_targeted_ce"):
        at = attribution[name]
        L.append(f"| {name} | {at['flat_minus_targeted_on_degraded']:+.4f} | "
                 f"{at['flat_minus_targeted_on_stable']:+.4f} | "
                 f"{at['count_weighted_contrib_degraded']:+.4f} | "
                 f"{at['count_weighted_contrib_stable']:+.4f} | "
                 f"{at['reconstructed_gap']:+.4f} | {at['actual_gap_scalar']:+.4f} |")
    L += ["",
          "Reading: Delta_degraded compares each arm to untouched ON the applications "
          "that actually degraded; Delta_stable ON the applications that stayed healthy. "
          "Poaching = a targeted arm going NEGATIVE on stable. cw-contrib = count-weighted "
          "share of flat's aggregate edge coming from each group.",
          "",
          "### Verdicts",
          f"- targeted wins on degraded: {targeted_wins_degraded}",
          f"- poaching (targeted negative on stable): {poaching}",
          f"- flat's edge is stable-app gains (cw-stable > cw-degraded): {flat_edge_from_stable}",
          ]
    open(args.out_md, "w").write("\n".join(L) + "\n")

    # ---- figure: grouped bars, delta-vs-untouched split by group ----
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        arms_plot = ["flat", "ce_targeted_ce", "arcface_targeted_ce"]
        labels = ["flat", "CE targeted", "ArcFace targeted"]
        d_deg = [table[a]["delta_degraded"] for a in arms_plot]
        d_sta = [table[a]["delta_stable"] for a in arms_plot]
        x = np.arange(len(arms_plot)); w = 0.36
        fig, ax = plt.subplots(figsize=(7.2, 4.6))
        b1 = ax.bar(x - w/2, d_deg, w, color="#c0392b",
                    label=f"degraded apps (n={w_deg})")
        b2 = ax.bar(x + w/2, d_sta, w, color="#2980b9",
                    label=f"stable apps (n={w_sta})")
        ax.axhline(0, color="k", lw=0.8)
        ax.set_xticks(x); ax.set_xticklabels(labels)
        ax.set_ylabel(r"$\Delta$ group macro-$F_1$ vs untouched (FQ 41-52)")
        ax.set_title("Where the label budget lands: degraded vs stable applications\n"
                     f"(K={args.k}, {args.fit} fit; matched total budget)")
        for bars in (b1, b2):
            for r in bars:
                h = r.get_height()
                ax.annotate(f"{h:+.3f}", (r.get_x() + r.get_width()/2, h),
                            ha="center", va="bottom" if h >= 0 else "top", fontsize=8)
        ax.grid(alpha=0.3, axis="y"); ax.legend(loc="best", fontsize=9)
        plt.tight_layout()
        fig.savefig(args.out_fig, dpi=200)
        print("wrote", args.out_fig, flush=True)
    except Exception as e:
        print("figure skipped:", e, flush=True)

    print("\n" + "=" * 70)
    print(verdict)
    for name in order:
        t = table[name]
        print(f"  {name:22s} agg={t['agg_scalar']:.4f}  "
              f"deg={t['group_degraded']:.4f} (d{t['delta_degraded']:+.4f})  "
              f"stable={t['group_stable']:.4f} (d{t['delta_stable']:+.4f})")
    print(f"wrote {args.out_json}\n      {args.out_md}")
    print(f"total {result['seconds_total']}s")


if __name__ == "__main__":
    main()
