#!/usr/bin/env python
"""DECOUPLE: does the ArcFace ENERGY detector, used to allocate a fixed label
budget, make TARGETED repair finally beat FLAT (uniform-random) labeling at
matched budget?  (The CE/BBSE detector does NOT -- it over-flags; the oracle
ceiling showed DETECTOR PRECISION is the binding constraint.)

Idea ("decouple"): FLAG with ArcFace's stronger energy detector (energy-residual
AUROC 0.930 vs CE BBSE 0.878), REPAIR in whichever embedding space is better.
ArcFace and CE inference share seed=42, data_sample_frac=0.1 and normalization,
so the SAME flows appear in both npz files, alignable by embedding_indices per
week -> we can flag with ArcFace but repair paid flows in CE space.

Protocol is mirrored EXACTLY from scripts/analysis/ksweep_ours_vs_flat.py
(source rows capped 150/class, paid bank uncapped, current purchases held out of
eval, warm-start multinomial LR head shared across weeks+seeds [1,2], canonical
p2 all-180 absent->0 macro-F1, FQ=weeks 41-52).  Self-contained (no import from
the running fork) but identical machinery, so numbers are apples-to-apples.

ARMS (all at MATCHED total label budget; K in {5,10,20} labels per flagged
application-week):
  flat                : uniform-random allocation, repair in CE space (incumbent).
  arcface_targeted_ce : flag by ArcFace energy residual, repair in CE space.
  arcface_targeted_arc: flag by ArcFace energy residual, repair in ArcFace space.
  ce_targeted_ce      : flag by CE detector (flags_v5_week16.npz), repair in CE
                        space  [reproduces the fork; isolates DETECTOR vs SPACE].

The ArcFace detector threshold is calibrated so its total flagged
application-weeks over the forward year ~= the CE detector's, so each K spends a
comparable budget and the comparison isolates WHERE the budget lands (precision),
not HOW MUCH.  Per-arm/K we report total labels used and the all-180 P2 macro-F1
over FQ.  WIN for the paper: an arcface_targeted arm > flat at matched budget.

CPU only (LR head refits); run via slurm_files/run_decouple_arcface.slurm.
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
ARC_SCALE = 30.0                      # exps/cesnet_multimodal_arcface_w16_v01 ARCFACE_S
CE_FLAGS = os.path.join(ROOT, "results/detection_round2/flags_v5_week16.npz")
LABEL_MAP = "/home/anatbr/dataset/CESNET-TLS-Year22_v2/label_mapping.json"

REF_WEEK = 16
N_CLASSES = 180
ALL_CLASSES = np.arange(N_CLASSES)
HEAD_CAP = 150
C_REG = 1.0
HEAD_SEEDS = [1, 2]
N_MIN_REGION = 5                      # min region size to score energy residual (osr_methods)

# ----------------------------------------------------------------------------- data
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


def load_arc_energy_pred(w):
    """Per-flow ArcFace energy (-logsumexp(s*cosine)) and predicted region on the
    embedded subsample. energy higher = more OOD / degraded."""
    d = np.load(os.path.join(ARC_INF, f"WEEK-2022-{w:02d}.npz"))
    eidx = d["embedding_indices"]
    cos = d["cosine_logits"][eidx].astype(np.float64)         # [n, 180]
    z = ARC_SCALE * cos
    energy = -logsumexp(z, axis=1)                            # [n]
    pred = z.argmax(1)                                        # predicted region
    return energy, pred


# ----------------------------------------------------------------- ArcFace detector
def build_arc_energy_residuals(fwd_weeks):
    """Per-(week,class) ArcFace energy RESIDUAL vs the reference-week per-region
    mean (region = predicted application), matching osr_methods' AUROC-0.930
    convention. Higher = more degraded. NaN where region < N_MIN_REGION."""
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
    """Threshold the ArcFace energy residual so total flagged application-weeks
    over the forward year ~= target_total (the CE detector's count). Flags on
    non-NaN residuals only. Returns {w: bool[180]} and the chosen threshold."""
    vals = np.concatenate([res[w][~np.isnan(res[w])] for w in fwd_weeks])
    vals_sorted = np.sort(vals)[::-1]
    if target_total >= len(vals_sorted):
        thr = -np.inf
    else:
        thr = float(vals_sorted[target_total - 1])
    flags = {}
    for w in fwd_weeks:
        r = res[w]
        flags[w] = (~np.isnan(r)) & (r >= thr)
    return flags, thr


# ------------------------------------------------------------------- CE detector
def load_ce_flags(fwd_weeks):
    d = np.load(CE_FLAGS)
    by_w = {int(wk): d["flags"][i].astype(bool) for i, wk in enumerate(d["weeks"])}
    return {w: by_w[w] for w in fwd_weeks}


# --------------------------------------------------------------- purchase policies
def buy_targeted(w, lab_e, flag_by_week, k):
    """k flows per flagged application present in week w (deterministic per w,c).
    Mirrors ksweep_ours_vs_flat.buy_targeted."""
    fl = flag_by_week[w]
    idx = []
    for c in np.where(fl)[0]:
        ci = np.where(lab_e == c)[0]
        if len(ci) == 0:
            continue
        r = np.random.default_rng(1234567 * w + c)
        idx.append(ci[r.choice(len(ci), min(k, len(ci)), replace=False)])
    return np.concatenate(idx) if idx else np.array([], int)


def buy_flat(w, n_e, b, sel_seed=42):
    """b uniform-random flows in week w. Mirrors ksweep_ours_vs_flat.buy_flat."""
    r = np.random.default_rng(sel_seed * 100000 + w)
    return r.choice(n_e, min(b, n_e), replace=False)


# ------------------------------------------------------------------- macro-F1 (p2)
def macro_f1_all(true, pred, classes=ALL_CLASSES):
    f1 = np.zeros(len(classes))
    for i, c in enumerate(classes):
        tm, pm = true == c, pred == c
        tp = int(np.sum(tm & pm)); fp = int(np.sum(~tm & pm)); fn = int(np.sum(tm & ~pm))
        d = 2 * tp + fp + fn
        f1[i] = 2 * tp / d if d > 0 else 0.0
    return float(np.mean(f1))


# ---------------------------------------------------------------------- head refit
_HEAD = None


def fit_head(Xb, yb):
    """Warm-start multinomial LR head; verbatim from ksweep_ours_vs_flat.fit_head."""
    global _HEAD
    if _HEAD is None:
        _HEAD = LogisticRegression(max_iter=200, C=C_REG, class_weight='balanced',
                                   solver='lbfgs', n_jobs=-1, warm_start=True)
    try:
        _HEAD.fit(Xb, yb)
    except Exception:
        _HEAD = LogisticRegression(max_iter=200, C=C_REG, class_weight='balanced',
                                   solver='lbfgs', n_jobs=-1, warm_start=True)
        _HEAD.fit(Xb, yb)
    _HEAD.max_iter = 30
    return _HEAD


def run_arm(weeks, fqw, purchase, repair_inf):
    """purchase(w, lab_e) -> bought indices (from the CE subsample rows; rows are
    aligned across ArcFace/CE by embedding_indices, so the same rows index both).
    repair_inf = inference dir whose embeddings are used for the head (CE or ArcFace).
    Returns (fq, whole, total_labels, per_week)."""
    global _HEAD; _HEAD = None
    src_emb, src_lab = load_week(repair_inf, REF_WEEK)
    src_X = src_emb.astype(np.float32)
    src_by_class = {int(cc): np.where(src_lab == cc)[0] for cc in np.unique(src_lab)}
    paid_X, paid_y = [], []
    per_week = {}
    cumulative = 0
    for w in weeks:
        # flags/labels come from the CE subsample rows (shared indexing);
        # embeddings for the head come from repair_inf (CE or ArcFace).
        _, lab_e = load_week(CE_INF, w)
        emb_r, lab_r = load_week(repair_inf, w)
        assert np.array_equal(lab_e, lab_r), f"row misalignment wk{w}"
        buy = purchase(w, lab_e)
        held = np.zeros(len(emb_r), bool); held[buy] = True
        Xcur = emb_r[buy].astype(np.float32); ycur = lab_e[buy].astype(np.int64)
        cumulative += len(buy); em = ~held
        p2a = []
        for seed in HEAD_SEEDS:
            rng = np.random.default_rng(seed)
            Xb, yb = [], []
            for cc, ii in src_by_class.items():
                jj = ii[rng.choice(len(ii), min(HEAD_CAP, len(ii)), replace=False)]
                Xb.append(src_X[jj]); yb.append(np.full(len(jj), cc))
            if paid_X:
                Xb.extend(paid_X); yb.extend(paid_y)
            if len(buy):
                Xb.append(Xcur); yb.append(ycur)
            clf = fit_head(np.vstack(Xb), np.concatenate(yb))
            pred = clf.predict(emb_r)
            p2a.append(macro_f1_all(lab_e[em], pred[em]))
        if len(buy):
            paid_X.append(Xcur); paid_y.append(ycur)
        per_week[w] = float(np.mean(p2a))
    fq = float(np.mean([per_week[w] for w in fqw]))
    whole = float(np.mean([per_week[w] for w in weeks]))
    return fq, whole, cumulative, per_week


def frozen_fq(weeks, fqw):
    pw = {}
    for w in weeks:
        emb_e, lab_e = load_week(CE_INF, w)
        d = np.load(os.path.join(CE_INF, f"WEEK-2022-{w:02d}.npz"))
        pred_e = d["pred_labels"][d["embedding_indices"]].astype(int)
        pw[w] = macro_f1_all(lab_e, pred_e)
    return float(np.mean([pw[w] for w in fqw]))


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ks", type=int, nargs="+", default=[5, 10, 20])
    ap.add_argument("--smoke", action="store_true",
                    help="2-week horizon (weeks 17-18), K=10 only")
    ap.add_argument("--out_json",
                    default=os.path.join(ROOT, "results/critics/decouple_arcface_detector.json"))
    ap.add_argument("--out_md",
                    default=os.path.join(ROOT, "results/critics/decouple_arcface_detector.md"))
    ap.add_argument("--out_fig",
                    default=os.path.join(ROOT, "figs/critics/fig_decouple_arcface_vs_flat.png"))
    args = ap.parse_args()

    if args.smoke:
        weeks = [17, 18]
        ks = [10]
    else:
        weeks = list(range(17, 53))
        ks = args.ks
    fqw = [w for w in weeks if w >= 41] or [weeks[-1]]   # smoke has no wk>=41

    for p in (args.out_json, args.out_md, args.out_fig):
        Path(p).parent.mkdir(parents=True, exist_ok=True)

    t_all = time.time()
    froz = frozen_fq(weeks, fqw)
    print(f"frozen (untouched) FQ = {froz:.4f}  (weeks {weeks[0]}..{weeks[-1]}, "
          f"FQ={fqw[0]}..{fqw[-1]})", flush=True)

    # --- detectors ---
    ce_flags = load_ce_flags(weeks)
    ce_total_flagged = int(sum(int(ce_flags[w].sum()) for w in weeks))
    arc_res = build_arc_energy_residuals(weeks)
    arc_flags, arc_thr = calibrate_arc_flags(arc_res, weeks, ce_total_flagged)
    arc_total_flagged = int(sum(int(arc_flags[w].sum()) for w in weeks))
    print(f"CE detector flagged app-weeks   = {ce_total_flagged}", flush=True)
    print(f"ArcFace detector flagged (thr={arc_thr:.4f}) = {arc_total_flagged}", flush=True)

    arms = {}   # arm -> {k -> row}
    rows = []
    for k in ks:
        t0 = time.time()
        # arcface_targeted_ce
        fo1, wo1, T1, _ = run_arm(weeks, fqw,
                                  lambda w, l, k=k: buy_targeted(w, l, arc_flags, k), CE_INF)
        # arcface_targeted_arc
        fo2, wo2, T2, _ = run_arm(weeks, fqw,
                                  lambda w, l, k=k: buy_targeted(w, l, arc_flags, k), ARC_INF)
        # ce_targeted_ce
        fo3, wo3, T3, _ = run_arm(weeks, fqw,
                                  lambda w, l, k=k: buy_targeted(w, l, ce_flags, k), CE_INF)
        # flat at the ArcFace-targeted budget (matched to the headline decouple arm)
        b = int(round(T1 / len(weeks)))
        ff, wf, Tf, _ = run_arm(weeks, fqw,
                                lambda w, l, b=b: buy_flat(w, len(l), b), CE_INF)

        best_arc = max(fo1, fo2)
        winner = "arcface_targeted" if best_arc > ff else ("flat" if ff > best_arc else "tie")
        row = dict(
            k=k,
            flat=dict(total_labels=Tf, per_week=b, fq=round(ff, 4), whole=round(wf, 4)),
            arcface_targeted_ce=dict(total_labels=T1, fq=round(fo1, 4), whole=round(wo1, 4)),
            arcface_targeted_arc=dict(total_labels=T2, fq=round(fo2, 4), whole=round(wo2, 4)),
            ce_targeted_ce=dict(total_labels=T3, fq=round(fo3, 4), whole=round(wo3, 4)),
            delta_arcbest_minus_flat=round(best_arc - ff, 4),
            winner=winner,
            seconds=round(time.time() - t0, 1),
        )
        rows.append(row)
        print(f"k={k:>2} | flat(b={b},T={Tf}) FQ={ff:.4f} | "
              f"arc->CE(T={T1}) FQ={fo1:.4f} | arc->ARC(T={T2}) FQ={fo2:.4f} | "
              f"ce->CE(T={T3}) FQ={fo3:.4f} | Δ(arcbest-flat)={best_arc-ff:+.4f} "
              f"-> {winner}  ({row['seconds']}s)", flush=True)

    any_win = any(r["winner"] == "arcface_targeted" for r in rows)
    verdict = ("WIN: an ArcFace-targeted arm beats flat at matched budget"
               if any_win else
               "NO WIN: flat matches/beats ArcFace-targeted at every K")
    result = dict(
        experiment="decouple_arcface_detector",
        frozen_fq=round(froz, 4),
        reference_ce={"untouched": 0.573, "retrain": 0.806, "flat": 0.727, "medic": 0.700},
        protocol=("P2 all-180 macro-F1, embedding subsample, buyer purchases "
                  "excluded, warm-start LR head (cap150 src, seeds[1,2]), "
                  "FQ=weeks41-52; ArcFace energy=-logsumexp(30*cosine) residual "
                  "vs wk16 per-region mean; ArcFace flag threshold calibrated to "
                  "CE detector's total flagged app-weeks"),
        ce_total_flagged=ce_total_flagged,
        arc_total_flagged=arc_total_flagged,
        arc_energy_threshold=round(arc_thr, 6),
        weeks=[weeks[0], weeks[-1]], fq_weeks=[fqw[0], fqw[-1]],
        smoke=bool(args.smoke),
        rows=rows,
        verdict=verdict,
        seconds_total=round(time.time() - t_all, 1),
    )
    json.dump(result, open(args.out_json, "w"), indent=2)

    # --- markdown table ---
    L = ["# Decouple: ArcFace energy detector -> targeted repair vs FLAT",
         "",
         f"**Verdict: {verdict}**", "",
         f"- frozen (untouched) FQ = {froz:.4f}",
         "- CE reference (all-180 P2 FQ): untouched 0.573 / retrain 0.806 / flat 0.727 / MEDIC 0.700",
         f"- CE detector flagged app-weeks = {ce_total_flagged}; "
         f"ArcFace flagged = {arc_total_flagged} (thr={arc_thr:.4f})",
         f"- metric: all-180 macro-F1 P2 over FQ (weeks {fqw[0]}-{fqw[-1]}); "
         "buyer purchases excluded; matched total budget per K",
         "",
         "| K | flat FQ (T) | arcface->CE FQ (T) | arcface->ARC FQ (T) | ce->CE FQ (T) | Δ(arc_best-flat) | winner |",
         "|---|---|---|---|---|---|---|"]
    for r in rows:
        L.append(
            f"| {r['k']} "
            f"| {r['flat']['fq']:.4f} ({r['flat']['total_labels']}) "
            f"| {r['arcface_targeted_ce']['fq']:.4f} ({r['arcface_targeted_ce']['total_labels']}) "
            f"| {r['arcface_targeted_arc']['fq']:.4f} ({r['arcface_targeted_arc']['total_labels']}) "
            f"| {r['ce_targeted_ce']['fq']:.4f} ({r['ce_targeted_ce']['total_labels']}) "
            f"| {r['delta_arcbest_minus_flat']:+.4f} | {r['winner']} |")
    L += ["",
          "Arms: flat = uniform-random alloc, repair CE space (incumbent). "
          "arcface->CE = ArcFace energy flag, repair CE space (decouple). "
          "arcface->ARC = ArcFace energy flag, repair ArcFace space. "
          "ce->CE = CE detector flag, repair CE space (fork reproduction; "
          "isolates detector vs repair-space)."]
    open(args.out_md, "w").write("\n".join(L) + "\n")

    # --- figure ---
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        ksx = [r["k"] for r in rows]
        fig, ax = plt.subplots(figsize=(6.4, 4.2))
        ax.plot(ksx, [r["flat"]["fq"] for r in rows], "-o", color="#16a085", lw=2, label="flat (repair CE)")
        ax.plot(ksx, [r["arcface_targeted_ce"]["fq"] for r in rows], "-s", color="#2980b9", lw=2, label="arcface flag -> repair CE")
        ax.plot(ksx, [r["arcface_targeted_arc"]["fq"] for r in rows], "-^", color="#8e44ad", lw=2, label="arcface flag -> repair ArcFace")
        ax.plot(ksx, [r["ce_targeted_ce"]["fq"] for r in rows], "--d", color="#c0392b", lw=1.6, label="CE flag -> repair CE")
        ax.axhline(froz, ls=":", color="gray", lw=1.2, label=f"untouched ({froz:.3f})")
        ax.set_xlabel("K (labels per flagged application-week)")
        ax.set_ylabel("all-180 macro-$F_1$ (P2), FQ 41-52")
        ax.set_xticks(ksx)
        ax.set_title("Decouple: ArcFace detector targeted repair vs flat (matched budget)")
        ax.grid(alpha=0.3); ax.legend(fontsize=8, loc="best")
        plt.tight_layout()
        fig.savefig(args.out_fig, dpi=200)
        print("wrote", args.out_fig, flush=True)
    except Exception as e:
        print("figure skipped:", e, flush=True)

    print("\n" + "=" * 70)
    print(verdict)
    print(f"wrote {args.out_json}\n      {args.out_md}")
    print(f"total {result['seconds_total']}s")


if __name__ == "__main__":
    main()
