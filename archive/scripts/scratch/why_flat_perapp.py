#!/usr/bin/env python
"""H2 (shared-head coupling / confusers) + H3 (healthy-app anchoring + droughts)
per-application decomposition of flat (cell D) minus MEDIC (arbitrary detv5 rerun),
final quarter (weeks 41-52) and whole year (17-52).

Inputs (all canonical protocol, shared embedding subsample):
  - MEDIC:  results/inference/baseline_medic_arbitrary_w16/WEEK-2022-XX.npz
            (pred_labels [head seed 1] + labeled_mask, pred_labels_s2 + labeled_mask_s2)
  - Flat:   results/inference/baseline_flat_bankrefit_w16_sel42/WEEK-2022-XX.npz
            (pred_labels, pred_labels_s2, shared labeled_mask)
  - Frozen: results/inference_auditfix/week_16_vanilla_bs64 (pred_labels[embedding_indices])
  - Flags:  results/detection_round2/flags_v5_week16.npz
  - Panel:  figs/isolation_w16/isolation_scores_cache.npz (Ntrue, F1_true, f1_ref)

P2 convention: per-week macro-F1 over all 180 applications, absent -> 0, on the
eval mask (~ that method's own held purchases), mean over the 2 head seeds.
Macro-F1 = mean over apps, so the flat-minus-MEDIC gap decomposes exactly into
per-application (and per app-week) contributions.
Cross-checks: weekly MEDIC macro vs figs/repair/maintenance_p2_metrics.json
["per_week"]["MEDIC (ours)"], weekly flat macro vs cell D metrics.json.
"""
import json
import os

import numpy as np

ROOT = "/home/anatbr/students/noamshakedc/da4etc"
INF = os.path.join(ROOT, "results/inference_auditfix/week_16_vanilla_bs64")
MED = os.path.join(ROOT, "results/inference/baseline_medic_arbitrary_w16")
FLAT = os.path.join(ROOT, "results/inference/baseline_flat_bankrefit_w16_sel42")
FLAT7 = os.path.join(ROOT, "results/inference/baseline_flat_bankrefit_w16_sel7")
NC = 180
WEEKS = list(range(17, 53))
FQ = [w for w in WEEKS if w >= 41]

FL = np.load(os.path.join(ROOT, "results/detection_round2/flags_v5_week16.npz"))
flags = {int(w): FL["flags"][i] for i, w in enumerate(FL["weeks"])}
Z = np.load(os.path.join(ROOT, "figs/isolation_w16/isolation_scores_cache.npz"), allow_pickle=True)
wn = Z["week_nums"]
row_of = {int(w): i for i, w in enumerate(wn)}
f1ref = Z["f1_ref"]
pres_panel = (Z["Ntrue"] >= 30) & np.isfinite(f1ref)[None, :] & (f1ref[None, :] > 0)
drop = f1ref[None, :] - Z["F1_true"]


def f1_per_class(true, pred):
    """per-class F1 over 180 apps, absent (tp+fn==0) and never-predicted -> 0 (P2 algebra)."""
    tp = np.zeros(NC); fp = np.zeros(NC); fn = np.zeros(NC)
    for c, cnt in zip(*np.unique(true[true == pred], return_counts=True)):
        tp[c] = cnt
    m = true != pred
    for c, cnt in zip(*np.unique(pred[m], return_counts=True)):
        fp[c] = cnt
    for c, cnt in zip(*np.unique(true[m], return_counts=True)):
        fn[c] = cnt
    den = 2 * tp + fp + fn
    out = np.zeros(NC)
    nz = den > 0
    out[nz] = 2 * tp[nz] / den[nz]
    return out, tp, fp, fn


# ---------- per app-week F1 panels ----------
f1M = np.full((len(WEEKS), NC), np.nan)   # MEDIC (mean 2 seeds)
f1F = np.full((len(WEEKS), NC), np.nan)   # flat sel42 (mean 2 seeds)
f1H = np.full((len(WEEKS), NC), np.nan)   # hybrid flags-first sel42 (mean 2 seeds)
f1Z = np.full((len(WEEKS), NC), np.nan)   # frozen deployed (full subsample)
n_sub = np.zeros((len(WEEKS), NC), int)
buyF = np.zeros((len(WEEKS), NC), int)    # flat purchased labels per app-week
buyM = np.zeros((len(WEEKS), NC), int)    # MEDIC current-shot purchases (seed1 mask)
# pooled FQ counts for precision/recall (H2)
pool = {k: dict(tp=np.zeros(NC), fp=np.zeros(NC), fn=np.zeros(NC)) for k in ("M", "F", "Z")}
wkM, wkF = {}, {}

for i, w in enumerate(WEEKS):
    dm = np.load(os.path.join(MED, f"WEEK-2022-{w:02d}.npz"))
    df = np.load(os.path.join(FLAT, f"WEEK-2022-{w:02d}.npz"))
    dz = np.load(os.path.join(INF, f"WEEK-2022-{w:02d}.npz"))
    lab = df["true_labels"]
    assert np.array_equal(lab, dm["true_labels"]), f"week {w}: label mismatch MEDIC vs flat"
    predz = dz["pred_labels"][dz["embedding_indices"]].astype(int)
    n_sub[i] = np.bincount(lab, minlength=NC)
    buyF[i] = np.bincount(lab[df["labeled_mask"]], minlength=NC)
    buyM[i] = np.bincount(lab[dm["labeled_mask"]], minlength=NC)

    # MEDIC: per-seed masks
    a1, tp1, fp1, fn1 = f1_per_class(lab[~dm["labeled_mask"]], dm["pred_labels"][~dm["labeled_mask"]])
    a2, tp2, fp2, fn2 = f1_per_class(lab[~dm["labeled_mask_s2"]], dm["pred_labels_s2"][~dm["labeled_mask_s2"]])
    f1M[i] = (a1 + a2) / 2
    wkM[w] = (a1.mean() + a2.mean()) / 2
    # flat: shared mask, two head seeds
    em = ~df["labeled_mask"]
    b1, tpf1, fpf1, fnf1 = f1_per_class(lab[em], df["pred_labels"][em])
    b2, tpf2, fpf2, fnf2 = f1_per_class(lab[em], df["pred_labels_s2"][em])
    f1F[i] = (b1 + b2) / 2
    wkF[w] = (b1.mean() + b2.mean()) / 2
    z1, tpz, fpz, fnz = f1_per_class(lab, predz)
    f1Z[i] = z1
    dh = np.load(os.path.join(ROOT, f"results/inference/baseline_hybrid_spill_w16_sel42/WEEK-2022-{w:02d}.npz"))
    assert np.array_equal(lab, dh["true_labels"]), f"week {w}: label mismatch hybrid vs flat"
    eh = ~dh["labeled_mask"]
    h1, *_ = f1_per_class(lab[eh], dh["pred_labels"][eh])
    h2_, *_ = f1_per_class(lab[eh], dh["pred_labels_s2"][eh])
    f1H[i] = (h1 + h2_) / 2
    if w in FQ:
        for k, t, p_, n_ in (("M", tp1 + tp2, fp1 + fp2, fn1 + fn2),
                             ("F", tpf1 + tpf2, fpf1 + fpf2, fnf1 + fnf2),
                             ("Z", tpz, fpz, fnz)):
            pool[k]["tp"] += t; pool[k]["fp"] += p_; pool[k]["fn"] += n_

# ---------- cross-checks ----------
ref = json.load(open(os.path.join(ROOT, "figs/repair/maintenance_p2_metrics.json")))["per_week"]["MEDIC (ours)"]
diffs = [abs(wkM[w] - ref[str(w)]) for w in WEEKS if str(w) in ref]
cellD = json.load(open(os.path.join(ROOT, "results/repair/flat_bankrefit_K900_week16_sel42_v01/metrics.json")))["weeks"]
diffF = [abs(wkF[w] - cellD[f"{w:02d}"]["p2_after"]) for w in WEEKS]
print(f"cross-check MEDIC rerun vs official curve: max |diff| = {max(diffs):.5f} over {len(diffs)} weeks")
print(f"cross-check flat panel vs cell D metrics:  max |diff| = {max(diffF):.5f}")
fqi = [WEEKS.index(w) for w in FQ]
print(f"FQ macro: MEDIC {np.mean([wkM[w] for w in FQ]):.4f}  flat {np.mean([wkF[w] for w in FQ]):.4f}  "
      f"frozen {np.mean([f1Z[i].mean() for i in fqi]):.4f}")
print(f"whole:    MEDIC {np.mean(list(wkM.values())):.4f}  flat {np.mean(list(wkF.values())):.4f}")

# ---------- H3: group decomposition of flat - MEDIC ----------
def group_of(w, c, ns):
    r = row_of[w]
    if ns == 0:
        return "absent"
    fl = bool(flags[w][c])
    if not pres_panel[r, c]:
        return "tiny_flagged" if fl else "tiny_unflagged"   # below panel presence (Ntrue<30)
    dg = drop[r, c] > 0.15
    hl = drop[r, c] <= 0.05
    if fl:
        return "flagged_degraded" if dg else ("flagged_healthy" if hl else "flagged_mid")
    return "missed_degraded" if dg else ("healthy_unflagged" if hl else "mid_unflagged")


def decompose(weeks):
    idx = [WEEKS.index(w) for w in weeks]
    res = {}
    for i in idx:
        w = WEEKS[i]
        for c in range(NC):
            g = group_of(w, c, n_sub[i, c])
            d = res.setdefault(g, dict(contrib=0.0, contrib_FH=0.0, n=0,
                                       f1M=0.0, f1H=0.0, f1F=0.0, f1Z=0.0, buyF=0, buyM=0))
            d["contrib"] += (f1F[i, c] - f1M[i, c]) / (NC * len(weeks))
            d["contrib_FH"] += (f1F[i, c] - f1H[i, c]) / (NC * len(weeks))
            d["n"] += 1
            d["f1M"] += f1M[i, c]; d["f1H"] += f1H[i, c]; d["f1F"] += f1F[i, c]; d["f1Z"] += f1Z[i, c]
            d["buyF"] += int(buyF[i, c]); d["buyM"] += int(buyM[i, c])
    for g, d in res.items():
        d["n"] = int(d["n"])
        for k in ("f1M", "f1H", "f1F", "f1Z"):
            d[k] = round(d[k] / max(d["n"], 1), 4)
        d["contrib"] = round(d["contrib"], 5)
        d["contrib_FH"] = round(d["contrib_FH"], 5)
    return res


for name, wks in (("FINAL QUARTER (41-52)", FQ), ("WHOLE (17-52)", WEEKS)):
    res = decompose(wks)
    tot = sum(d["contrib"] for d in res.values())
    totFH = sum(d["contrib_FH"] for d in res.values())
    print(f"\n=== H3 decomposition, {name}: flat - MEDIC = {tot:+.4f} | flat - hybrid = {totFH:+.4f} ===")
    print(f"{'group':<20}{'app-weeks':>10}{'contrib':>10}{'ctrbFH':>10}{'f1_MEDIC':>10}{'f1_hyb':>10}{'f1_flat':>10}{'f1_frozen':>10}{'buyF':>8}{'buyM':>8}")
    for g, d in sorted(res.items(), key=lambda kv: -abs(kv[1]["contrib"])):
        print(f"{g:<20}{d['n']:>10}{d['contrib']:>+10.4f}{d['contrib_FH']:>+10.4f}{d['f1M']:>10.4f}{d['f1H']:>10.4f}{d['f1F']:>10.4f}{d['f1Z']:>10.4f}{d['buyF']:>8}{d['buyM']:>8}")
    if name.startswith("FINAL"):
        fq_groups = {g: d for g, d in res.items()}

# ---------- H2: top-20 flagged apps by lost F1, precision vs recall in FQ ----------
fq_rows = [row_of[w] for w in FQ]
lost = np.nanmean(drop[fq_rows], 0)
ever_flagged_fq = np.zeros(NC, bool)
for w in FQ:
    ever_flagged_fq |= flags[w]
present_fq = pres_panel[fq_rows].any(0)
cand = np.where(ever_flagged_fq & present_fq)[0]
top = cand[np.argsort(-lost[cand])][:20]


def pr(k, c):
    tp, fp, fn = pool[k]["tp"][c], pool[k]["fp"][c], pool[k]["fn"][c]
    p = tp / (tp + fp) if tp + fp > 0 else 0.0
    r = tp / (tp + fn) if tp + fn > 0 else 0.0
    return p, r


print("\n=== H2: top-20 flagged apps by FQ lost F1 (f1ref - frozen F1): precision/recall pooled over FQ ===")
print(f"{'app':>4}{'lost':>7} | {'P_froz':>7}{'R_froz':>7} | {'P_MEDIC':>8}{'R_MEDIC':>8} | {'P_flat':>7}{'R_flat':>7} | {'dP(M-F)':>8}{'dR(M-F)':>8}")
h2 = []
for c in top:
    pz, rz = pr("Z", c); pm, rm = pr("M", c); pf, rf = pr("F", c)
    h2.append(dict(app=int(c), lost=round(float(lost[c]), 3),
                   P_frozen=round(pz, 3), R_frozen=round(rz, 3),
                   P_medic=round(pm, 3), R_medic=round(rm, 3),
                   P_flat=round(pf, 3), R_flat=round(rf, 3)))
    print(f"{c:>4}{lost[c]:>7.3f} | {pz:>7.3f}{rz:>7.3f} | {pm:>8.3f}{rm:>8.3f} | {pf:>7.3f}{rf:>7.3f} | {pm-pf:>+8.3f}{rm-rf:>+8.3f}")
mp = np.mean([x["P_medic"] - x["P_flat"] for x in h2])
mr = np.mean([x["R_medic"] - x["R_flat"] for x in h2])
print(f"top-20 mean: MEDIC-flat precision {mp:+.3f}, recall {mr:+.3f}")
mzp = np.mean([x["P_medic"] - x["P_frozen"] for x in h2]); mzr = np.mean([x["R_medic"] - x["R_frozen"] for x in h2])
fzp = np.mean([x["P_flat"] - x["P_frozen"] for x in h2]); fzr = np.mean([x["R_flat"] - x["R_frozen"] for x in h2])
print(f"top-20 mean vs frozen: MEDIC dP {mzp:+.3f} dR {mzr:+.3f} | flat dP {fzp:+.3f} dR {fzr:+.3f}")

# ---------- drought detail: tiny apps ----------
tiny = np.where((n_sub.mean(0) > 0) & (np.median(n_sub, 0) < 15))[0]
never_flagged = np.array([c for c in range(NC) if not any(flags[w][c] for w in WEEKS)])
tinyN = np.intersect1d(tiny, never_flagged)
fqiF = f1F[fqi].mean(0); fqiM = f1M[fqi].mean(0)
print(f"\ndrought: {len(tiny)} apps with median weekly subsample volume <15; {len(tinyN)} of them never flagged")
print(f"  their FQ mean F1: MEDIC {np.nanmean(fqiM[tinyN]):.4f} flat {np.nanmean(fqiF[tinyN]):.4f}; "
      f"flat bought {int(buyF[:, tinyN].sum())} labels on them over the year, MEDIC {int(buyM[:, tinyN].sum())}")

# ---------- bank composition at FQ start (H4 tie-in) ----------
b41F = buyF[:WEEKS.index(41)].sum(0); b41M_cur = buyM[:WEEKS.index(41)].sum(0)
b41M_paid = np.array([10 * sum(1 for w in WEEKS if w < 41 and flags[w][c]) for c in range(NC)])
print(f"\nbank at week 41: flat purchased rows total {int(b41F.sum())} over {(b41F>0).sum()} apps "
      f"(median {int(np.median(b41F[b41F>0]))}/app); MEDIC paid-rule rows total ~{int(b41M_paid.sum())} "
      f"over {(b41M_paid>0).sum()} apps (median {int(np.median(b41M_paid[b41M_paid>0]))}/app)")

json.dump(dict(fq_decomposition={g: d for g, d in decompose(FQ).items()},
               whole_decomposition={g: d for g, d in decompose(WEEKS).items()},
               h2_top20=h2,
               fq_totals=dict(medic=float(np.mean([wkM[w] for w in FQ])),
                              flat=float(np.mean([wkF[w] for w in FQ]))),
               whole_totals=dict(medic=float(np.mean(list(wkM.values()))),
                                 flat=float(np.mean(list(wkF.values())))),
               crosscheck=dict(medic_vs_official_max=float(max(diffs)), flat_vs_cellD_max=float(max(diffF)))),
          open(os.path.join(ROOT, "results/critics/why_flat_perapp.json"), "w"), indent=1)
print("-> results/critics/why_flat_perapp.json")
