#!/usr/bin/env python
"""H1 (base rate / coverage overlap) + H4 (budget timing) for the
why-flat-beats-targeting investigation. CPU, ~1 min, login-node OK.

Uses only existing artifacts:
  - flags: results/detection_round2/flags_v5_week16.npz
  - flat purchases (cell D): results/inference/baseline_flat_bankrefit_w16_sel{42,7}/WEEK-2022-XX.npz
  - panel cache: figs/isolation_w16/isolation_scores_cache.npz (Ntrue, F1_true, f1ref)
MEDIC per-week spend is recomputed exactly from the deterministic adaptive rule
kc = min(10, max(5, n_c - 10)) over repairable = flagged & n_c>=15 (verify sum == 32,890).
"""
import json
import os

import numpy as np

ROOT = "/home/anatbr/students/noamshakedc/da4etc"
FL = np.load(os.path.join(ROOT, "results/detection_round2/flags_v5_week16.npz"))
flags, weeks = FL["flags"], FL["weeks"]
Z = np.load(os.path.join(ROOT, "figs/isolation_w16/isolation_scores_cache.npz"), allow_pickle=True)
wn = Z["week_nums"]
row_of = {int(w): i for i, w in enumerate(wn)}
f1ref = Z["f1_ref"]
pres_panel = (Z["Ntrue"] >= 30) & np.isfinite(f1ref)[None, :] & (f1ref[None, :] > 0)
drop = f1ref[None, :] - Z["F1_true"]
deg_panel = pres_panel & (drop > 0.15)
heal_panel = pres_panel & (drop <= 0.05)

K = 10
out = {"weeks": [], "detection_sanity": {}}

# detection sanity on weeks 17-52 rows
rows = np.array([row_of[int(w)] for w in weeks])
deg = deg_panel[rows]
heal = heal_panel[rows]
out["detection_sanity"] = {
    "recall_on_degraded": float((flags & deg).sum() / deg.sum()),
    "bleed_on_healthy": float((flags & heal).sum() / heal.sum()),
    "total_flags": int(flags.sum()),
    "total_degraded_appweeks": int(deg.sum()),
}

cumM = cumF = 0
for i, w in enumerate(weeks):
    w = int(w)
    d = np.load(os.path.join(ROOT, f"results/inference/baseline_flat_bankrefit_w16_sel42/WEEK-2022-{w:02d}.npz"))
    lab = d["true_labels"]
    n_c = np.bincount(lab, minlength=180)
    fl = flags[i]
    present_sub = n_c > 0
    present_panel_w = pres_panel[row_of[w]]
    repairable = fl & (n_c >= 15)
    kc = np.minimum(K, np.maximum(5, n_c - 10))
    spendM = int(kc[repairable].sum())
    cumM += spendM

    held = d["labeled_mask"]
    buy_lab = lab[held]
    b_c = np.bincount(buy_lab, minlength=180)
    cumF += int(held.sum())

    # second seed for coverage stability
    d7 = np.load(os.path.join(ROOT, f"results/inference/baseline_flat_bankrefit_w16_sel7/WEEK-2022-{w:02d}.npz"))
    b7 = np.bincount(d7["true_labels"][d7["labeled_mask"]], minlength=180)

    out["weeks"].append({
        "week": w,
        "present_sub": int(present_sub.sum()),
        "present_panel": int(present_panel_w.sum()),
        "flagged": int(fl.sum()),
        "flagged_frac_of_present_panel": float((fl & present_panel_w).sum() / max(present_panel_w.sum(), 1)),
        "repairable": int(repairable.sum()),
        "medic_spend": spendM,
        "medic_cum": cumM,
        "flat_spend": int(held.sum()),
        "flat_cum": cumF,
        # overlap: where do flat's 900 land?
        "flat_labels_on_flagged": int(b_c[fl].sum()),
        "flat_labels_on_flagged_frac": float(b_c[fl].sum() / held.sum()),
        "flagged_apps_covered_by_flat_ge1": int(((b_c >= 1) & fl).sum()),
        "flagged_apps_covered_by_flat_ge5": int(((b_c >= 5) & fl).sum()),
        "unflagged_present_apps_covered_by_flat_ge1": int(((b_c >= 1) & ~fl & present_sub).sum()),
        "apps_bought_flat": int((b_c >= 1).sum()),
        "apps_bought_flat_sel7": int((b7 >= 1).sum()),
        "apps_bought_medic": int(repairable.sum()),
        "flagged_missed_by_flat": int((fl & (b_c == 0)).sum()),
        "flagged_missed_by_medic_min15": int((fl & (n_c < 15)).sum()),
    })

wk = out["weeks"]
out["summary"] = {
    "medic_total": cumM,
    "flat_total": cumF,
    "mean_flagged_frac_of_present": float(np.mean([x["flagged_frac_of_present_panel"] for x in wk])),
    "mean_flat_frac_on_flagged": float(np.mean([x["flat_labels_on_flagged_frac"] for x in wk])),
    "mean_flagged_cov_flat_ge1": float(np.mean([x["flagged_apps_covered_by_flat_ge1"] / max(x["flagged"], 1) for x in wk])),
    "mean_unflagged_extra_apps": float(np.mean([x["unflagged_present_apps_covered_by_flat_ge1"] for x in wk])),
    "cum_at": {str(w): {"medic": next(x["medic_cum"] for x in wk if x["week"] == w),
                        "flat": next(x["flat_cum"] for x in wk if x["week"] == w)}
               for w in (20, 25, 30, 35, 41, 52)},
}
p = os.path.join(ROOT, "results/critics/why_flat_h1_h4.json")
json.dump(out, open(p, "w"), indent=1)
print(json.dumps(out["detection_sanity"], indent=1))
print(json.dumps(out["summary"], indent=1))
for x in wk:
    print(f"wk{x['week']:>2} pres={x['present_panel']:>3} flag={x['flagged']:>3} "
          f"({x['flagged_frac_of_present_panel']:.2f}) rep={x['repairable']:>3} "
          f"spendM={x['medic_spend']:>4} cumM={x['medic_cum']:>5} cumF={x['flat_cum']:>5} | "
          f"flat->flagged {x['flat_labels_on_flagged']:>3}/{x['flat_spend']} "
          f"cov>=1 {x['flagged_apps_covered_by_flat_ge1']:>3}/{x['flagged']:>3} "
          f"cov>=5 {x['flagged_apps_covered_by_flat_ge5']:>3} extra_unflagged={x['unflagged_present_apps_covered_by_flat_ge1']:>3}")
print("->", p)
