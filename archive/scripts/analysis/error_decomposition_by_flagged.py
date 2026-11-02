#!/usr/bin/env python
"""ERROR DECOMPOSITION BY DETECTOR-FLAGGED STATUS: on the apps MEDIC CORRECTS,
does MEDIC win -- and does FLAT's aggregate edge come from the tail MEDIC never
touches?

This is a sharper cut than error_decomposition_by_group.py (which split by
GROUND-TRUTH degraded/stable). Here we split the 180 apps in the FQ window
(weeks 41-52) by whether MEDIC's BBSE detector (flags_v5_week16) actually FLAGGED
them -- i.e. whether MEDIC spent labels on them:

  CORRECTED : app flagged in >=1 FQ week (present in FQ). MEDIC bought labels here.
  REST      : app never flagged in any FQ week (present in FQ). MEDIC never touched.

We ALSO produce the 2x2 CROSS of {flagged, unflagged} x {ground-truth degraded,
stable}. The key cell is UNFLAGGED & DEGRADED: apps that truly degraded but MEDIC
never flagged, so only flat's blanket labeling reaches them. If flat's aggregate
edge concentrates there, flat wins by helping the tail MEDIC misses, not by
beating MEDIC where MEDIC works.

MEDIC = our method ("Maintaining Encrypted-Traffic Classifiers with Almost No
Labels"). Its detector is the BBSE-corrected entropy residual (flags_v5_week16),
so the bbse_targeted arm below IS MEDIC.

Arms {untouched, flat, bbse_targeted(=MEDIC)}. The arcface arm is DROPPED (not
needed for this cut). The warm-fit run_arm machinery is imported verbatim from
error_decomposition_by_group.py; the ONLY change is grouping / reporting.

Groups: for each arm we report, per group (corrected, rest, and each of the 4
2x2 cells): the pooled-FQ group macro-F1 and Delta vs untouched. Then verdicts:
  - Does MEDIC beat flat ON THE CORRECTED apps?
  - How much of flat's aggregate edge comes from the unflagged&degraded cell
    (count-weighted attribution)?
  - No poaching: MEDIC not going negative on unflagged / stable apps.

CPU only. Full run via slurm_files/run_error_decomp_flagged.slurm.
"""
import argparse, json, os, sys, time
from pathlib import Path
import numpy as np

ROOT = "/home/anatbr/students/noamshakedc/da4etc"
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts/analysis"))

# reuse the machinery verbatim -- data loading, GT groups, purchase policies,
# per-app F1, run_arm/frozen_arm, pooled_group_f1
import error_decomposition_by_group as G
from error_decomposition_by_group import (
    CE_INF, CE_FLAGS, REF_WEEK, N_CLASSES,
    build_ground_truth, load_ce_flags, buy_targeted, buy_flat,
    run_arm, frozen_arm, group_membership, pooled_group_f1,
)


def flagged_membership(ce_flags, present_fq, fqw):
    """CORRECTED = flagged in >=1 FQ week AND present in FQ (MEDIC spent labels).
    REST = present in FQ but never flagged in any FQ week."""
    ever_flag = np.zeros(N_CLASSES, bool)
    for w in fqw:
        ever_flag |= ce_flags[w]
    corrected = ever_flag & present_fq
    rest = (~ever_flag) & present_fq
    return corrected, rest, ever_flag


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--fit", choices=["warm", "cold"], default="warm")
    ap.add_argument("--weeks", type=int, nargs=2, default=[17, 52])
    ap.add_argument("--out_json",
                    default=os.path.join(ROOT, "results/critics/error_decomposition_by_flagged.json"))
    ap.add_argument("--out_md",
                    default=os.path.join(ROOT, "results/critics/error_decomposition_by_flagged.md"))
    ap.add_argument("--out_fig",
                    default=os.path.join(ROOT, "figs/critics/fig_error_decomposition_by_flagged.png"))
    args = ap.parse_args()
    for p in (args.out_json, args.out_md, args.out_fig):
        Path(p).parent.mkdir(parents=True, exist_ok=True)

    lo, hi = args.weeks
    weeks = list(range(lo, hi + 1))
    fqw = [w for w in weeks if w >= 41] or [weeks[-1]]
    t_all = time.time()
    print(f"fit={args.fit} K={args.k} weeks={weeks[0]}..{weeks[-1]} FQ={fqw[0]}..{fqw[-1]}",
          flush=True)

    # ground-truth groups (for the 2x2 cross) + detector-flagged groups
    gt, f1_ref = build_ground_truth(weeks)
    degraded, stable, present_fq = group_membership(gt, fqw)
    ce_flags = load_ce_flags(weeks)
    ce_total = int(sum(int(ce_flags[w].sum()) for w in weeks))
    corrected, rest, ever_flag_fq = flagged_membership(ce_flags, present_fq, fqw)

    # 2x2 cells (all restricted to present-in-FQ)
    cell = {
        "flagged_degraded":   ever_flag_fq & degraded & present_fq,
        "flagged_stable":     ever_flag_fq & stable & present_fq,
        "unflagged_degraded": (~ever_flag_fq) & degraded & present_fq,
        "unflagged_stable":   (~ever_flag_fq) & stable & present_fq,
    }
    cell_counts = {k: int(v.sum()) for k, v in cell.items()}
    n_corrected = int(corrected.sum())
    n_rest = int(rest.sum())
    n_grey = int((present_fq & ~degraded & ~stable).sum())

    print(f"FQ present apps: {int(present_fq.sum())}  CORRECTED(flagged>=1 FQ wk)="
          f"{n_corrected}  REST(never flagged FQ)={n_rest}", flush=True)
    print(f"2x2 cells: {cell_counts}  (grey-zone present {n_grey})", flush=True)
    print(f"CE detector total flagged app-weeks (all weeks)={ce_total}", flush=True)

    # ---- arms: untouched / bbse_targeted(=MEDIC) / flat (matched budget) ----
    print("running untouched (frozen) ...", flush=True)
    untouched = frozen_arm(weeks, fqw)
    print(f"  untouched done ({round(time.time()-t_all)}s)", flush=True)

    print("running bbse_targeted (=MEDIC) ...", flush=True)
    medic = run_arm(weeks, fqw,
                    lambda w, l: buy_targeted(w, l, ce_flags, args.k), CE_INF, args.fit)
    T_medic = medic["total_labels"]
    print(f"  MEDIC done T={T_medic} ({round(time.time()-t_all)}s)", flush=True)

    b = int(round(T_medic / len(weeks)))
    print(f"running flat (b={b}/wk, matched to MEDIC budget) ...", flush=True)
    flat = run_arm(weeks, fqw, lambda w, l: buy_flat(w, len(l), b), CE_INF, args.fit)
    print(f"  flat done T={flat['total_labels']} ({round(time.time()-t_all)}s)", flush=True)

    arms = {"untouched": untouched, "flat": flat, "bbse_targeted": medic}

    def agg_scalar(a):
        return float(np.mean([a["per_week_scalar"][w] for w in fqw]))

    # group sets to report: corrected/rest + the 4 cells + present (agg sanity)
    group_sets = {
        "corrected": corrected,
        "rest": rest,
        **cell,
        "present": present_fq,
    }

    table = {}
    for name, a in arms.items():
        row = {"agg_scalar": round(agg_scalar(a), 4),
               "total_labels": a["total_labels"]}
        for gname, gmask in group_sets.items():
            row[gname] = round(pooled_group_f1(a["fq_true"], a["fq_pred"], gmask), 4)
        table[name] = row

    u = table["untouched"]
    for name in table:
        for gname in group_sets:
            table[name][f"delta_{gname}"] = round(table[name][gname] - u[gname], 4)
        table[name]["delta_agg"] = round(table[name]["agg_scalar"] - u["agg_scalar"], 4)

    # ---- attribution: decompose flat-minus-MEDIC aggregate edge into cells ----
    # over present-in-FQ apps partitioned by the 4 cells + grey zone.
    n_present = int(present_fq.sum())
    grey_mask = present_fq & ~degraded & ~stable
    attr_sets = dict(cell)
    attr_sets["grey"] = grey_mask
    attribution_cells = {}
    recon = 0.0
    for gname, gmask in attr_sets.items():
        cnt = int(gmask.sum())
        g_flat = pooled_group_f1(flat["fq_true"], flat["fq_pred"], gmask)
        g_medic = pooled_group_f1(medic["fq_true"], medic["fq_pred"], gmask)
        d = 0.0 if (np.isnan(g_flat) or np.isnan(g_medic)) else (g_flat - g_medic)
        contrib = (cnt / n_present) * d if n_present else 0.0
        recon += contrib
        attribution_cells[gname] = dict(
            count=cnt,
            flat_group_f1=None if np.isnan(g_flat) else round(g_flat, 4),
            medic_group_f1=None if np.isnan(g_medic) else round(g_medic, 4),
            flat_minus_medic=round(d, 4),
            count_weighted_contrib=round(contrib, 4),
        )
    actual_gap_pooled = round(table["flat"]["present"] - table["bbse_targeted"]["present"], 4)
    actual_gap_scalar = round(table["flat"]["agg_scalar"] - table["bbse_targeted"]["agg_scalar"], 4)

    # share of flat's edge from unflagged&degraded (the tail MEDIC never touches)
    unflag_deg_contrib = attribution_cells["unflagged_degraded"]["count_weighted_contrib"]
    unflag_contrib = (attribution_cells["unflagged_degraded"]["count_weighted_contrib"]
                      + attribution_cells["unflagged_stable"]["count_weighted_contrib"])
    share_unflag_deg = (round(unflag_deg_contrib / recon, 3)
                        if abs(recon) > 1e-9 else None)
    share_unflag = (round(unflag_contrib / recon, 3) if abs(recon) > 1e-9 else None)

    # ---- verdicts ----
    medic_beats_flat_on_corrected = table["bbse_targeted"]["corrected"] > table["flat"]["corrected"]
    medic_beats_flat_on_flagged_degraded = (
        table["bbse_targeted"]["flagged_degraded"] > table["flat"]["flagged_degraded"])
    # poaching: MEDIC going negative vs untouched on apps it never flagged
    poaching_rest = table["bbse_targeted"]["delta_rest"] < 0
    poaching_unflag_stable = table["bbse_targeted"]["delta_unflagged_stable"] < 0
    poaching_flag_stable = table["bbse_targeted"]["delta_flagged_stable"] < 0

    if medic_beats_flat_on_corrected:
        v_corr = ("MEDIC WINS WHERE IT SPENT: on the apps MEDIC actually corrected "
                  "(flagged in FQ), MEDIC's group macro-F1 beats flat's -- flat only "
                  "wins the aggregate via apps MEDIC never touched.")
    else:
        v_corr = ("MEDIC DOES NOT WIN ON ITS OWN TURF: even on the apps MEDIC flagged "
                  "and spent its whole budget on, flat matches/beats MEDIC. The "
                  "aggregate loss is not just an untouched-tail artifact.")

    result = dict(
        experiment="error_decomposition_by_flagged",
        note=("MEDIC = our method; bbse_targeted arm uses flags_v5_week16 (BBSE "
              "detector) = MEDIC. arcface arm dropped. Split by DETECTOR-FLAGGED "
              "status (which apps MEDIC corrected) + 2x2 with ground-truth deg/stable."),
        fit_mode=args.fit, k=args.k,
        weeks=[weeks[0], weeks[-1]], fq_weeks=[fqw[0], fqw[-1]],
        groups=dict(
            fq_present_apps=n_present,
            corrected_apps=n_corrected, rest_apps=n_rest,
            grey_zone_apps=n_grey,
            cell_counts=cell_counts,
            definition=("CORRECTED = flagged by BBSE detector in >=1 FQ week & present; "
                        "REST = present but never flagged in FQ. Cells restricted to "
                        "present-in-FQ; deg/stable via full-window GT (DELTA_DEG=%.2f, "
                        "EPS_HEALTHY=%.2f, N_MIN=%d)." % (G.DELTA_DEG, G.EPS_HEALTHY, G.N_MIN)),
        ),
        detectors=dict(ce_total_flagged=ce_total),
        table=table,
        attribution=dict(
            cells=attribution_cells,
            reconstructed_gap=round(recon, 4),
            actual_gap_pooled=actual_gap_pooled,
            actual_gap_scalar=actual_gap_scalar,
            share_of_flat_edge_from_unflagged_degraded=share_unflag_deg,
            share_of_flat_edge_from_all_unflagged=share_unflag,
        ),
        verdict_medic_beats_flat_on_corrected=bool(medic_beats_flat_on_corrected),
        verdict_medic_beats_flat_on_flagged_degraded=bool(medic_beats_flat_on_flagged_degraded),
        verdict_poaching=dict(
            rest=bool(poaching_rest),
            unflagged_stable=bool(poaching_unflag_stable),
            flagged_stable=bool(poaching_flag_stable),
        ),
        verdict=v_corr,
        seconds_total=round(time.time() - t_all, 1),
    )
    json.dump(result, open(args.out_json, "w"), indent=2)

    # ---- markdown ----
    L = ["# Error decomposition by detector-flagged status: MEDIC vs flat "
         "(K=%d, %s fit)" % (args.k, args.fit), "",
         f"**Verdict: {v_corr}**", "",
         "MEDIC = our method (BBSE-detector-targeted repair, `bbse_targeted`). "
         "This cut splits the 180 apps by whether MEDIC's detector FLAGGED them in "
         "the FQ window (i.e. whether MEDIC spent labels on them), not by "
         "ground-truth degradation.",
         "",
         f"- FQ present apps: {n_present}. "
         f"**CORRECTED** (flagged >=1 FQ week) = {n_corrected}; "
         f"**REST** (never flagged in FQ) = {n_rest}.",
         f"- 2x2 cells (present-in-FQ): flagged&degraded={cell_counts['flagged_degraded']}, "
         f"flagged&stable={cell_counts['flagged_stable']}, "
         f"unflagged&degraded={cell_counts['unflagged_degraded']}, "
         f"unflagged&stable={cell_counts['unflagged_stable']} "
         f"(grey-zone present {n_grey}).",
         f"- CE/BBSE detector flagged {ce_total} app-weeks total; flat budget matched "
         f"to MEDIC's total.",
         "",
         "## Corrected vs Rest",
         "",
         "| Arm | agg all-180 | CORRECTED F1 | REST F1 | Delta_agg | Delta_corrected | "
         "Delta_rest | labels |",
         "|---|---|---|---|---|---|---|---|"]
    order = ["untouched", "flat", "bbse_targeted"]
    disp = {"untouched": "untouched", "flat": "flat", "bbse_targeted": "MEDIC (bbse_targeted)"}
    for name in order:
        t = table[name]
        L.append(f"| {disp[name]} | {t['agg_scalar']:.4f} | {t['corrected']:.4f} | "
                 f"{t['rest']:.4f} | {t['delta_agg']:+.4f} | "
                 f"{t['delta_corrected']:+.4f} | {t['delta_rest']:+.4f} | "
                 f"{t['total_labels']} |")
    L += ["", "## 2x2 cross: flagged x ground-truth (F1 / Delta vs untouched)", "",
          "| Arm | flag&deg | flag&stab | unflag&deg | unflag&stab |",
          "|---|---|---|---|---|"]
    cellkeys = ["flagged_degraded", "flagged_stable", "unflagged_degraded", "unflagged_stable"]
    for name in order:
        t = table[name]
        cells_str = " | ".join(
            f"{t[c]:.4f} ({t['delta_'+c]:+.4f})" for c in cellkeys)
        L.append(f"| {disp[name]} | {cells_str} |")
    L += ["",
          f"Cell counts: flag&deg={cell_counts['flagged_degraded']}, "
          f"flag&stab={cell_counts['flagged_stable']}, "
          f"unflag&deg={cell_counts['unflagged_degraded']}, "
          f"unflag&stab={cell_counts['unflagged_stable']}.",
          "",
          "## Count-weighted attribution of flat's aggregate edge (flat - MEDIC)",
          "",
          "| cell | n | flat F1 | MEDIC F1 | flat-MEDIC | cw-contrib |",
          "|---|---|---|---|---|---|"]
    for gname in ["flagged_degraded", "flagged_stable", "unflagged_degraded",
                  "unflagged_stable", "grey"]:
        ac = attribution_cells[gname]
        ff = "n/a" if ac["flat_group_f1"] is None else f"{ac['flat_group_f1']:.4f}"
        mf = "n/a" if ac["medic_group_f1"] is None else f"{ac['medic_group_f1']:.4f}"
        L.append(f"| {gname} | {ac['count']} | {ff} | {mf} | "
                 f"{ac['flat_minus_medic']:+.4f} | {ac['count_weighted_contrib']:+.4f} |")
    L += [f"| **reconstructed gap** | | | | | **{recon:+.4f}** |",
          "",
          f"Actual flat-minus-MEDIC gap (pooled present) = {actual_gap_pooled:+.4f}; "
          f"(per-week scalar) = {actual_gap_scalar:+.4f}.",
          f"Share of flat's (reconstructed) edge from the **unflagged&degraded** cell "
          f"= {share_unflag_deg}; from all unflagged = {share_unflag}.",
          "",
          "### Verdicts",
          f"- MEDIC beats flat on the CORRECTED apps: "
          f"{medic_beats_flat_on_corrected} "
          f"(MEDIC {table['bbse_targeted']['corrected']:.4f} vs flat "
          f"{table['flat']['corrected']:.4f}).",
          f"- MEDIC beats flat on flagged&degraded: "
          f"{medic_beats_flat_on_flagged_degraded} "
          f"(MEDIC {table['bbse_targeted']['flagged_degraded']:.4f} vs flat "
          f"{table['flat']['flagged_degraded']:.4f}).",
          f"- Poaching (MEDIC negative vs untouched): rest={poaching_rest}, "
          f"unflagged&stable={poaching_unflag_stable}, "
          f"flagged&stable={poaching_flag_stable}.",
          "",
          "**Plain English:** " + (
              "flat's aggregate edge is dominated by the unflagged&degraded tail -- "
              "apps that truly degraded but MEDIC never flagged, so only flat's "
              "blanket labeling reaches them. Where MEDIC does spend "
              "(corrected/flagged apps) it holds its own."
              if (share_unflag_deg is not None and share_unflag_deg > 0.5)
              else "flat's edge is NOT concentrated in the unflagged&degraded tail; "
                   "flat also out-gains MEDIC on flagged apps, so the loss is not "
                   "purely a coverage/detection-miss artifact.") ,
          ]
    open(args.out_md, "w").write("\n".join(L) + "\n")

    # ---- figure: grouped bars, Delta vs untouched across corrected/rest + cells ----
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        groups_plot = ["corrected", "rest", "flagged_degraded", "flagged_stable",
                       "unflagged_degraded", "unflagged_stable"]
        glabels = [f"CORRECTED\n(n={n_corrected})", f"REST\n(n={n_rest})",
                   f"flag&deg\n(n={cell_counts['flagged_degraded']})",
                   f"flag&stab\n(n={cell_counts['flagged_stable']})",
                   f"unflag&deg\n(n={cell_counts['unflagged_degraded']})",
                   f"unflag&stab\n(n={cell_counts['unflagged_stable']})"]
        arms_plot = ["flat", "bbse_targeted"]
        arm_lab = {"flat": "flat", "bbse_targeted": "MEDIC"}
        colors = {"flat": "#2980b9", "bbse_targeted": "#c0392b"}
        x = np.arange(len(groups_plot)); w = 0.38
        fig, ax = plt.subplots(figsize=(11.5, 5.0))
        for i, a in enumerate(arms_plot):
            vals = [table[a][f"delta_{g}"] for g in groups_plot]
            bars = ax.bar(x + (i - 0.5) * w, vals, w, color=colors[a], label=arm_lab[a])
            for r in bars:
                h = r.get_height()
                ax.annotate(f"{h:+.3f}", (r.get_x() + r.get_width()/2, h),
                            ha="center", va="bottom" if h >= 0 else "top", fontsize=7)
        ax.axhline(0, color="k", lw=0.8)
        ax.axvline(1.5, color="grey", ls="--", lw=0.8)
        ax.text(0.5, ax.get_ylim()[1]*0.95, "flagged-status split", ha="center", fontsize=9)
        ax.text(3.5, ax.get_ylim()[1]*0.95, "2x2 (flagged x GT)", ha="center", fontsize=9)
        ax.set_xticks(x); ax.set_xticklabels(glabels, fontsize=8)
        ax.set_ylabel(r"$\Delta$ group macro-$F_1$ vs untouched (FQ 41-52)")
        ax.set_title("MEDIC vs flat by detector-flagged status\n"
                     f"(K={args.k}, {args.fit} fit; flat budget matched to MEDIC)")
        ax.grid(alpha=0.3, axis="y"); ax.legend(loc="best", fontsize=9)
        plt.tight_layout()
        fig.savefig(args.out_fig, dpi=200)
        print("wrote", args.out_fig, flush=True)
    except Exception as e:
        print("figure skipped:", e, flush=True)

    print("\n" + "=" * 70)
    print(v_corr)
    for name in order:
        t = table[name]
        print(f"  {disp[name]:24s} agg={t['agg_scalar']:.4f}  "
              f"corr={t['corrected']:.4f} (d{t['delta_corrected']:+.4f})  "
              f"rest={t['rest']:.4f} (d{t['delta_rest']:+.4f})")
    print(f"share of flat edge from unflagged&degraded = {share_unflag_deg}")
    print(f"wrote {args.out_json}\n      {args.out_md}")
    print(f"total {result['seconds_total']}s")


if __name__ == "__main__":
    main()
