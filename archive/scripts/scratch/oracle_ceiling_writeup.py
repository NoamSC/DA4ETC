#!/usr/bin/env python
"""
Assemble the oracle-detection-ceiling result: recompute each arm's FQ from the
saved per-week npz EXACTLY as fig_maintenance_p2.p2 (canonical all-180 macro-F1
on the shared embedding subsample, own purchases excluded, true_labels asserted
bit-identical to the vanilla cache), emit the arm table + verdict markdown
(results/critics/oracle_detection_ceiling.md) and the bar figure
(figs/repair/fig_oracle_ceiling.png).

Recompute (NOT the in-script number) is authoritative here: we read each arm's
pred_labels[seed1], hold out its labeled_mask, and run p2 per week -> FQ = mean
weeks 41-52. Also cross-checks against the runner's metrics.json p2_final_quarter.
"""
import glob
import json
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = "/home/anatbr/students/noamshakedc/da4etc"
VAN = os.path.join(ROOT, "results/inference_auditfix/week_16_vanilla_bs64")
N = 180
WEEKS = list(range(17, 53))
FQ = [w for w in WEEKS if w >= 41]

FLAT_REF = 0.728
MEDIC_REF = 0.700


def p2(true, pred):
    f1 = np.zeros(N)
    for c in range(N):
        tm, pm = true == c, pred == c
        tp = int(np.sum(tm & pm)); fp = int(np.sum(~tm & pm)); fn = int(np.sum(tm & ~pm))
        d = 2 * tp + fp + fn
        f1[c] = 2 * tp / d if d > 0 else 0.0
    return float(np.mean(f1))


def sub_info(w):
    v = np.load(os.path.join(VAN, f"WEEK-2022-{w:02d}.npz"))
    return v["true_labels"], v["embedding_indices"]


def recompute_fq(dirname):
    """Canonical P2 recompute from saved npz (seed-1 preds, own purchases excluded)."""
    perweek = {}
    for w in WEEKS:
        p = os.path.join(ROOT, dirname, f"WEEK-2022-{w:02d}.npz")
        if not os.path.exists(p):
            continue
        d = np.load(p)
        t_v, sub = sub_info(w)
        t, pr = d["true_labels"], d["pred_labels"]
        # this dir's npz store the subsample rows already (len == len(sub)),
        # true_labels == t_v[sub]; assert bit-identity.
        assert len(t) == len(sub), f"{dirname} wk{w}: n={len(t)} != subsample {len(sub)}"
        assert np.array_equal(t, t_v[sub]), f"{dirname} wk{w}: true_labels not bit-identical to vanilla subsample"
        keep = np.ones(len(t), bool)
        if "labeled_mask" in d.files:
            keep = ~d["labeled_mask"].astype(bool)
        perweek[w] = p2(t[keep], pr[keep])
    fq = float(np.mean([perweek[w] for w in FQ if w in perweek])) if perweek else float("nan")
    whole = float(np.mean([perweek[w] for w in perweek])) if perweek else float("nan")
    return fq, whole, perweek


def metrics_fq(tag):
    p = os.path.join(ROOT, f"results/repair/{tag}_v01/metrics.json")
    if not os.path.exists(p):
        return None
    m = json.load(open(p))
    return m


def main():
    # arm -> (npz dir, metrics tag, label)
    arms = [
        ("ARM 1  oracle-drift K=10 (perfect which-app)", "results/inference/oracle_oracle_drift", "oracle_oracle_drift"),
        ("ARM 2  oracle-drift budget-matched (~900/wk on drifted)", "results/inference/oracle_oracle_budgetmatched", "oracle_oracle_budgetmatched"),
        ("ARM 3  oracle-drift + confusers (~900/wk, both sides)", "results/inference/oracle_oracle_confusers", "oracle_oracle_confusers"),
        ("ARM 4  oracle-errors (flow-level, <=900/wk)", "results/inference/oracle_oracle_errors_sel42", "oracle_oracle_errors_sel42"),
        ("flat (re-anchor sel42)", "results/inference/oracle_flat_sel42", "oracle_flat_sel42"),
        ("flat (re-anchor sel7)", "results/inference/oracle_flat_sel7", "oracle_flat_sel7"),
    ]
    rows = []
    for label, d, tag in arms:
        if not os.path.isdir(os.path.join(ROOT, d)) or \
           len(glob.glob(os.path.join(ROOT, d, "WEEK-2022-*.npz"))) < 30:
            print(f"MISSING: {label} ({d})")
            continue
        fq, whole, pw = recompute_fq(d)
        m = metrics_fq(tag)
        lbwk = m.get("labels_per_week_avg") if m else None
        lbwk_fq = m.get("labels_per_week_fq_avg") if m else None
        script_fq = m.get("p2_final_quarter") if m else None
        rows.append(dict(label=label, tag=tag, fq=fq, whole=whole,
                         labels_wk=lbwk, labels_wk_fq=lbwk_fq, script_fq=script_fq))
        chk = f"(script {script_fq:.4f}, |d| {abs(fq-script_fq):.4f})" if script_fq else ""
        print(f"{label:52s} FQ {fq:.4f}  whole {whole:.4f}  labels/wk {lbwk}  {chk}", flush=True)

    # ---- table + verdict markdown ----
    oracle_arms = [r for r in rows if r["label"].startswith("ARM")]
    ceiling = max(oracle_arms, key=lambda r: r["fq"]) if oracle_arms else None

    lines = []
    lines.append("# Oracle-detection ceiling of targeted repair (CESNET-TLS W16, full year)\n")
    lines.append("**Question.** On full CESNET-TLS drift is broad (~54% of apps flagged/week), so\n"
                 "flat random labeling (FQ 0.728) beats the real MEDIC detector (FQ 0.700) at matched\n"
                 "~32.5k budget (`why_flat_beats_targeting.md`). This note measures the CEILING of\n"
                 "targeted repair under PERFECT (oracle) detection, to decide whether beating flat is a\n"
                 "detection-quality problem or a fundamental allocation limit.\n")
    lines.append("**Protocol (canonical).** all-180 macro-F1 (absent->0) on the shared 10% embedding\n"
                 "subsample of `results/inference_auditfix/week_16_vanilla_bs64`, buyer's same-week\n"
                 "purchases excluded, recomputed from saved per-week npz exactly as\n"
                 "`fig_maintenance_p2.p2` (seed-1 preds); every arm's `true_labels` asserted\n"
                 "bit-identical to the vanilla cache subsample. Same bank-refit machinery as flat/MEDIC\n"
                 "(multinomial paid-bank LR head, source cap 150 + all prior paid shots + current shots,\n"
                 "`--fast`, 2 head seeds, global replace). FQ = mean weeks 41-52.\n")
    lines.append("## Arms\n")
    lines.append("| arm | labels/wk (avg) | labels/wk (FQ) | FQ macro-F1 | vs flat 0.728 | vs MEDIC 0.700 |")
    lines.append("|---|---|---|---|---|---|")

    def fmt_lb(x):
        return f"{x:.0f}" if isinstance(x, (int, float)) and x is not None else "-"

    for r in rows:
        dflat = r["fq"] - FLAT_REF
        dmedic = r["fq"] - MEDIC_REF
        lines.append(f"| {r['label']} | {fmt_lb(r['labels_wk'])} | {fmt_lb(r['labels_wk_fq'])} | "
                     f"**{r['fq']:.4f}** | {dflat:+.4f} | {dmedic:+.4f} |")
    lines.append(f"| flat random (reference, canonical) | 900 | 900 | {FLAT_REF:.3f} | 0.000 | +0.028 |")
    lines.append(f"| MEDIC (real detector, reference) | ~760 | ~1000 | {MEDIC_REF:.3f} | -0.028 | 0.000 |")
    lines.append("")

    if ceiling:
        crosses = ceiling["fq"] > FLAT_REF
        lines.append("## Verdict\n")
        lines.append(f"**Oracle ceiling = max FQ over arms 1-4 = {ceiling['fq']:.4f}** "
                     f"({ceiling['label'].split('(')[0].strip()}).\n")
        if crosses:
            lines.append(f"The oracle ceiling **EXCEEDS flat 0.728 by {ceiling['fq']-FLAT_REF:+.4f}**. "
                         "Better detection/repair is worth pursuing: the paper should state that targeting's "
                         "ceiling is ABOVE flat, and the gap flat->MEDIC is a detection/repair-quality problem, "
                         "not a fundamental allocation limit.\n")
        else:
            lines.append(f"The oracle ceiling **does NOT reach flat 0.728** (short by "
                         f"{FLAT_REF-ceiling['fq']:+.4f}). Even with perfect detection AND perfect flow-level "
                         "error targeting, targeted repair cannot cross flat under broad drift: the allocation "
                         "limit is FUNDAMENTAL, not a detection-quality artifact.\n")
    json_out = os.path.join(ROOT, "results/critics/oracle_ceiling_arms.json")
    json.dump({"flat_ref": FLAT_REF, "medic_ref": MEDIC_REF,
               "ceiling_fq": ceiling["fq"] if ceiling else None,
               "ceiling_arm": ceiling["label"] if ceiling else None,
               "arms": rows}, open(json_out, "w"), indent=2)

    md = os.path.join(ROOT, "results/critics/oracle_detection_ceiling.md")
    # keep any hand-written narrative appended below a marker if present
    open(md, "w").write("\n".join(lines) + "\n")
    print("wrote", md, "and", json_out)

    # ---- figure ----
    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    bar_labels, bar_vals, colors = [], [], []
    short = {"ARM 1  oracle-drift K=10 (perfect which-app)": "Arm1\noracle-drift\nK=10",
             "ARM 2  oracle-drift budget-matched (~900/wk on drifted)": "Arm2\noracle-drift\nbudget-matched",
             "ARM 3  oracle-drift + confusers (~900/wk, both sides)": "Arm3\n+confusers",
             "ARM 4  oracle-errors (flow-level, <=900/wk)": "Arm4\noracle-errors\n(flow-level)"}
    for r in oracle_arms:
        bar_labels.append(short.get(r["label"], r["label"]))
        bar_vals.append(r["fq"]); colors.append("#2c7fb8")
    ax.bar(range(len(bar_vals)), bar_vals, color=colors, width=0.6, zorder=3)
    for i, v in enumerate(bar_vals):
        ax.text(i, v + 0.003, f"{v:.3f}", ha="center", va="bottom", fontsize=9)
    ax.axhline(FLAT_REF, color="#16a085", ls="--", lw=1.8, zorder=2,
               label=f"flat random {FLAT_REF:.3f}")
    ax.axhline(MEDIC_REF, color="#145a32", ls=":", lw=1.8, zorder=2,
               label=f"MEDIC (real) {MEDIC_REF:.3f}")
    ax.set_xticks(range(len(bar_labels)))
    ax.set_xticklabels(bar_labels, fontsize=8)
    ax.set_ylabel("Final-quarter macro-$F_1$ (180 apps)")
    ax.set_title("Ceiling of targeted repair under oracle detection (CESNET-TLS W16)")
    lo = min(bar_vals + [MEDIC_REF]) - 0.02
    hi = max(bar_vals + [FLAT_REF]) + 0.02
    ax.set_ylim(lo, hi)
    ax.grid(axis="y", alpha=0.3, zorder=0)
    ax.legend(fontsize=9, loc="lower right")
    plt.tight_layout()
    figp = os.path.join(ROOT, "figs/repair/fig_oracle_ceiling.png")
    fig.savefig(figp, dpi=200)
    print("wrote", figp)


if __name__ == "__main__":
    main()
