#!/usr/bin/env python
"""
CELL C of the schedule-x-machinery bridge: TARGETED spending + CONTINUAL-CE machinery.

This is scripts/baselines/flat_random_ctrl.py (cell A) with EXACTLY ONE design
axis changed: the flat 900-random-flows/week purchase is replaced by MEDIC's
TARGETED purchase schedule -- the detv5 flag matrix
(results/detection_round2/flags_v5_week16.npz) decides WHERE labels are bought:
for each application flagged in week w, up to K=10 random flows whose true
label is that application, drawn from the week's embedding subsample.

Shot-count rule mirrors joint_repair_discriminative.py (the MEDIC pipeline):
  n_c >= 15 : kc = min(10, max(5, n_c - 10))   [its adaptive current-shot rule,
                                                leaves >= 10 flows for eval]
  1<=n_c<15 : kc = min(10, n_c)                [its paid-bank rule for short
                                                classes: "take what exists"]
  n_c == 0  : nothing to buy.
The seam between the two rules (a 14-sample class buys 10, a 15-sample class
buys 5) is inherited from the parent's own two rules. Including the short
classes is the variant most favorable to this cell (more labels, closest to
the 32,890 nominal budget; without them the stream is 27,329, with them
30,895 -- both logged).

The UPDATE MACHINERY is untouched cell-A/owad_port machinery: calibrator,
detector (p-value logged only), explainer m_c -> control keep/weights + Omega
consolidation, continual CE head update (adapt_head), online control-set
update, CONTROL_CAP, holdout convention. Judgment call: on a week with ZERO
flags no labels are bought and the update is SKIPPED entirely (head and
control set unchanged) -- the OWAD-native "no fire, no adapt" semantics;
running the consolidation-only update with no new labels could only perturb
the head with stale information. In practice flags_v5 flags >= 19 apps every
week, so this branch never triggers.

--sel_seed controls ONLY the random flow selection within each flagged
application (per-week child generator sel_seed*100000 + week, the cell-A
convention). All other randomness keeps the parent's SEED=42 chain.

Output: results/inference/baseline_targeted_ce_w16_sel<SEL_SEED>/WEEK-2022-XX.npz
        (true_labels, pred_labels, embedding_indices, labeled_mask) + summary.json
        -- cell-A schema, so fig_maintenance_p2.curve_dir(...,
        holdout_key='labeled_mask') computes P2 identically.

Run:  python scripts/baselines/targeted_continual_ctrl.py --sel_seed 42
CPU-only; via slurm_files/run_ctrl_bridge.slurm (cpu-killable).
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

ROOT = "/home/anatbr/students/noamshakedc/da4etc"
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts/baselines"))
import owad_port as O

FLAGS_NPZ = os.path.join(ROOT, "results/detection_round2/flags_v5_week16.npz")
KSHOT = 10


def buy_targeted(lab, flagged_classes, sel_rng):
    """MEDIC's purchase schedule: per flagged app, kc random true-label flows.
    Shot-count rule mirrors joint_repair_discriminative.py (see module docstring)."""
    idx = []
    for c in sorted(flagged_classes):
        ci = np.where(lab == c)[0]
        n_c = len(ci)
        if n_c == 0:
            continue
        if n_c >= 15:
            kc = min(KSHOT, max(5, n_c - 10))   # parent's adaptive current-shot rule
        else:
            kc = min(KSHOT, n_c)                # parent's short-class "take what exists"
        idx.append(sel_rng.choice(ci, kc, replace=False))
    return np.concatenate(idx) if idx else np.zeros(0, dtype=np.int64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weeks", nargs=2, type=int, default=[17, 52])
    ap.add_argument("--sel_seed", type=int, default=42,
                    help="seed for the RANDOM per-app flow selection only; all other RNG = parent SEED=42")
    ap.add_argument("--flags", default=FLAGS_NPZ)
    args = ap.parse_args()
    out_dir = os.path.join(ROOT, f"results/inference/baseline_targeted_ce_w16_sel{args.sel_seed}")
    os.makedirs(out_dir, exist_ok=True)

    _f = np.load(args.flags)
    FV = {int(w): _f["flags"][i].astype(bool) for i, w in enumerate(_f["weeks"])}

    ck = torch.load(O.CKPT, map_location="cpu", weights_only=False)
    sd = ck["model_state_dict"]
    W = sd["classifier.weight"].float()
    b = sd["classifier.bias"].float()

    rng = np.random.default_rng(O.SEED)
    ctl_emb, ctl_lab, _, _ = O.load_week(O.SOURCE_WEEK)
    if len(ctl_emb) > O.CONTROL_CAP:
        keep = rng.choice(len(ctl_emb), O.CONTROL_CAP, replace=False)
        ctl_emb, ctl_lab = ctl_emb[keep], ctl_lab[keep]

    summary = {"method": "CELL C: targeted spending (detv5 flags, K=10/flagged app) + "
                         "OWAD-port continual CE head update (identical hyperparameters)",
               "parents": ["scripts/baselines/flat_random_ctrl.py (machinery)",
                           "scripts/analysis/joint_repair_discriminative.py (shot rule)"],
               "change": "buy = per flagged app: n>=15 -> min(10,max(5,n-10)) random true-label "
                         "flows, 1<=n<15 -> min(10,n); update skipped on zero-flag weeks "
                         "(never triggers: flags_v5 fires every week)",
               "flags": args.flags, "sel_seed": args.sel_seed,
               "source_week": O.SOURCE_WEEK, "nominal_budget_10xflags": 32890,
               "weeks": {}}
    cumulative = 0

    for week in range(args.weeks[0], args.weeks[1] + 1):
        t0 = time.time()
        emb, lab, frozen_pred, idx = O.load_week(week)
        wk_rng = np.random.default_rng(O.SEED + week)
        sel_rng = np.random.default_rng(args.sel_seed * 100000 + week)

        s_c, _ = O.head_scores(W, b, ctl_emb)
        s_t, pred_t = O.head_scores(W, b, emb)
        p_c = O.calibrate(s_c, s_c)
        p_t = O.calibrate(s_c, s_t)

        obs, pval = O.shift_detect(p_c, p_t, wk_rng)   # logged only; spending is FLAG-driven
        fired = bool(pval < O.DET_ALPHA)

        flagged = np.where(FV.get(week, np.zeros(O.N_CLASSES, bool)))[0]

        # --- THE ONE CHANGE: targeted (flag-driven) purchase instead of 900 random ---
        buy = buy_targeted(lab, flagged, sel_rng)
        labeled_mask = np.zeros(len(emb), dtype=bool)
        labeled_mask[buy] = True
        n_bought = len(buy)
        cumulative += n_bought

        if n_bought > 0:
            # explainer still supplies m_c (control keep/weights + Omega); m_t is DISCARDED
            m_c, _m_t_unused = O.explain(p_c, p_t)
            keep_c = m_c > 0.5
            X_fit = np.concatenate([ctl_emb[keep_c], emb[buy]])
            y_fit = np.concatenate([ctl_lab[keep_c], lab[buy]])
            w_fit = np.concatenate([m_c[keep_c], np.ones(n_bought, dtype=np.float32)])
            om_W, om_b = O.omega(W, b, ctl_emb, m_c)
            W, b = O.adapt_head(W, b, X_fit, y_fit, w_fit, om_W, om_b, O.SEED + week)

            ctl_emb = np.concatenate([ctl_emb[keep_c], emb[buy]])
            ctl_lab = np.concatenate([ctl_lab[keep_c], lab[buy]])
            if len(ctl_emb) > O.CONTROL_CAP:
                keep = wk_rng.choice(len(ctl_emb), O.CONTROL_CAP, replace=False)
                ctl_emb, ctl_lab = ctl_emb[keep], ctl_lab[keep]

            _, pred_t = O.head_scores(W, b, emb)   # post-adaptation predictions
        # else: zero flags -> no purchase, no update (head + control unchanged)

        np.savez(os.path.join(out_dir, f"WEEK-2022-{week:02d}.npz"),
                 true_labels=lab, pred_labels=pred_t,
                 embedding_indices=idx, labeled_mask=labeled_mask)

        ev = ~labeled_mask
        acc = float((pred_t[ev] == lab[ev]).mean())
        mf1 = O.macro_f1(lab[ev], pred_t[ev])
        summary["weeks"][f"{week:02d}"] = {
            "fired": fired, "p_value": round(pval, 5),
            "n_flagged": int(len(flagged)),
            "labels_spent": n_bought, "cumulative_labels": cumulative,
            "acc": round(acc, 4), "macro_f1": round(mf1, 4),
            "seconds": round(time.time() - t0, 1)}
        print(f"[wk {week}] sel_seed={args.sel_seed} flagged={len(flagged)} fired={fired} "
              f"p={pval:.4f} labels={n_bought} cum={cumulative} acc={acc:.4f} "
              f"macroF1={mf1:.4f} ({time.time()-t0:.0f}s)", flush=True)

        with open(os.path.join(out_dir, "summary.json"), "w") as fh:
            json.dump(summary, fh, indent=2)

    print("done; cumulative labels:", cumulative)


if __name__ == "__main__":
    main()
