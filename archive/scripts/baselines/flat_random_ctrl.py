#!/usr/bin/env python
"""
CELL A of the budget-vs-selection 2x2: FLAT spending + ARBITRARY selection.

This is scripts/baselines/owad_port.py with EXACTLY ONE design axis changed:
the informed per-flow selection (ShiftExplainer mask m_t + out-of-bound
force-inclusion) is replaced by UNIFORM RANDOM selection of the same 900
flows/week from the week's embedding subsample. Everything else is imported
verbatim from owad_port (calibrator, detector, explainer -- still run, because
its m_c mask drives the control-set keep/weights and the Omega consolidation
of the continual CE head update -- omega, adapt_head, all hyperparameters,
online control-set update, holdout convention).

Spending is FLAT by construction: 900 labels EVERY week, update always applied
(the parent OWAD run fired 36/36 weeks, so this forcing changes nothing in
practice; the detector p-value is still computed and logged for the record).

--sel_seed controls ONLY the random flow selection (per-week child seeds), so
two runs with different --sel_seed isolate selection noise. All other
randomness keeps the parent's SEED=42 chain.

Output: results/inference/baseline_flat_random_w16_sel<SEL_SEED>/WEEK-2022-XX.npz
        (true_labels, pred_labels, embedding_indices, labeled_mask) + summary.json
        -- same schema as the OWAD port, so fig_maintenance_p2.curve_dir(...,
        holdout_key='labeled_mask') computes P2 identically.

Run:  python scripts/baselines/flat_random_ctrl.py --sel_seed 42
CPU-only; via slurm_files/run_ctrl_2x2.slurm (cpu-killable).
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weeks", nargs=2, type=int, default=[17, 52])
    ap.add_argument("--sel_seed", type=int, default=42,
                    help="seed for the RANDOM flow selection only; all other RNG = parent SEED=42")
    args = ap.parse_args()
    out_dir = os.path.join(ROOT, f"results/inference/baseline_flat_random_w16_sel{args.sel_seed}")
    os.makedirs(out_dir, exist_ok=True)

    ck = torch.load(O.CKPT, map_location="cpu", weights_only=False)
    sd = ck["model_state_dict"]
    W = sd["classifier.weight"].float()
    b = sd["classifier.bias"].float()

    rng = np.random.default_rng(O.SEED)
    ctl_emb, ctl_lab, _, _ = O.load_week(O.SOURCE_WEEK)
    if len(ctl_emb) > O.CONTROL_CAP:
        keep = rng.choice(len(ctl_emb), O.CONTROL_CAP, replace=False)
        ctl_emb, ctl_lab = ctl_emb[keep], ctl_lab[keep]

    summary = {"method": "CELL A: flat budget (900/wk) + uniform-random selection, "
                         "OWAD-port continual CE head update (identical hyperparameters)",
               "parent": "scripts/baselines/owad_port.py",
               "change": "buy = uniform random 900 flows/week (sel_seed-only RNG); "
                         "update forced every week (parent fired 36/36 anyway)",
               "sel_seed": args.sel_seed, "source_week": O.SOURCE_WEEK,
               "budget_per_week": O.BUDGET_PER_FIRING, "weeks": {}}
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

        obs, pval = O.shift_detect(p_c, p_t, wk_rng)   # logged only; spending is FLAT
        fired = bool(pval < O.DET_ALPHA)

        # explainer still supplies m_c (control keep/weights + Omega); m_t is DISCARDED
        m_c, _m_t_unused = O.explain(p_c, p_t)

        # --- THE ONE CHANGE: arbitrary (uniform random) selection of 900 flows ---
        buy = sel_rng.choice(len(emb), O.BUDGET_PER_FIRING, replace=False)
        labeled_mask = np.zeros(len(emb), dtype=bool)
        labeled_mask[buy] = True
        n_bought = len(buy)
        cumulative += n_bought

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

        np.savez(os.path.join(out_dir, f"WEEK-2022-{week:02d}.npz"),
                 true_labels=lab, pred_labels=pred_t,
                 embedding_indices=idx, labeled_mask=labeled_mask)

        ev = ~labeled_mask
        acc = float((pred_t[ev] == lab[ev]).mean())
        mf1 = O.macro_f1(lab[ev], pred_t[ev])
        summary["weeks"][f"{week:02d}"] = {
            "fired": fired, "p_value": round(pval, 5),
            "labels_spent": n_bought, "cumulative_labels": cumulative,
            "acc": round(acc, 4), "macro_f1": round(mf1, 4),
            "seconds": round(time.time() - t0, 1)}
        print(f"[wk {week}] sel_seed={args.sel_seed} fired={fired} p={pval:.4f} "
              f"labels={n_bought} cum={cumulative} acc={acc:.4f} macroF1={mf1:.4f} "
              f"({time.time()-t0:.0f}s)", flush=True)

        with open(os.path.join(out_dir, "summary.json"), "w") as fh:
            json.dump(summary, fh, indent=2)

    print("done; cumulative labels:", cumulative)


if __name__ == "__main__":
    main()
