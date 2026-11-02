#!/usr/bin/env python
"""
Critic recompute: put the OWAD baseline (results/inference/baseline_owad_w16) on the
paper's exact evaluation protocol and on MEDIC's protocol, on the identical flow subset.

Protocols:
  P1 "paper present-mask": per-week per-class F1, averaged over PRESENT apps
     (cache Ntrue>=30 & isfinite(f1_ref) & f1_ref>0, from
     figs/isolation_w16/isolation_scores_cache.npz), nanmean over present classes
     (classes with no true sample in the subset are skipped) -- the convention of
     scripts/analysis/fig_maintenance_strategies.py.
  P2 "MEDIC all-180": macro-F1 over all 180 classes, absent classes count 0 --
     the convention of few_shot_repair_loop.macro_f1 used by the detv5 MEDIC log.

Subsets:
  full  : cache F1_true (320k flows/week)  [untouched + weekly retrain only]
  sub   : the 10% embedding subsample (embedding_indices), the only place OWAD
          and MEDIC have predictions.
  ev    : sub minus OWAD's bought samples (labeled_mask) -- applied to ALL methods
          for a paired comparison (OWAD's own eval convention).

Output: results/critics/owad_protocol_align.json + printed tables.
"""
import json
import os
import numpy as np

ROOT = "/home/anatbr/students/noamshakedc/da4etc"
CACHE = os.path.join(ROOT, "figs/isolation_w16/isolation_scores_cache.npz")
VAN = os.path.join(ROOT, "results/inference_auditfix/week_16_vanilla_bs64")
OWAD = os.path.join(ROOT, "results/inference/baseline_owad_w16")
RT = os.path.join(ROOT, "results/inference/weekly_retrain_diagonal")
OUT = os.path.join(ROOT, "results/critics/owad_protocol_align.json")
N = 180
WEEKS = list(range(17, 53))
FQ = [w for w in WEEKS if w >= 41]


def per_class_f1(true, pred, n=N):
    """nan for classes absent from true AND pred; else standard F1 (0 when degenerate)."""
    f1 = np.full(n, np.nan)
    for c in range(n):
        tm, pm = true == c, pred == c
        tp = int(np.sum(tm & pm))
        fp = int(np.sum(~tm & pm))
        fn = int(np.sum(tm & ~pm))
        if tp + fp == 0 and tp + fn == 0:
            continue                     # absent entirely -> nan (skipped by P1)
        d = 2 * tp + fp + fn
        f1[c] = 2 * tp / d if d > 0 else 0.0
    return f1


def p1(f1_vec, pres_row):
    return float(np.nanmean(f1_vec[pres_row]))


def p2(f1_vec):
    return float(np.mean(np.nan_to_num(f1_vec, nan=0.0)))


def main():
    z = np.load(CACHE)
    wn = z["week_nums"]
    row_of = {int(w): i for i, w in enumerate(wn)}
    pres = ((z["Ntrue"] >= 30) & np.isfinite(z["f1_ref"])[None, :]
            & (z["f1_ref"] > 0)[None, :])
    F1_full = z["F1_true"]

    res = {"weeks": {}, "notes": {}}
    for w in WEEKS:
        r = row_of[w]
        v = np.load(os.path.join(VAN, f"WEEK-2022-{w:02d}.npz"))
        o = np.load(os.path.join(OWAD, f"WEEK-2022-{w:02d}.npz"))
        idx = v["embedding_indices"]
        assert np.array_equal(idx, o["embedding_indices"]), f"idx mismatch wk{w}"
        true = v["true_labels"][idx]
        assert np.array_equal(true, o["true_labels"]), f"labels mismatch wk{w}"
        fro = v["pred_labels"][idx]
        owp = o["pred_labels"]
        lm = o["labeled_mask"]
        rt = np.load(os.path.join(RT, f"WEEK-2022-{w:02d}.npz"))
        assert np.array_equal(rt["true_labels"][idx], true)
        rtp = rt["pred_labels"][idx]

        ev = ~lm
        rec = {"n_sub": int(len(true)), "n_bought": int(lm.sum()),
               "pres_n": int(pres[r].sum()),
               # cache full-set numbers (paper's own)
               "P1_full_untouched": p1(F1_full[r], pres[r])}
        for name, pred in (("untouched", fro), ("owad", owp), ("retrain", rtp)):
            f_ev = per_class_f1(true[ev], pred[ev])
            f_all = per_class_f1(true, pred)
            rec[f"P1_ev_{name}"] = p1(f_ev, pres[r])
            rec[f"P2_ev_{name}"] = p2(f_ev)
            rec[f"P1_sub_{name}"] = p1(f_all, pres[r])
            rec[f"P2_sub_{name}"] = p2(f_all)
        res["weeks"][w] = rec
        print(f"wk{w}: P1full_unt={rec['P1_full_untouched']:.4f} "
              f"P1ev unt={rec['P1_ev_untouched']:.4f} owad={rec['P1_ev_owad']:.4f} "
              f"rt={rec['P1_ev_retrain']:.4f} | P2ev unt={rec['P2_ev_untouched']:.4f} "
              f"owad={rec['P2_ev_owad']:.4f} rt={rec['P2_ev_retrain']:.4f} "
              f"(bought={rec['n_bought']})", flush=True)

    def agg(key, weeks):
        return float(np.mean([res["weeks"][w][key] for w in weeks]))

    keys = [k for k in res["weeks"][17] if k.startswith(("P1", "P2"))]
    res["final_quarter"] = {k: agg(k, FQ) for k in keys}
    res["whole"] = {k: agg(k, WEEKS) for k in keys}

    print("\n=== aggregates (final quarter 41-52 | whole 17-52) ===")
    for k in keys:
        print(f"{k:26s} {res['final_quarter'][k]:.4f} | {res['whole'][k]:.4f}")

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as fh:
        json.dump(res, fh, indent=2)
    print("saved", OUT)


if __name__ == "__main__":
    main()
