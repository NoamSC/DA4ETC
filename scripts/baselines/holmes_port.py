#!/usr/bin/env python
"""
HOLMES baseline port (deng2024holmes, ACM CCS 2024) for the MEDIC maintenance
benchmark on CESNET-TLS-Year22 (Week-16 source, forward weeks 17..52).

What HOLMES is (verified against the CCS'24 full text during the m12 citation
audit, see paper/litrature/SUMMARIES.md):
  * supervised contrastive embedding; per-website SPATIAL REGION = centroid +
    radius, radius from the Median-Absolute-Deviation of within-class distances;
  * identification by region membership (out-of-region traffic rejected);
  * an explicit CONCEPT-DRIFT maintenance rule: samples of website k whose
    (distance-to-centroid - radius) exceeds a per-website threshold are drift
    samples; "We only collect traffic from websites with concept drift and
    update the centroid and radius of the corresponding websites" -- i.e. a
    label-using, drift-triggered, PER-CLASS region update.

Faithful port to 180-class closed-world ETC on the frozen deployed model:
  * embedding space = the frozen Multimodal_CESNET 600-d embeddings cached at
    results/inference_auditfix/week_16_vanilla_bs64 (identical 10% subsample,
    seed 42 -- the same space MEDIC's repair operates in);
  * per-class region fit on the Week-16 source snapshot: centroid = class mean,
    radius = median(d) + LAMBDA * MAD(d) over within-class distances d;
  * classification = nearest centroid, forced-choice (HOLMES's open-world
    rejection is dropped: the benchmark is closed-world 180-class macro-F1;
    a rejected sample would simply score as an error);
  * drift trigger, label-free at monitoring time (the WF attacker can visit a
    website to obtain labeled probes; a passive ETC monitor cannot, so the
    per-class grouping uses the region-ASSIGNED samples): class k is flagged
    on week w if, among samples assigned to region k, the fraction with
    dist - r_k > 0 exceeds TAU (TAU is HOLMES's per-website epsilon-threshold
    knob, calibrated LABEL-FREE to MEDIC's budget, see below);
  * update = buy K=10 true class-k labels from the CURRENT week for each
    flagged class-week (exact MEDIC accounting: adaptive K_c = min(10,
    max(5, n_c-10)) when the class has >= 15 current samples, bought shots
    held out of that week's eval) and RECOMPUTE centroid+radius of class k
    from the bought shots. Updates persist to later weeks.
  * fairness: TAU is chosen by a label-count-only sweep so total labels spent
    over the year is the LARGEST value <= MEDIC's budget (32,890 = K=10 x
    3,289 flagged app-weeks, detv5 Week-16). No ground-truth accuracy is used.

Reported per week (mean over the 5 shot-draw seeds, MEDIC's convention):
  macro-F1 over all 180 classes (empty classes score 0 -- same convention as
  joint_repair_*), for (a) deployed frozen softmax head, (b) HOLMES regions
  before this week's update, (c) HOLMES after update (the baseline), and
  (d) a routed variant (deployed prediction unless the sample's deployed- or
  region-predicted class has a fresh region -- guards against the NCM-vs-
  softmax base-classifier gap, mirroring MEDIC's --route).

Outputs
  results/inference/baseline_holmes_w16/WEEK-2022-XX.npz
      true_labels, pred_labels (seed-42 post-update region predictions for the
      full embedded subset), embedding_indices
  results/inference/baseline_holmes_w16/summary.json
      trigger weeks/classes, labels spent, per-week macro-F1 curves, config.

Usage:
  python scripts/baselines/holmes_port.py [--sanity]   # --sanity: week 17 only
"""
import argparse
import json
import os
import sys

import numpy as np

ROOT = "/home/anatbr/students/noamshakedc/da4etc"
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts/analysis"))

import few_shot_repair_loop as F  # INF_DIR, macro_f1 (shared eval conventions)

N_CLASSES = 180
REF_WEEK = 16
FWD_WEEKS = list(range(17, 53))
K = 10                    # MEDIC's per-flag label budget
BUDGET = 32890            # MEDIC detv5 Week-16: 3,289 flagged app-weeks x K=10
LAMBDA = 3.0              # radius = median + LAMBDA * MAD (robust ~3-sigma)
MIN_ASSIGNED = 10         # min region-assigned samples to assess drift for a class
MIN_CUR = 15              # min true current samples to buy shots (MEDIC coverage rule)
SEEDS = [1, 2, 3, 4, 42]  # MEDIC's shot-draw seeds
TAU_GRID = [0.02, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50, 0.60]
OUT_DIR = os.path.join(ROOT, "results/inference/baseline_holmes_w16")
ALL_CLASSES = np.arange(N_CLASSES)

_CACHE = {}


def load_week(w):
    if w not in _CACHE:
        d = np.load(os.path.join(F.INF_DIR, f"WEEK-2022-{w:02d}.npz"))
        idx = d["embedding_indices"].astype(np.int64)
        _CACHE[w] = (d["embeddings"].astype(np.float32),
                     d["true_labels"][idx].astype(np.int64),
                     d["pred_labels"][idx].astype(np.int64),
                     idx)
    return _CACHE[w]


def region_from(X):
    """HOLMES spatial region: centroid + MAD-based radius."""
    cen = X.mean(axis=0)
    d = np.linalg.norm(X - cen[None, :], axis=1)
    med = float(np.median(d))
    mad = float(np.median(np.abs(d - med)))
    return cen, med + LAMBDA * mad


def fit_source_regions():
    emb, lab, _, _ = load_week(REF_WEEK)
    cents = np.full((N_CLASSES, emb.shape[1]), np.nan, dtype=np.float32)
    radii = np.full(N_CLASSES, np.nan, dtype=np.float64)
    for c in range(N_CLASSES):
        m = lab == c
        if m.sum() >= 2:
            cen, r = region_from(emb[m])
            cents[c], radii[c] = cen, r
    return cents, radii, np.isfinite(radii)


def assign(emb, cents, valid):
    """Nearest-centroid assignment + distance to the assigned centroid."""
    vi = np.where(valid)[0]
    P = cents[vi].astype(np.float32)
    xx = (emb * emb).sum(axis=1)
    d2 = xx[:, None] - 2.0 * emb @ P.T + (P * P).sum(axis=1)[None, :]
    j = d2.argmin(axis=1)
    dist = np.sqrt(np.maximum(d2[np.arange(len(emb)), j], 0.0))
    return vi[j], dist


def run(tau, seed, weeks, record=None):
    """One sequential deployment run. Returns labels spent; optionally records
    per-week metrics/predictions into `record` (a dict)."""
    cents, radii, valid = fit_source_regions()
    cents, radii = cents.copy(), radii.copy()
    rng = np.random.default_rng(seed)
    updated_ever = np.zeros(N_CLASSES, bool)
    labels_spent, flags_total = 0, 0
    for w in weeks:
        emb, lab, dep, idx = load_week(w)
        pred_b, dist_b = assign(emb, cents, valid)
        # --- HOLMES drift trigger (label-free: group by assigned region) ---
        flagged = []
        for c in np.unique(pred_b):
            m = pred_b == c
            if m.sum() < MIN_ASSIGNED:
                continue
            if float(np.mean(dist_b[m] - radii[c] > 0.0)) > tau:
                flagged.append(int(c))
        # --- buy K labels per flagged class, update centroid+radius ---
        held = np.zeros(len(emb), bool)
        spent_w = 0
        for c in flagged:
            ci = np.where(lab == c)[0]
            if len(ci) < MIN_CUR:
                continue  # class too rare this week to label (MEDIC coverage rule)
            kc = int(min(K, max(5, len(ci) - 10)))
            sidx = ci[rng.choice(len(ci), kc, replace=False)]
            held[sidx] = True
            cen, r = region_from(emb[sidx])
            cents[c], radii[c] = cen, r
            valid[c] = True
            updated_ever[c] = True
            spent_w += kc
        labels_spent += spent_w
        flags_total += len(flagged)
        if record is not None:
            pred_a, _ = assign(emb, cents, valid)
            # routed variant: deployed head unless a fresh region is in play
            route = dep.copy()
            m = updated_ever[pred_a] | updated_ever[dep]
            route[m] = pred_a[m]
            em = ~held
            record.setdefault(w, []).append(dict(
                f1_dep=F.macro_f1(lab[em], dep[em], ALL_CLASSES),
                f1_before=F.macro_f1(lab[em], pred_b[em], ALL_CLASSES),
                f1_after=F.macro_f1(lab[em], pred_a[em], ALL_CLASSES),
                f1_route=F.macro_f1(lab[em], route[em], ALL_CLASSES),
                n_flagged=len(flagged), flagged=flagged, spent=spent_w,
                seed=seed))
            if seed == 42:
                np.savez_compressed(
                    os.path.join(OUT_DIR, f"WEEK-2022-{w:02d}.npz"),
                    true_labels=lab, pred_labels=pred_a,
                    pred_labels_routed=route, embedding_indices=idx)
    return labels_spent, flags_total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sanity", action="store_true", help="week 17 only, seed 42")
    ap.add_argument("--tau", type=float, default=None,
                    help="skip the budget sweep and use this trigger fraction")
    args = ap.parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)
    weeks = FWD_WEEKS[:1] if args.sanity else FWD_WEEKS

    # ---- label-free budget calibration (label COUNTS only, seed 42) ----
    if args.tau is not None:
        tau = args.tau
        sweep = {}
    else:
        sweep = {}
        for t in TAU_GRID:
            spent, nf = run(t, 42, weeks)
            sweep[t] = dict(labels=spent, flags=nf)
            print(f"[sweep] tau={t:.2f} flags={nf} labels={spent}", flush=True)
        ok = [t for t in TAU_GRID if sweep[t]["labels"] <= BUDGET]
        tau = min(ok) if ok else max(TAU_GRID)  # most labels while <= budget
    print(f"[calib] tau={tau} (budget {BUDGET})", flush=True)

    # ---- recorded runs, MEDIC's 5 seeds ----
    rec = {}
    spent_by_seed, flags_by_seed = {}, {}
    for s in (SEEDS if not args.sanity else [42]):
        spent, nf = run(tau, s, weeks, record=rec)
        spent_by_seed[s], flags_by_seed[s] = spent, nf
        print(f"[run] seed={s} flags={nf} labels={spent}", flush=True)

    weekly = {}
    for w in weeks:
        rows = rec[w]
        weekly[w] = {k: float(np.mean([r[k] for r in rows]))
                     for k in ("f1_dep", "f1_before", "f1_after", "f1_route",
                               "n_flagged", "spent")}
        weekly[w]["flagged_seed42"] = next(r["flagged"] for r in rows
                                           if r["seed"] == 42)
        print(f"[wk {w:>2}] flagged={weekly[w]['n_flagged']:.1f} "
              f"dep {weekly[w]['f1_dep']:.4f} | holmes "
              f"{weekly[w]['f1_before']:.4f} -> {weekly[w]['f1_after']:.4f} | "
              f"routed {weekly[w]['f1_route']:.4f}", flush=True)

    ym = {k: float(np.mean([weekly[w][k] for w in weeks]))
          for k in ("f1_dep", "f1_before", "f1_after", "f1_route")}
    summary = dict(
        baseline="HOLMES port (deng2024holmes): MAD spatial regions, "
                 "drift-triggered per-class centroid+radius update, K=10 "
                 "current-week labels per flagged class-week",
        source_week=REF_WEEK, weeks=weeks, K=K, lambda_mad=LAMBDA,
        tau=tau, tau_sweep=sweep, budget_medic=BUDGET,
        labels_spent_by_seed=spent_by_seed, flags_by_seed=flags_by_seed,
        labels_spent_mean=float(np.mean(list(spent_by_seed.values()))),
        eval="macro-F1 over all 180 classes, 10% embedded subsample, bought "
             "shots held out; mean over seeds " + str(SEEDS),
        year_mean=ym, per_week=weekly)
    with open(os.path.join(OUT_DIR, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nYEAR MEAN  deployed {ym['f1_dep']:.4f} | holmes {ym['f1_after']:.4f} "
          f"(Delta {ym['f1_after']-ym['f1_dep']:+.4f}) | routed {ym['f1_route']:.4f} "
          f"(Delta {ym['f1_route']-ym['f1_dep']:+.4f}) | labels "
          f"{summary['labels_spent_mean']:.0f} <= {BUDGET}", flush=True)
    print(f"-> {OUT_DIR}/summary.json", flush=True)


if __name__ == "__main__":
    main()
