#!/usr/bin/env python
"""
Build ORACLE (perfect-detection) flag/plan npz files for the oracle-ceiling study
(results/critics/oracle_detection_ceiling.md).

Question (from why_flat_beats_targeting.md / hparam_sweep_proxy.md / sparse_drift_
crossover.md): on full CESNET-TLS, flat random labeling (FQ 0.728) BEATS the real
MEDIC detector (FQ 0.700) at matched ~32.5k budget, because the drift is broad
(~54% of apps flagged/week). This script builds the ground-truth-based flag sets
that let us measure the CEILING of targeted repair under PERFECT detection, to
decide whether beating flat is a detection-quality problem or a fundamental
allocation limit.

Ground truth per app-week (figs/isolation_w16/isolation_scores_cache.npz):
  present(w,c)  = Ntrue[w,c] >= 30 & isfinite(f1_ref[c]) & f1_ref[c] > 0
  drifted(w,c)  = present(w,c) & (f1_ref[c] - F1_true[w,c] > 0.15)
(This is exactly build_flags_v5_w16.py's / build_synth_sparse.py's own supervision.)

Outputs (all shaped {flags:[T,180] bool, weeks:[T]} like flags_v5_week16.npz, so
the copied runner consumes them identically):

  results/detection_round2/oracle_drift_week16.npz
      flags = exactly the drifted app-weeks (perfect recall, zero false flags).
      ARM 1 (oracle-drift K=10) uses this with the fixed MEDIC adaptive-K rule.
      ARM 2 (budget-matched) uses this too, with an adaptive per-week K so the
      full ~900 flat budget is spent only over the drifted apps.

  results/detection_round2/oracle_drift_confusers_week16.npz
      flags = drifted apps UNION their top confusers (both sides of every
      contested boundary), for ARM 3. Confusers per drifted app c at week w are
      taken from the frozen predictions on the shared subsample: the classes that
      c's true flows are mispredicted as (c -> j) and the classes whose flows are
      predicted as c (j -> c), pooled over the reference-degraded weeks, top-M by
      confusion mass. A per-week extra-flag budget cap keeps total ~ matched to
      flat (~900/wk when the runner allocates budget-matched); see meta.

ARM 4 (oracle-errors) needs no flag file: it is a flow-level buy handled directly
by the runner (--arm oracle_errors), labeling the misclassified frozen flows
(true != pred) each week up to the budget.

Run:  python scripts/scratch/build_oracle_flags.py
CPU-only, fast (a couple of minutes).  Parents unmodified.
"""
import json
import os
import sys
from collections import defaultdict

import numpy as np

ROOT = "/home/anatbr/students/noamshakedc/da4etc"
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts/analysis"))
os.environ.setdefault("REPAIR_INF_DIR", "results/inference_auditfix/week_16_vanilla_bs64")
import joint_repair_allflagged as jr  # noqa: E402  (REF_WEEK=16, honors REPAIR_INF_DIR)

PANEL = os.path.join(ROOT, "figs/isolation_w16/isolation_scores_cache.npz")
OUT_DIR = os.path.join(ROOT, "results/detection_round2")
FWD = list(range(17, 53))
REF_WEEK = 16
N = 180
DELTA_DEG = 0.15
N_MIN = 30
M_CONF = 2          # top confusers labeled per drifted app (both directions pooled)
CONF_MIN = 3        # minimum confusion count to count j as a confuser of c


def drifted_matrix():
    """[T,180] bool: drifted app-weeks by the canonical ground-truth rule."""
    z = np.load(PANEL, allow_pickle=True)
    wn = z["week_nums"]; row_of = {int(wn[i]): i for i in range(len(wn))}
    F1t = z["F1_true"]; f1ref = z["f1_ref"]; Nt = z["Ntrue"]
    weeks = np.array(FWD)
    flags = np.zeros((len(FWD), N), bool)
    present = np.zeros((len(FWD), N), bool)
    for i, w in enumerate(FWD):
        r = row_of[w]
        pres = (Nt[r] >= N_MIN) & np.isfinite(f1ref) & (f1ref > 0)
        present[i] = pres
        flags[i] = pres & ((f1ref - F1t[r]) > DELTA_DEG)
    return weeks, flags, present


def confusers_for_week(w, drifted_c):
    """For each drifted app c present this week, its top-M confusers from the
    FROZEN predictions on the shared subsample: pool c->j (c's true flows
    mispredicted as j) and j->c (flows predicted as c but truly j), rank by count.
    Returns a set of extra class ids (excluding the drifted apps themselves)."""
    e, l = jr.load_week(w)  # subsample true labels
    d = np.load(os.path.join(jr.INF_DIR if hasattr(jr, "INF_DIR") else
                             os.path.join(ROOT, "results/inference_auditfix/week_16_vanilla_bs64"),
                             f"WEEK-2022-{w:02d}.npz"))
    idx = d["embedding_indices"]
    pred = d["pred_labels"][idx].astype(int)
    true = l.astype(int)
    drift_set = set(int(c) for c in drifted_c)
    extra = set()
    per_app = {}
    for c in drifted_c:
        c = int(c)
        cnt = defaultdict(int)
        # c -> j : c's true flows predicted as j
        m1 = (true == c) & (pred != c)
        for j in pred[m1]:
            cnt[int(j)] += 1
        # j -> c : flows predicted c but truly j
        m2 = (pred == c) & (true != c)
        for j in true[m2]:
            cnt[int(j)] += 1
        ranked = sorted(((n, j) for j, n in cnt.items() if n >= CONF_MIN), reverse=True)
        picks = [j for n, j in ranked[:M_CONF] if j not in drift_set]
        per_app[c] = picks
        extra.update(picks)
    return extra, per_app


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    weeks, drift, present = drifted_matrix()
    print(f"drifted app-weeks total: {int(drift.sum())}  "
          f"avg/week {drift.sum()/len(FWD):.1f}  "
          f"FQ avg/week {drift[weeks>=41].sum()/int((weeks>=41).sum()):.1f}", flush=True)

    # ---- oracle-drift flags (arms 1 & 2) ----
    np.savez(os.path.join(OUT_DIR, "oracle_drift_week16.npz"), flags=drift, weeks=weeks)

    # ---- oracle-drift + confusers flags (arm 3) ----
    conf_flags = drift.copy()
    per_week_conf = {}
    n_extra_total = 0
    for i, w in enumerate(FWD):
        drifted_c = np.where(drift[i])[0]
        if len(drifted_c) == 0:
            per_week_conf[int(w)] = {"drifted": 0, "extra_confusers": 0}
            continue
        extra, per_app = confusers_for_week(int(w), drifted_c)
        for j in extra:
            conf_flags[i, j] = True
        n_extra_total += len(extra)
        per_week_conf[int(w)] = {"drifted": int(len(drifted_c)),
                                 "extra_confusers": int(len(extra))}
    np.savez(os.path.join(OUT_DIR, "oracle_drift_confusers_week16.npz"),
             flags=conf_flags, weeks=weeks)
    print(f"confuser flags: +{n_extra_total} extra confuser app-weeks over the year "
          f"({n_extra_total/len(FWD):.1f}/wk); total flagged app-weeks "
          f"{int(conf_flags.sum())}", flush=True)

    meta = {
        "drifted_appweeks": int(drift.sum()),
        "drifted_per_week_avg": float(drift.sum() / len(FWD)),
        "drifted_per_week_fq_avg": float(drift[weeks >= 41].sum() / int((weeks >= 41).sum())),
        "confuser_M": M_CONF, "confuser_min_count": CONF_MIN,
        "confuser_extra_appweeks": n_extra_total,
        "confuser_total_flagged_appweeks": int(conf_flags.sum()),
        "per_week_confusers": per_week_conf,
        "files": {
            "oracle_drift": os.path.join(OUT_DIR, "oracle_drift_week16.npz"),
            "oracle_drift_confusers": os.path.join(OUT_DIR, "oracle_drift_confusers_week16.npz"),
        },
    }
    json.dump(meta, open(os.path.join(OUT_DIR, "oracle_flags_meta.json"), "w"), indent=2)
    print("wrote oracle flag files + meta ->", OUT_DIR, flush=True)


if __name__ == "__main__":
    main()
