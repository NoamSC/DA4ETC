#!/usr/bin/env python
"""
Build the BUY-ONCE plan npz for buy_once_runner.py.

  buy_week_oracle[180]   : per-app oracle onset = first forward week (>=17) where
                           present & (f1_ref - F1_true > 0.15), from
                           figs/isolation_w16/isolation_scores_cache.npz.
                           present = Ntrue>=30 & isfinite(f1_ref) & f1_ref>0.
                           -1 if the app never has an onset.
  buy_week_detector[180] : per-app MEDIC first-flag week = first True in
                           results/detection_round2/flags_v5_week16.npz. -1 = never.
  confuser_of[180,2]     : top-2 reference confusers per app from the WEEK-16
                           (reference) confusion matrix on the shared subsample
                           (frozen preds). Confusers of app c = classes j!=c ranked
                           by pooled confusion mass  count(true=c,pred=j) +
                           count(pred=c,true=j)  (both sides of the boundary).
                           -1 padded. Only defined for apps present at week 16.

Parents unmodified. CPU, seconds.
"""
import json
import os
import sys
from collections import defaultdict

import numpy as np

ROOT = "/home/anatbr/students/noamshakedc/da4etc"
os.environ.setdefault("REPAIR_INF_DIR", "results/inference_auditfix/week_16_vanilla_bs64")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts/analysis"))

PANEL = os.path.join(ROOT, "figs/isolation_w16/isolation_scores_cache.npz")
FLAGS = os.path.join(ROOT, "results/detection_round2/flags_v5_week16.npz")
VAN = os.path.join(ROOT, "results/inference_auditfix/week_16_vanilla_bs64")
OUT = os.path.join(ROOT, "results/critics/buy_once_plan.npz")
FWD = list(range(17, 53))
REF_WEEK = 16
N = 180
DELTA_DEG = 0.15
N_MIN = 30
M_CONF = 2
CONF_MIN = 3      # min confusion count to qualify as a confuser


def oracle_onsets():
    z = np.load(PANEL, allow_pickle=True)
    wn = z["week_nums"]; row_of = {int(wn[i]): i for i in range(len(wn))}
    F1t = z["F1_true"]; f1ref = z["f1_ref"]; Nt = z["Ntrue"]
    buy = np.full(N, -1, int)
    for c in range(N):
        if not (np.isfinite(f1ref[c]) and f1ref[c] > 0):
            continue
        for w in FWD:
            r = row_of[w]
            present = (Nt[r, c] >= N_MIN) and np.isfinite(f1ref[c]) and (f1ref[c] > 0)
            if present and (f1ref[c] - F1t[r, c] > DELTA_DEG):
                buy[c] = w
                break
    return buy


def detector_onsets():
    d = np.load(FLAGS)
    flags = d["flags"]; weeks = d["weeks"]
    buy = np.full(N, -1, int)
    for c in range(N):
        tw = np.where(flags[:, c])[0]
        if len(tw):
            buy[c] = int(weeks[tw[0]])
    return buy


def ref_confusers():
    """Top-2 confusers per app from the week-16 frozen confusion on the subsample."""
    d = np.load(os.path.join(VAN, f"WEEK-2022-{REF_WEEK:02d}.npz"))
    idx = d["embedding_indices"]
    true = d["true_labels"][idx].astype(int)
    pred = d["pred_labels"][idx].astype(int)
    conf = np.full((N, M_CONF), -1, int)
    for c in range(N):
        cnt = defaultdict(int)
        m1 = (true == c) & (pred != c)      # c's true flows mispredicted as j
        for j in pred[m1]:
            cnt[int(j)] += 1
        m2 = (pred == c) & (true != c)      # flows predicted c but truly j
        for j in true[m2]:
            cnt[int(j)] += 1
        ranked = sorted(((n, j) for j, n in cnt.items() if n >= CONF_MIN and j != c),
                        reverse=True)
        picks = [j for n, j in ranked[:M_CONF]]
        for k, j in enumerate(picks):
            conf[c, k] = j
    return conf


def main():
    bw_o = oracle_onsets()
    bw_d = detector_onsets()
    conf = ref_confusers()
    n_o = int((bw_o >= 0).sum())
    n_d = int((bw_d >= 0).sum())
    n_conf_apps = int((conf >= 0).any(1).sum())
    np.savez(OUT, buy_week_oracle=bw_o, buy_week_detector=bw_d, confuser_of=conf)
    print(f"oracle onset apps: {n_o} (labels<= {n_o*10})")
    print(f"detector onset apps: {n_d} (labels<= {n_d*10})")
    print(f"apps with >=1 ref confuser: {n_conf_apps}")
    # distinct-class budget for confuser arm (dedup by earliest onset)
    order = sorted([a for a in range(N) if bw_o[a] >= 17],
                   key=lambda a: (int(bw_o[a]), a))
    got = set()
    for a in order:
        for c in [a] + [int(x) for x in conf[a] if x >= 0]:
            got.add(c)
    print(f"confuser arm distinct classes (oracle onsets): {len(got)} (labels<= {len(got)*10})")
    print(f"-> {OUT}")


if __name__ == "__main__":
    main()
