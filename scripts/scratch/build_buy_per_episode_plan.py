#!/usr/bin/env python
"""
Build the PER-EPISODE buy plan for buy_once_runner.py (--arm buy_per_episode).

Flag schedule is derived EXACTLY as the canonical W16 MEDIC (full-RLLS) run does
(scripts/analysis/medic_fullrlls_maintenance.py):
  1. BBSE panel via repair_core.load_panel() on jr.PANEL
     (figs/isolation_w16/isolation_scores_cache.npz), is_flagged: R_corr > THR
     (0.21595...) & Ntrue >= N_MIN (30)  -> 1,971 (app,week) pairs.
  2. RLLS-detect panel: R_rlls from figs/isolation_w16/estimator_variants_cache.npz,
     threshold calibrated to fire the SAME total count as the BBSE panel
     (build_rlls_panel, copied verbatim below) -> 1,970 pairs, thr_rlls 0.22816.
     This RLLS schedule is what the canonical MEDIC arm buys on.

Episodes per application = maximal consecutive runs of flagged weeks (a gap of
>=1 unflagged week ends an episode). Plan = one K=10 buy at EACH episode's
FIRST week (vs buy-once, which buys only at the first-ever onset).

Output: results/critics/buy_per_episode_plan.npz with parallel int arrays
  episode_class[E], episode_week[E], episode_len[E].
CPU, seconds.
"""
import os
import sys

import numpy as np

ROOT = "/home/anatbr/students/noamshakedc/da4etc"
os.environ.setdefault("REPAIR_INF_DIR", "results/inference_auditfix/week_16_vanilla_bs64")
os.environ.setdefault("JR_REF_WEEK", "16")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts/analysis"))
import repair_core as rc  # noqa: E402  (canonical panel + is_flagged)

OUT = os.path.join(ROOT, "results/critics/buy_per_episode_plan.npz")
EST_CACHE = os.environ.get("MEDIC_EST_CACHE",
                           os.path.join(ROOT, "figs/isolation_w16/estimator_variants_cache.npz"))
K_SHOT = 10
CANON_FLAGGED_PAIRS = 1970   # canonical W16 full-RLLS run (n_flags_rlls)
CANON_BBSE_PAIRS = 1971      # canonical W16 BBSE panel (n_flags_bbse)


def build_rlls_panel(bbse_panel, match_count):
    """Verbatim from medic_fullrlls_maintenance.build_rlls_panel (canonical)."""
    c = np.load(EST_CACHE)
    wn = c["week_nums"].astype(int)
    R = c["R_rlls"]
    row_of = {int(wn[i]): i for i in range(len(wn))}
    Nt = np.zeros_like(R)
    for i, w in enumerate(wn):
        if int(w) in bbse_panel["row_of"]:
            Nt[i] = bbse_panel["Nt"][bbse_panel["row_of"][int(w)]]
    fwd = sorted(w for w in wn if w > rc.REF_WEEK and w in row_of)
    cands = [R[row_of[w], cc] for w in fwd for cc in range(rc.N_CLASSES)
             if Nt[row_of[w], cc] >= rc.N_MIN and np.isfinite(R[row_of[w], cc])]
    cands.sort(reverse=True)
    thr = cands[min(match_count, len(cands)) - 1]
    Rsh = R - thr + rc.THR                     # is_flagged: Rsh>THR <=> R>thr
    panel = dict(R=Rsh, Nt=Nt, row_of=row_of, fwd_all=fwd)
    panel["flagged_weeks"] = {cc: [w for w in fwd if rc.is_flagged(panel, w, cc)]
                              for cc in range(rc.N_CLASSES)}
    nfl = sum(len(v) for v in panel["flagged_weeks"].values())
    return panel, nfl, thr


def main():
    bbse = rc.load_panel()
    n_bbse = sum(len(v) for v in bbse["flagged_weeks"].values())
    assert n_bbse == CANON_BBSE_PAIRS, \
        f"BBSE flag count {n_bbse} != canonical {CANON_BBSE_PAIRS} -- wrong panel/THR?"
    rpanel, n_rlls, thr = build_rlls_panel(bbse, n_bbse)
    assert n_rlls == CANON_FLAGGED_PAIRS, \
        f"RLLS flag count {n_rlls} != canonical {CANON_FLAGGED_PAIRS}"
    print(f"flagged pairs: BBSE={n_bbse}, RLLS={n_rlls} (canonical), thr_rlls={thr:.5f}")

    ec, ew, el = [], [], []
    for c in range(rc.N_CLASSES):
        wk = rpanel["flagged_weeks"][c]         # sorted forward weeks
        i = 0
        while i < len(wk):
            j = i
            while j + 1 < len(wk) and wk[j + 1] == wk[j] + 1:
                j += 1
            ec.append(c)
            ew.append(wk[i])
            el.append(j - i + 1)
            i = j + 1

    ec = np.asarray(ec, int)
    ew = np.asarray(ew, int)
    el = np.asarray(el, int)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    np.savez(OUT, episode_class=ec, episode_week=ew, episode_len=el)

    n_ep = len(ec)
    print(f"n_episodes: {n_ep}  (distinct apps: {len(np.unique(ec))})")
    print(f"planned labels (K={K_SHOT}/episode): <= {n_ep * K_SHOT}")
    print(f"episode length: mean {el.mean():.2f}, median {int(np.median(el))}, "
          f"max {int(el.max())}; singletons {int((el == 1).sum())}")
    print(f"-> {OUT}")


if __name__ == "__main__":
    main()
