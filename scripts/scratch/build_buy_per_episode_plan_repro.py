#!/usr/bin/env python
"""
NEW-BACKBONE repro of build_buy_per_episode_plan.py (clip+mask, cosine LR, wk16).

Same construction as the old-backbone builder, but:
  * panel / est-cache / vanilla dir taken from env (JR_PANEL, MEDIC_EST_CACHE,
    REPAIR_INF_DIR), pointing at figs_repro/ + the new vanilla cache;
  * NO hardcoded flag-count assertions (old builder asserted the OLD-backbone
    canonical 1970/1971; the new backbone's healthy panel is denser);
  * the RLLS panel is count-matched to the NEW-backbone BBSE panel exactly as the
    canonical new-backbone MEDIC-narrow run does (medic_fullrlls_maintenance.py,
    which reported BBSE=2509 RLLS=2508 thr_rlls=0.2219 on this cache).

Output: results/critics_repro/buy_per_episode_plan_repro.npz
  episode_class[E], episode_week[E], episode_len[E].
Parents unmodified. CPU, seconds.
"""
import os
import sys

import numpy as np

ROOT = "/home/anatbr/students/noamshakedc/da4etc"
os.environ.setdefault("REPAIR_INF_DIR", "results/inference/cesnet_mm_repro_w16_vanilla")
os.environ.setdefault("JR_REF_WEEK", "16")
os.environ.setdefault("JR_PANEL", os.path.join(ROOT, "figs_repro/isolation_scores_cache.npz"))
os.environ.setdefault("MEDIC_EST_CACHE", os.path.join(ROOT, "figs_repro/estimator_variants_cache.npz"))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts/analysis"))
import repair_core as rc  # noqa: E402  (canonical panel + is_flagged)

OUT = os.path.join(ROOT, "results/critics_repro/buy_per_episode_plan_repro.npz")
EST_CACHE = os.environ["MEDIC_EST_CACHE"]
K_SHOT = 10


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
    print(f"[cfg] REF={rc.REF_WEEK} THR={rc.THR:.5f} panel={os.environ['JR_PANEL']}")
    print(f"[cfg] est_cache={EST_CACHE}")
    bbse = rc.load_panel()
    n_bbse = sum(len(v) for v in bbse["flagged_weeks"].values())
    rpanel, n_rlls, thr = build_rlls_panel(bbse, n_bbse)
    print(f"flagged pairs (NEW backbone): BBSE={n_bbse}, RLLS={n_rlls}, thr_rlls={thr:.5f}")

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
