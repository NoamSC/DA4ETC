"""FLAT vs TARGETED maintenance comparison on WF TemporalDrift.

Tests whether detector-targeted repair beats flat random labeling on a real
dataset over time, and whether the win tracks drift breadth (flagged fraction),
reproducing the CESNET sparse-drift crossover
(results/critics/sparse_drift_crossover.md).

Three arms, all through the SAME bank-refit head machinery
(copied from scripts/analysis/wf_ours_repair.py; that file is NOT modified):
  UNTOUCHED : deployed frozen day-0 head, evaluated forward.
  TARGETED  : BBSE detector flags drifted websites -> buy K=10 adaptive shots per
              flagged website (held out of eval, accumulated in a paid bank) ->
              refit multinomial LR head on reference bank + paid shots.
  FLAT      : buy B random labeled traces this period (B = the SAME per-day budget
              the targeted arm spent, per period increments 100/180/530/600/730)
              spread over present websites, held out of eval, accumulated in a flat
              bank -> refit the SAME LR head on reference bank + flat bank.
  2 selection seeds for each of TARGETED and FLAT; the reported per-day number is
  the seed mean.

Metrics (both reported, per day):
  all-102     : present-class macro-F1 over all 102 websites (present = Ntrue>=N_MIN
                & day-0 ref-F1 > 0), matching fig_wf_maintenance.
  drifted-set : same macro-F1 but restricted to the websites FLAGGED by the detector
                that period (the drifted set), intersected with the present mask.
                This mirrors the CESNET drifted-set metric; the flagged set is the
                SAME set used to define the targeted repair region that day, so it
                is a fair per-day comparison across arms.

Budget matching: FLAT's per-period increment is set to the targeted arm's per-day
budget increment read from figs/wf_temporal/wf_ours_curve.json (cumulative budget),
NOT re-derived, so the two arms spend the identical number of labels each period.

Output -> results/critics/wf_flat_vs_targeted.json  (per-day, both metrics, all arms)
"""
import sys as _sys
from pathlib import Path as _Path
_root = _Path(__file__).resolve().parents[2]
for _p in [_root, *sorted((_root / 'scripts').glob('*'))]:
    if _p.is_dir() and str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))

import argparse
import json
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix

NUM_CLASSES = 102
N_MIN_REGION = 20
N_MIN = 30
HEAD_CAP = 150
KVAL = 10
MIN_CURRENT = 15
SEEDS = [1, 2]
FWD = ["day14", "day30", "day90", "day150", "day270"]
DAYS = {"day14": 14, "day30": 30, "day90": 90, "day150": 150, "day270": 270}
INF = _root / "results" / "inference"


# ----- shared helpers (copied verbatim from wf_ours_repair.py) --------------

def entropy_rows(soft):
    p = np.clip(soft, 1e-12, 1.0)
    return -np.sum(p * np.log(p), axis=1)


def per_class_f1(true, pred, n=NUM_CLASSES):
    f1 = np.full(n, np.nan)
    for c in range(n):
        tm = true == c
        if tm.sum() == 0:
            continue
        pm = pred == c
        tp = np.sum(tm & pm); fp = np.sum(~tm & pm); fn = np.sum(tm & ~pm)
        d = 2 * tp + fp + fn
        f1[c] = 2 * tp / d if d > 0 else 0.0
    return f1


def load(run, split):
    z = np.load(INF / run / f"{split}.npz")
    return z["true_labels"], z["pred_labels"], z["softmax"], z["embeddings"]


def build_reference(true, pred, soft):
    cm = confusion_matrix(true, pred, labels=list(range(NUM_CLASSES))).astype(float)
    row = cm.sum(1, keepdims=True); row[row == 0] = 1
    C = cm / row
    C_T_pinv = np.linalg.pinv(C.T, rcond=1e-2)
    H = entropy_rows(soft)
    ref_region_H = np.full(NUM_CLASSES, np.nan)
    cell_H = np.full((NUM_CLASSES, NUM_CLASSES), np.nan)
    for c in range(NUM_CLASSES):
        m = pred == c
        if m.sum() > 0:
            ref_region_H[c] = H[m].mean()
    for k, c in np.unique(np.stack([true, pred], 1), axis=0):
        m = (true == k) & (pred == c)
        cell_H[k, c] = H[m].mean()
    return C, C_T_pinv, ref_region_H, cell_H


def r_corr_scores(pred, soft, C, C_T_pinv, ref_region_H, cell_H):
    H = entropy_rows(soft)
    q = np.bincount(pred, minlength=NUM_CLASSES).astype(float); q /= q.sum()
    p_bbse = np.clip(C_T_pinv @ q, 0, None)
    if p_bbse.sum() > 0:
        p_bbse /= p_bbse.sum()
    r = np.full(NUM_CLASSES, np.nan)
    for c in range(NUM_CLASSES):
        m = pred == c
        n = m.sum()
        if n < N_MIN_REGION or np.isnan(ref_region_H[c]):
            continue
        obs = H[m].mean()
        mass = p_bbse * C[:, c]
        valid = (mass > 0) & ~np.isnan(cell_H[:, c])
        if valid.sum() > 0 and mass[valid].sum() > 0:
            w = mass[valid] / mass[valid].sum()
            r[c] = obs - float(np.dot(w, cell_H[valid, c]))
        else:
            r[c] = obs - ref_region_H[c]
    return r


def bank_from(true, emb, cap, rng):
    Xs, ys = [], []
    for c in range(NUM_CLASSES):
        idx = np.where(true == c)[0]
        if len(idx) == 0:
            continue
        if len(idx) > cap:
            idx = rng.choice(idx, cap, replace=False)
        Xs.append(emb[idx]); ys.append(np.full(len(idx), c))
    return np.concatenate(Xs), np.concatenate(ys)


def fit_head(bankX, bankY, extraX, extraY):
    if extraX:
        X = np.concatenate([bankX] + extraX); Y = np.concatenate([bankY] + extraY)
    else:
        X, Y = bankX, bankY
    clf = LogisticRegression(max_iter=200, C=1.0, class_weight="balanced",
                             multi_class="multinomial", n_jobs=-1)
    clf.fit(X, Y)
    return clf


def macro_f1_masked(true, pred, present, subset=None):
    """present-class macro-F1; if subset given (bool[C]), intersect with present."""
    f1 = per_class_f1(true, pred)
    mask = present.copy()
    if subset is not None:
        mask = mask & subset
    if mask.sum() == 0:
        return float("nan")
    return float(np.nanmean(f1[mask]))


# ----- the three arms -------------------------------------------------------

def flagged_per_day(zc, ref, tau):
    """Detector-flagged website set per forward day (deterministic, seed-free)."""
    C, C_T_pinv, ref_region_H, cell_H = ref
    flags = {}
    for s in FWD:
        _, pred, soft, _ = zc[s]
        r = r_corr_scores(pred, soft, C, C_T_pinv, ref_region_H, cell_H)
        flags[s] = np.array(
            [np.isfinite(r[c]) and r[c] > tau for c in range(NUM_CLASSES)])
    return flags


def run_targeted(zc, ref, tau, seed, flags):
    C, C_T_pinv, ref_region_H, cell_H = ref
    rng = np.random.default_rng(seed)
    tr_true, _, _, tr_emb = zc["train"]
    bankX, bankY = bank_from(tr_true, tr_emb, HEAD_CAP, rng)
    paidX, paidY = [], []
    budget = 0
    out = {}
    for s in FWD:
        true, pred, soft, emb = zc[s]
        flagged = [c for c in range(NUM_CLASSES) if flags[s][c]]
        held = np.zeros(len(true), bool)
        for c in flagged:
            idx = np.where(true == c)[0]
            if len(idx) >= MIN_CURRENT:
                kc = min(KVAL, max(5, len(idx) - 10))
                shots = rng.choice(idx, kc, replace=False)
                paidX.append(emb[shots]); paidY.append(np.full(kc, c))
                held[shots] = True
                budget += kc
        clf = fit_head(bankX, bankY, paidX, paidY)
        evalmask = ~held
        te, em = true[evalmask], emb[evalmask]
        pred_head = clf.predict(em)
        present = np.array([np.sum(te == c) >= N_MIN for c in range(NUM_CLASSES)])
        drift = flags[s]
        out[s] = dict(
            budget=int(budget),
            all102=macro_f1_masked(te, pred_head, present),
            drifted=macro_f1_masked(te, pred_head, present, subset=drift),
        )
    return out


def run_flat(zc, ref, seed, incr, flags):
    """FLAT: buy `incr[s]` random present-website traces this period, accumulate."""
    rng = np.random.default_rng(1000 + seed)
    tr_true, _, _, tr_emb = zc["train"]
    bankX, bankY = bank_from(tr_true, tr_emb, HEAD_CAP, rng)
    flatX, flatY = [], []
    budget = 0
    out = {}
    for s in FWD:
        true, pred, soft, emb = zc[s]
        # present websites this day (>= N_MIN true samples): the eligible pool
        Nt = np.array([np.sum(true == c) for c in range(NUM_CLASSES)])
        present_pool = np.where(Nt >= N_MIN)[0]
        # spread B labels over present websites, drawn WITHOUT replacement from all
        # rows belonging to present websites (uniform over traces, so proportional
        # to website volume -- matches "B random labeled traces spread over present
        # websites"); held out of eval.
        pool_rows = np.where(np.isin(true, present_pool))[0]
        B = int(incr[s])
        B = min(B, len(pool_rows))
        chosen = rng.choice(pool_rows, B, replace=False)
        held = np.zeros(len(true), bool)
        held[chosen] = True
        flatX.append(emb[chosen]); flatY.append(true[chosen])
        budget += B
        clf = fit_head(bankX, bankY, flatX, flatY)
        evalmask = ~held
        te, em = true[evalmask], emb[evalmask]
        pred_head = clf.predict(em)
        present = np.array([np.sum(te == c) >= N_MIN for c in range(NUM_CLASSES)])
        drift = flags[s]
        out[s] = dict(
            budget=int(budget),
            all102=macro_f1_masked(te, pred_head, present),
            drifted=macro_f1_masked(te, pred_head, present, subset=drift),
        )
    return out


def run_untouched(zc, flags):
    """Deployed frozen head, evaluated forward (no purchases -> full eval)."""
    out = {}
    for s in FWD:
        true, pred, soft, emb = zc[s]
        present = np.array([np.sum(true == c) >= N_MIN for c in range(NUM_CLASSES)])
        drift = flags[s]
        out[s] = dict(
            all102=macro_f1_masked(true, pred, present),
            drifted=macro_f1_masked(true, pred, present, subset=drift),
        )
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="wf_day0_vanilla")
    ap.add_argument("--ours_json", default="figs/wf_temporal/wf_ours_curve.json")
    ap.add_argument("--out", default="results/critics/wf_flat_vs_targeted.json")
    args = ap.parse_args()

    zc = {s: load(args.run, s) for s in ["train", "valid"] + FWD}
    ref = build_reference(*zc["train"][:3])

    # tau: reuse the SAME calibration as ours_curve (day-0/valid null, mean+2sd).
    r_valid = r_corr_scores(zc["valid"][1], zc["valid"][2], *ref)
    finite = r_valid[np.isfinite(r_valid)]
    tau = float(finite.mean() + 2.0 * finite.std())

    ours = json.load(open(_root / args.ours_json))
    cum = {s: ours["curve"][s]["budget"] for s in FWD}
    prev = 0
    incr = {}
    for s in FWD:
        incr[s] = cum[s] - prev
        prev = cum[s]
    print("per-period flat budget increments:", {s: incr[s] for s in FWD})

    flags = flagged_per_day(zc, ref, tau)
    n_flagged = {s: int(flags[s].sum()) for s in FWD}
    print("tau=%.4f  n_flagged=%s" % (tau, n_flagged))

    untouched = run_untouched(zc, flags)
    tgt_seeds = [run_targeted(zc, ref, tau, sd, flags) for sd in SEEDS]
    flat_seeds = [run_flat(zc, ref, sd, incr, flags) for sd in SEEDS]

    def mean_over(seeds, s, key):
        return float(np.mean([o[s][key] for o in seeds]))

    result = {"tau": tau, "incr": {s: int(incr[s]) for s in FWD}, "days": {}}
    for s in FWD:
        result["days"][s] = dict(
            day=DAYS[s],
            n_flagged=n_flagged[s],
            flagged_frac=n_flagged[s] / NUM_CLASSES,
            budget=cum[s],
            untouched=dict(all102=untouched[s]["all102"],
                           drifted=untouched[s]["drifted"]),
            targeted=dict(all102=mean_over(tgt_seeds, s, "all102"),
                          drifted=mean_over(tgt_seeds, s, "drifted"),
                          all102_seeds=[o[s]["all102"] for o in tgt_seeds],
                          drifted_seeds=[o[s]["drifted"] for o in tgt_seeds],
                          spent=mean_over(tgt_seeds, s, "budget")),
            flat=dict(all102=mean_over(flat_seeds, s, "all102"),
                      drifted=mean_over(flat_seeds, s, "drifted"),
                      all102_seeds=[o[s]["all102"] for o in flat_seeds],
                      drifted_seeds=[o[s]["drifted"] for o in flat_seeds]),
        )
        d = result["days"][s]
        print(f"{s:7s} flagged={n_flagged[s]:>3} ({d['flagged_frac']*100:4.0f}%)  "
              f"all102 U={d['untouched']['all102']:.3f} T={d['targeted']['all102']:.3f} "
              f"F={d['flat']['all102']:.3f} (T-F={d['targeted']['all102']-d['flat']['all102']:+.3f})  "
              f"| drifted U={d['untouched']['drifted']:.3f} T={d['targeted']['drifted']:.3f} "
              f"F={d['flat']['drifted']:.3f} (T-F={d['targeted']['drifted']-d['flat']['drifted']:+.3f})")

    outp = _root / args.out
    outp.parent.mkdir(parents=True, exist_ok=True)
    json.dump(result, open(outp, "w"), indent=2)
    print(f"saved {outp}")


if __name__ == "__main__":
    main()
