"""The "Ours" maintenance strategy for WF TemporalDrift:
BBSE-corrected entropy-residual detector + paid-bank weekly LR head.

Consumes a frozen-inference run dir (results/inference/<vanilla_run>/) with, per
split, {true_labels, pred_labels, softmax [N,C], embeddings [N,D]}. Splits used:
  train  -> reference statistics (confusion C, per-cell entropy) + repair bank
  day14..day270 -> forward time points (in order)

Per forward day d (chronological):
  1. detector: r_corr(c) = obs_H(region c) - E[H | BBSE composition of region c]
     (precision_isolation_ablation recipe; per-class, N_MIN_REGION rows).
  2. flag classes with r_corr > tau (tau from the day-0/valid null: mean+z*std).
  3. buy kc labeled shots for each flagged class with >= MIN_CURRENT current
     samples (deterministic per (class,day)); shots are HELD OUT of eval and
     added to a PAID BANK that persists across days.
  4. refit one multinomial LR head (class_weight balanced, C=1) on
     reference-bank (cap HEAD_CAP/class) + all paid shots so far; it REPLACES
     the deployed head.
  5. evaluate present-class macro-F1 of (a) deployed frozen head and (b) our
     head on the same eval mask (minus held-out shots); record label budget.

Output -> figs/wf_temporal/wf_ours_curve.json  (deployed vs ours macro-F1 + budget)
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
    z = np.load(_root / "results" / "inference" / run / f"{split}.npz")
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
    """Up to `cap` rows per class -> (X, y)."""
    Xs, ys = [], []
    for c in range(NUM_CLASSES):
        idx = np.where(true == c)[0]
        if len(idx) == 0:
            continue
        if len(idx) > cap:
            idx = rng.choice(idx, cap, replace=False)
        Xs.append(emb[idx]); ys.append(np.full(len(idx), c))
    return np.concatenate(Xs), np.concatenate(ys)


def run_seed(run, zc, ref, tau, seed):
    C, C_T_pinv, ref_region_H, cell_H = ref
    rng = np.random.default_rng(seed)
    # reference bank from train embeddings (deployed source labels)
    tr_true, _, _, tr_emb = zc["train"]
    bankX, bankY = bank_from(tr_true, tr_emb, HEAD_CAP, rng)
    paidX, paidY = [], []
    budget = 0
    out = {}
    for s in FWD:
        true, pred, soft, emb = zc[s]
        r = r_corr_scores(pred, soft, C, C_T_pinv, ref_region_H, cell_H)
        flagged = [c for c in range(NUM_CLASSES) if np.isfinite(r[c]) and r[c] > tau]
        held = np.zeros(len(true), bool)
        for c in flagged:
            idx = np.where(true == c)[0]
            if len(idx) >= MIN_CURRENT:
                kc = min(KVAL, max(5, len(idx) - 10))
                shots = rng.choice(idx, kc, replace=False)
                paidX.append(emb[shots]); paidY.append(np.full(kc, c))
                held[shots] = True
                budget += kc
        # fit head on reference bank + paid shots
        if paidX:
            X = np.concatenate([bankX] + paidX); Y = np.concatenate([bankY] + paidY)
        else:
            X, Y = bankX, bankY
        clf = LogisticRegression(max_iter=200, C=1.0, class_weight="balanced",
                                 multi_class="multinomial", n_jobs=-1)
        clf.fit(X, Y)
        evalmask = ~held
        te, pe, em = true[evalmask], pred[evalmask], emb[evalmask]
        ours_pred = clf.predict(em)
        present = np.array([np.sum(te == c) >= N_MIN for c in range(NUM_CLASSES)])
        f1_dep = per_class_f1(te, pe)
        f1_ours = per_class_f1(te, ours_pred)
        out[s] = dict(day=DAYS[s],
                      deployed=float(np.nanmean(f1_dep[present])),
                      ours=float(np.nanmean(f1_ours[present])),
                      budget=int(budget), n_flagged=len(flagged))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="frozen-inference run dir name")
    ap.add_argument("--tau_z", type=float, default=2.0,
                    help="flag threshold on r_corr = mean+z*std of the day-0/valid null")
    ap.add_argument("--out", default="figs/wf_temporal/wf_ours_curve.json")
    args = ap.parse_args()

    zc = {s: load(args.run, s) for s in ["train", "valid"] + FWD}
    ref = build_reference(*zc["train"][:3])
    # null distribution of r_corr on day-0 held-out (valid): set tau
    r_valid = r_corr_scores(zc["valid"][1], zc["valid"][2], *ref)
    finite = r_valid[np.isfinite(r_valid)]
    tau = float(finite.mean() + args.tau_z * finite.std())
    print(f"tau={tau:.4f} (valid null mean={finite.mean():.4f} std={finite.std():.4f})")

    seed_outs = [run_seed(args.run, zc, ref, tau, sd) for sd in SEEDS]
    merged = {}
    for s in FWD:
        merged[s] = dict(
            day=DAYS[s],
            deployed=float(np.mean([o[s]["deployed"] for o in seed_outs])),
            ours=float(np.mean([o[s]["ours"] for o in seed_outs])),
            budget=int(np.mean([o[s]["budget"] for o in seed_outs])),
            n_flagged=float(np.mean([o[s]["n_flagged"] for o in seed_outs])),
        )
        m = merged[s]
        print(f"{s:7s} day={m['day']:>3} deployed={m['deployed']:.4f} "
              f"ours={m['ours']:.4f} budget={m['budget']} flagged={m['n_flagged']:.0f}")
    total_budget = merged["day270"]["budget"]
    print(f"total labels bought (to day270): {total_budget}")
    outp = _root / args.out
    outp.parent.mkdir(parents=True, exist_ok=True)
    json.dump({"tau": tau, "curve": merged, "total_budget": total_budget}, open(outp, "w"), indent=2)
    print(f"saved {outp}")


if __name__ == "__main__":
    main()
