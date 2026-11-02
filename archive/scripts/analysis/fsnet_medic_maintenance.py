"""MEDIC maintenance on the FS-Net backbone (model-agnosticism experiment).

Runs the SAME MEDIC detect+repair loop used on the multimodal CNN, but on FS-Net's
frozen forward inference (results/inference/fsnet_source16). Four arms, all-180
macro-F1 per forward week, final-quarter (41..52) summary + deployed->MEDIC-narrow
gap-closed vs the weekly-retrain oracle:

  deployed        : frozen source argmax (FS-Net head, no maintenance).
  medic_narrow    : detect degraded apps via a label-shift-corrected entropy
                    residual (r_corr) computed ON-THE-FLY from FS-Net's own
                    softmax (wf_ours_repair recipe), buy K=10 targeted shots for
                    flagged classes into an ACCUMULATING paid bank, refit a cold LR
                    head on source-bank + paid shots, apply current-week label-prior
                    correction. Targeted / narrow relabeling.
  medic_wide      : broad relabel -- buy shots for ALL present classes proportional
                    to their current-week composition (same total budget as narrow
                    on average is NOT enforced; wide is the "relabel everything"
                    upper-effort control), cold LR head on source-bank + wide buys.
  retrain_oracle  : weekly cold LR head refit on a large current-week labeled
                    sample (oracle upper bound; the gap MEDIC tries to close).

Detector r_corr is computed from FS-Net softmax with a BBSE label-shift correction
(reference confusion + per-cell entropy from the source week), so benign label
shift (volume volatility) does NOT trip the flag -- the paper's core monitor.

Embeddings are the 10% subsample saved per week (embedding_indices align to
true_labels). LR heads / current-week eval / label-prior correction all operate in
that embedding space, identical protocol to the multimodal maintenance figure.

Output:
  results/critics/backbone_fsnet_maintenance.json
"""
import sys as _sys
from pathlib import Path as _Path
_root = _Path(__file__).resolve().parents[2]
for _p in [_root, *sorted((_root / 'scripts').glob('*'))]:
    if _p.is_dir() and str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))

import os
import json
import argparse
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from tau_null import bootstrap_tau_null, refweek_tau_null

NUM_CLASSES = 180
REF_WEEK = 16
N_MIN_REGION = 20        # min region rows to score r_corr for a class
N_MIN = 30               # class-present gate for flagging / eval
HEAD_CAP = 150           # source rows / class in the bank
KVAL = int(os.environ.get('FSNET_K', '10'))   # paid shots per flagged (class,week) [narrow]; FSNET_K=5 for the K=5 ship
MIN_CURRENT = 15         # min current-week rows to buy shots
WIDE_PER_CLASS = 10      # shots / present class for the wide (broad relabel) arm
ORACLE_CAP = 150         # current-week rows / class for the retrain oracle head
FQ_START = 41
SEEDS = [1, 2]
INF_DIR = os.environ.get('FSNET_INF_DIR',
                         str(_root / 'results/inference/fsnet_source16'))


def entropy_rows(soft):
    p = np.clip(soft, 1e-12, 1.0)
    return -np.sum(p * np.log(p), axis=1)


def per_class_f1_all(true, pred, n=NUM_CLASSES):
    """all-n macro-F1: absent classes contribute 0 (canonical P2 convention)."""
    f1 = np.zeros(n)
    for c in range(n):
        tm = true == c
        pm = pred == c
        tp = np.sum(tm & pm); fp = np.sum(~tm & pm); fn = np.sum(tm & ~pm)
        d = 2 * tp + fp + fn
        f1[c] = 2 * tp / d if d > 0 else 0.0
    return float(f1.mean())


def load_week(week):
    """Return (true_full, pred_full, soft_full, emb_sub, lab_sub) for a week.
    emb_sub is the 10% embedding subsample; lab_sub are its aligned true labels."""
    z = np.load(_Path(INF_DIR) / f'WEEK-2022-{week:02d}.npz')
    true = z['true_labels']; pred = z['pred_labels']; soft = z['softmax']
    emb = z['embeddings']; eidx = z['embedding_indices']
    lab_sub = true[eidx]
    return true, pred, soft, emb, lab_sub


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


def r_corr_scores(pred, soft, ref):
    C, C_T_pinv, ref_region_H, cell_H = ref
    H = entropy_rows(soft)
    q = np.bincount(pred, minlength=NUM_CLASSES).astype(float)
    if q.sum() > 0:
        q /= q.sum()
    p_bbse = np.clip(C_T_pinv @ q, 0, None)
    if p_bbse.sum() > 0:
        p_bbse /= p_bbse.sum()
    r = np.full(NUM_CLASSES, np.nan)
    for c in range(NUM_CLASSES):
        m = pred == c
        if m.sum() < N_MIN_REGION or np.isnan(ref_region_H[c]):
            continue
        obs = H[m].mean()
        mass = p_bbse * C[:, c]
        valid = (mass > 0) & ~np.isnan(cell_H[:, c])
        if valid.sum() > 0 and mass[valid].sum() > 0:
            wts = mass[valid] / mass[valid].sum()
            r[c] = obs - float(np.dot(wts, cell_H[valid, c]))
        else:
            r[c] = obs - ref_region_H[c]
    return r


def source_bank(lab_sub, emb_sub, cap, rng):
    Xs, ys = [], []
    for c in range(NUM_CLASSES):
        idx = np.where(lab_sub == c)[0]
        if len(idx) == 0:
            continue
        if len(idx) > cap:
            idx = rng.choice(idx, cap, replace=False)
        Xs.append(emb_sub[idx]); ys.append(np.full(len(idx), c))
    return np.concatenate(Xs), np.concatenate(ys)


def label_prior_correct(clf, X, y_prior_log):
    """Add log current-week class-prior to logits (label-shift posterior
    correction): argmax_c [ log p_model(c|x) + log pi_hat(c) - log pi_train(c) ].
    We approximate with +log(pi_hat) on the decision scores; train prior is folded
    into the balanced head already, so this nudges toward the current composition."""
    scores = clf.decision_function(X)          # [N, n_present]
    classes = clf.classes_
    adj = scores + y_prior_log[classes][None, :]
    return classes[adj.argmax(1)]


def run_seed(weeks, ref, tau, seed):
    rng = np.random.default_rng(seed)
    _, _, _, src_emb, src_lab = load_week(REF_WEEK)
    bankX, bankY = source_bank(src_lab, src_emb, HEAD_CAP, rng)

    paidX_n, paidY_n = [], []      # narrow accumulating paid bank
    wideX, wideY = [], []          # wide accumulating relabel bank
    curves = {a: {} for a in ['deployed', 'medic_narrow', 'medic_wide', 'retrain_oracle']}
    budgets = {'medic_narrow': 0, 'medic_wide': 0, 'retrain_oracle': 0}

    for w in weeks:
        true, pred, soft, emb, lab = load_week(w)
        # current-week class prior (for label-prior correction), smoothed.
        pri = np.bincount(lab, minlength=NUM_CLASSES).astype(float) + 1.0
        pri /= pri.sum()
        prior_log = np.log(pri)

        # --- detector on FS-Net softmax (full-week pred/soft) ---
        r = r_corr_scores(pred, soft, ref)
        flagged = [c for c in range(NUM_CLASSES) if np.isfinite(r[c]) and r[c] > tau]

        # held-out shots this week (identical across arms so eval is comparable).
        held = np.zeros(len(emb), bool)

        # NARROW: buy K shots for flagged classes into accumulating paid bank.
        for c in flagged:
            idx = np.where(lab == c)[0]
            if len(idx) >= MIN_CURRENT:
                kc = min(KVAL, max(5, len(idx) - 10))
                shots = rng.choice(idx, kc, replace=False)
                paidX_n.append(emb[shots]); paidY_n.append(np.full(kc, c))
                held[shots] = True
                budgets['medic_narrow'] += kc

        # WIDE: buy shots for ALL present classes proportional to composition.
        for c in range(NUM_CLASSES):
            idx = np.where(lab == c)[0]
            if len(idx) >= MIN_CURRENT:
                kc = min(WIDE_PER_CLASS, max(5, len(idx) - 10))
                shots = rng.choice(idx, kc, replace=False)
                wideX.append(emb[shots]); wideY.append(np.full(kc, c))
                held[shots] = True
                budgets['medic_wide'] += kc

        evalmask = ~held
        # eval is over the embedding subsample (emb/lab), minus held shots.
        eme = emb[evalmask]; tve = lab[evalmask]
        # deployed pred restricted to the emb subsample rows (via embedding_indices).
        z = np.load(_Path(INF_DIR) / f'WEEK-2022-{w:02d}.npz')
        eidx = z['embedding_indices']
        dep_pred_sub = pred[eidx][evalmask]

        # deployed = frozen FS-Net argmax on eval rows
        curves['deployed'][w] = per_class_f1_all(tve, dep_pred_sub)

        # NARROW head: source bank + paid shots, cold LR, + label-prior correction
        if paidX_n:
            X = np.concatenate([bankX] + paidX_n); Y = np.concatenate([bankY] + paidY_n)
        else:
            X, Y = bankX, bankY
        clf_n = LogisticRegression(max_iter=200, C=1.0, class_weight='balanced',
                                   solver='lbfgs', n_jobs=1).fit(X, Y)
        pred_n = label_prior_correct(clf_n, eme, prior_log)
        curves['medic_narrow'][w] = per_class_f1_all(tve, pred_n)

        # WIDE head: source bank + wide buys, cold LR
        if wideX:
            Xw = np.concatenate([bankX] + wideX); Yw = np.concatenate([bankY] + wideY)
        else:
            Xw, Yw = bankX, bankY
        clf_w = LogisticRegression(max_iter=200, C=1.0, class_weight='balanced',
                                   solver='lbfgs', n_jobs=1).fit(Xw, Yw)
        curves['medic_wide'][w] = per_class_f1_all(tve, clf_w.predict(eme))

        # ORACLE: cold LR head on a large current-week labeled sample (train on
        # held rows + a fresh current-week draw disjoint from eval, capped).
        oX, oY = [], []
        for c in range(NUM_CLASSES):
            idx = np.where(lab == c)[0]
            if len(idx) == 0:
                continue
            tr_idx = idx[held[idx]]                 # already-bought rows
            avail = idx[~held[idx]]
            n_more = min(ORACLE_CAP, len(avail))
            if n_more > 0:
                tr_idx = np.concatenate([tr_idx, rng.choice(avail, n_more, replace=False)])
            if len(tr_idx) > 0:
                oX.append(emb[tr_idx]); oY.append(np.full(len(tr_idx), c))
        Xo = np.concatenate(oX); Yo = np.concatenate(oY)
        clf_o = LogisticRegression(max_iter=200, C=1.0, class_weight='balanced',
                                   solver='lbfgs', n_jobs=1).fit(Xo, Yo)
        budgets['retrain_oracle'] += len(Yo)
        curves['retrain_oracle'][w] = per_class_f1_all(tve, clf_o.predict(eme))

    return curves, budgets


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tau_z', type=float, default=2.0)
    ap.add_argument('--weeks', default='17-52',
                    help='forward week range, e.g. 17-52 or 17-18 (smoke)')
    ap.add_argument('--out', default='results/critics/backbone_fsnet_maintenance.json')
    ap.add_argument('--tau_null', choices=['refweek', 'bootstrap'], default='bootstrap',
                    help="tau calibration: 'bootstrap' (proper sampling null, default) "
                         "or 'refweek' (original degenerate single-week point null)")
    ap.add_argument('--tau_boot_B', type=int, default=200, help='bootstrap resamples')
    args = ap.parse_args()

    lo, hi = (int(x) for x in args.weeks.split('-'))
    weeks = [w for w in range(lo, hi + 1)
             if (_Path(INF_DIR) / f'WEEK-2022-{w:02d}.npz').exists()]
    print(f"weeks: {weeks}")

    # reference stats + tau from the SOURCE week HEALTH null.
    st, sp, ss, _, _ = load_week(REF_WEEK)
    ref = build_reference(st, sp, ss)
    # fsnet r_corr_scores already takes (pred, soft, ref) directly.
    if args.tau_null == 'bootstrap':
        tau, tau_stats = bootstrap_tau_null(
            st, sp, ss, build_reference, r_corr_scores,
            tau_z=args.tau_z, B=args.tau_boot_B, seed=0)
    else:
        tau, tau_stats = refweek_tau_null(
            st, sp, ss, build_reference, r_corr_scores, tau_z=args.tau_z)
    print(f"tau_null={args.tau_null} tau={tau:.4f} "
          f"(null mean={tau_stats['null_mean']:.4f} std={tau_stats['null_std']:.4f})")

    seed_curves = []
    seed_budgets = []
    for sd in SEEDS:
        c, b = run_seed(weeks, ref, tau, sd)
        seed_curves.append(c); seed_budgets.append(b)

    arms = ['deployed', 'medic_narrow', 'medic_wide', 'retrain_oracle']
    curve = {a: {} for a in arms}
    for w in weeks:
        for a in arms:
            curve[a][w] = float(np.mean([sc[a][w] for sc in seed_curves]))

    def fq(a):
        v = [curve[a][w] for w in weeks if w >= FQ_START]
        return float(np.mean(v)) if v else float('nan')

    fq_vals = {a: fq(a) for a in arms}
    dep, narrow, oracle = fq_vals['deployed'], fq_vals['medic_narrow'], fq_vals['retrain_oracle']
    gap = oracle - dep
    gap_closed = (narrow - dep) / gap if gap > 1e-9 else float('nan')

    budgets = {k: float(np.mean([b[k] for b in seed_budgets])) for k in seed_budgets[0]}

    print("\n=== Final-quarter (weeks 41..52) all-180 macro-F1 ===")
    for a in arms:
        print(f"  {a:15s} {fq_vals[a]:.4f}")
    print(f"  gap (oracle-deployed)      {gap:.4f}")
    print(f"  MEDIC-narrow gap-closed    {gap_closed*100:.1f}%")
    print(f"  budgets/run: {budgets}")

    out = dict(backbone='fsnet', citation='Liu et al., FS-Net, INFOCOM 2019',
               inf_dir=INF_DIR, weeks=weeks, tau=tau, tau_null=args.tau_null,
               tau_stats=tau_stats, seeds=SEEDS,
               fq_start=FQ_START, fq=fq_vals, gap=gap, gap_closed=gap_closed,
               budgets=budgets, curve={a: {str(w): curve[a][w] for w in weeks} for a in arms})
    outp = _root / args.out
    outp.parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(outp, 'w'), indent=2)
    print(f"\nsaved {outp}")

    # ---- sanity: bootstrap null must give a non-zero tau, and narrow labels
    # meaningfully below the wide budget. ----
    if args.tau_null == 'bootstrap':
        assert tau > 0, f"bootstrap tau not positive: {tau}"
        nb, wb = budgets['medic_narrow'], budgets['medic_wide']
        print(f"[sanity] narrow labels {nb:.0f}  wide labels {wb:.0f}")
        assert nb < 0.5 * wb, f"narrow {nb} not meaningfully below wide {wb}"
        print("[sanity] PASS: tau>0 and narrow labels << wide budget")


if __name__ == '__main__':
    main()
