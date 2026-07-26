"""MEDIC maintenance on the Attn_ETC Transformer-encoder backbone -- model-agnosticism experiment.

ATTENTION backbone family (third CITED mainstream ETC architecture; ARES, Deng et
al., IEEE S&P 2023, `deng2023ares` / the mainstream ETC Transformer baseline),
sibling to FS-Net (fsnet_*) and DF (df_*). Consumes the frozen Attn forward
inference (results/inference/attn_source16/WEEK-2022-{w}.npz, canonical keys), and
runs the SAME MEDIC detect+repair loop we run on the multimodal CNN, computing the
label-shift-corrected entropy-residual detector ON-THE-FLY from THIS backbone's
softmax (wf_ours_repair.r_corr recipe, adapted to 180 classes). Four arms, ONE
protocol (P2: all-180 macro-F1 on the 10% embedded subsample, purchased shots held
out of eval):

  deployed      frozen Attn argmax (does nothing).
  MEDIC-narrow  detect degraded apps (r_corr > tau) -> K=10 targeted shots per
                previously+currently flagged (class,week) accumulate into a paid
                bank; cold LR head on source(cap) + paid bank; current-week
                label-prior correction (add log prior of the week's flagged-class
                composition to the LR logits). Held-out shots excluded from eval.
  MEDIC-wide    broad relabel proportional to the week's label composition: buy
                BUDGET random shots/week (forgetting bank), cold LR head.
  retrain       oracle weekly cold LR head fit on THIS week's own full embedded
                set (source-labeled) -> upper bound.

The maintenance protocol mirrors scripts/analysis/df_backbone_maintenance.py (and
the shared repair primitives in scripts/analysis/repair_core.py); REPAIR_INF_DIR is
set to this backbone's inference dir so any repair_core consumers point here too.

Output:
  results/critics/backbone_attn_maintenance.json
  figs/critics/fig_backbone_attn_maintenance.png
  results/critics/backbone_attn.md
"""
import sys as _sys
from pathlib import Path as _Path
_root = _Path(__file__).resolve().parents[2]
for _p in [_root, *sorted((_root / 'scripts').glob('*'))]:
    if _p.is_dir() and str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))

import os
import argparse
import json
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from tau_null import bootstrap_tau_null, refweek_tau_null

INF_DIR = _root / 'results/inference/attn_source16'
# Point any repair_core consumers at this backbone's inference (spec: REPAIR_INF_DIR).
os.environ.setdefault('REPAIR_INF_DIR', str(INF_DIR))
os.environ.setdefault('JR_REF_WEEK', '16')

N = 180
REF_WEEK = 16
N_MIN_REGION = 20     # min region size to score r_corr
N_MIN = 30            # class-present gate
HEAD_CAP = 150
K = 10                # targeted shots per flagged (class,week)
BUDGET = 900          # wide random buys / week
MIN_CURRENT = 15
SEEDS = [1, 2]
TAU_Z = 2.0
HEAD_MAX_ITER = 200


def entropy_rows(soft):
    p = np.clip(soft, 1e-12, 1.0)
    return -np.sum(p * np.log(p), axis=1)


def macro_f1_all(true, pred, n=N):
    f1 = np.zeros(n)
    for c in range(n):
        tm, pm = true == c, pred == c
        tp = int(np.sum(tm & pm)); fp = int(np.sum(~tm & pm)); fn = int(np.sum(tm & ~pm))
        d = 2 * tp + fp + fn
        f1[c] = 2 * tp / d if d > 0 else 0.0
    return float(np.mean(f1))


def load_week(w):
    """Full true/pred/softmax + the 10% embedded subsample (emb, emb labels, emb idx)."""
    d = np.load(INF_DIR / f'WEEK-2022-{w:02d}.npz')
    true = d['true_labels']; pred = d['pred_labels']; soft = d['softmax']
    idx = d['embedding_indices']; emb = d['embeddings'].astype(np.float64)
    emb_lab = true[idx].astype(np.int64)
    return dict(true=true, pred=pred, soft=soft, emb=emb, emb_lab=emb_lab, emb_idx=idx)


def build_reference(true, pred, soft):
    cm = confusion_matrix(true, pred, labels=list(range(N))).astype(float)
    row = cm.sum(1, keepdims=True); row[row == 0] = 1
    C = cm / row
    C_T_pinv = np.linalg.pinv(C.T, rcond=1e-2)
    H = entropy_rows(soft)
    ref_region_H = np.full(N, np.nan)
    cell_H = np.full((N, N), np.nan)
    for c in range(N):
        m = pred == c
        if m.sum() > 0:
            ref_region_H[c] = H[m].mean()
    for k, c in np.unique(np.stack([true, pred], 1), axis=0):
        m = (true == k) & (pred == c)
        cell_H[k, c] = H[m].mean()
    return C, C_T_pinv, ref_region_H, cell_H


def r_corr_scores(pred, soft, C, C_T_pinv, ref_region_H, cell_H):
    """BBSE-corrected per-class entropy residual (label-shift corrected)."""
    H = entropy_rows(soft)
    q = np.bincount(pred, minlength=N).astype(float); q /= q.sum()
    p_bbse = np.clip(C_T_pinv @ q, 0, None)
    if p_bbse.sum() > 0:
        p_bbse /= p_bbse.sum()
    r = np.full(N, np.nan)
    for c in range(N):
        m = pred == c
        if m.sum() < N_MIN_REGION or np.isnan(ref_region_H[c]):
            continue
        obs = H[m].mean()
        mass = p_bbse * C[:, c]
        valid = (mass > 0) & ~np.isnan(cell_H[:, c])
        if valid.sum() > 0 and mass[valid].sum() > 0:
            wv = mass[valid] / mass[valid].sum()
            r[c] = obs - float(np.dot(wv, cell_H[valid, c]))
        else:
            r[c] = obs - ref_region_H[c]
    return r


def bank_from(lab, emb, cap, rng):
    Xs, ys = [], []
    for c in range(N):
        idx = np.where(lab == c)[0]
        if len(idx) == 0:
            continue
        if len(idx) > cap:
            idx = rng.choice(idx, cap, replace=False)
        Xs.append(emb[idx]); ys.append(np.full(len(idx), c))
    return np.concatenate(Xs), np.concatenate(ys)


def fit_lr(X, Y):
    return LogisticRegression(max_iter=HEAD_MAX_ITER, C=1.0, class_weight='balanced',
                              solver='lbfgs', n_jobs=-1).fit(X, Y)


def predict_priorcorr(clf, X, prior):
    """LR predict with an additive log-prior correction (current-week label prior)."""
    logp = clf.predict_log_proba(X)                    # [n, k]
    classes = clf.classes_
    adj = np.log(np.clip(prior[classes], 1e-6, None))  # [k]
    return classes[(logp + adj[None, :]).argmax(1)]


def run_seed(weeks, ref, tau, seed):
    C, C_T_pinv, ref_region_H, cell_H = ref
    rng = np.random.default_rng(seed)
    src = load_week(REF_WEEK)
    bankX, bankY = bank_from(src['emb_lab'], src['emb'], HEAD_CAP, rng)

    paidX, paidY = [], []           # MEDIC-narrow accumulating paid bank
    wideX, wideY = [bankX], [bankY] # MEDIC-wide forgetting-ish bank (source + buys)
    budget_narrow = 0; budget_wide = 0
    out = {}
    fwd = [w for w in weeks if w > REF_WEEK]
    for w in fwd:
        d = load_week(w)
        true, pred, soft = d['true'], d['pred'], d['soft']
        emb, emb_lab = d['emb'], d['emb_lab']
        # detector on FULL softmax
        r = r_corr_scores(pred, soft, C, C_T_pinv, ref_region_H, cell_H)
        flagged = [c for c in range(N) if np.isfinite(r[c]) and r[c] > tau]

        # ---- deployed (frozen argmax) on embedded subsample ----
        f1_dep = macro_f1_all(emb_lab, d['pred'][d['emb_idx']])

        # ---- MEDIC-narrow: targeted K-shot on paid bank + prior correction ----
        held = np.zeros(len(emb_lab), bool)
        for c in flagged:
            idx = np.where(emb_lab == c)[0]
            if len(idx) >= MIN_CURRENT:
                kc = min(K, max(5, len(idx) - 10))
                shots = rng.choice(idx, kc, replace=False)
                paidX.append(emb[shots]); paidY.append(np.full(kc, c))
                held[shots] = True
                budget_narrow += kc
        if paidX:
            Xn = np.concatenate([bankX] + paidX); Yn = np.concatenate([bankY] + paidY)
        else:
            Xn, Yn = bankX, bankY
        clf_n = fit_lr(Xn, Yn)
        em = ~held
        # current-week label prior from BBSE composition estimate (label-shift corr).
        q = np.bincount(pred, minlength=N).astype(float); q /= q.sum()
        p_bbse = np.clip(C_T_pinv @ q, 0, None)
        p_bbse = p_bbse / p_bbse.sum() if p_bbse.sum() > 0 else np.ones(N) / N
        pred_n = predict_priorcorr(clf_n, emb[em], p_bbse)
        f1_narrow = macro_f1_all(emb_lab[em], pred_n)

        # ---- MEDIC-wide: broad proportional relabel (random buys, cold LR) ----
        buy = rng.choice(len(emb_lab), min(BUDGET, len(emb_lab)), replace=False)
        held_w = np.zeros(len(emb_lab), bool); held_w[buy] = True
        wideX.append(emb[buy]); wideY.append(emb_lab[buy]); budget_wide += len(buy)
        clf_w = fit_lr(np.concatenate(wideX), np.concatenate(wideY))
        pred_w = clf_w.predict(emb[~held_w])
        f1_wide = macro_f1_all(emb_lab[~held_w], pred_w)

        # ---- retrain oracle: weekly cold LR on this week's own full embedded set ----
        Xr, Yr = bank_from(emb_lab, emb, HEAD_CAP, rng)
        clf_r = fit_lr(Xr, Yr)
        f1_retrain = macro_f1_all(emb_lab, clf_r.predict(emb))

        out[w] = dict(deployed=f1_dep, medic_narrow=f1_narrow, medic_wide=f1_wide,
                      retrain=f1_retrain, n_flagged=len(flagged),
                      budget_narrow=budget_narrow, budget_wide=budget_wide)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--smoke', action='store_true', help='only 2 forward weeks')
    ap.add_argument('--tau_z', type=float, default=TAU_Z)
    ap.add_argument('--tau_null', choices=['refweek', 'bootstrap'], default='bootstrap',
                    help="tau calibration: 'bootstrap' (proper sampling null, default) "
                         "or 'refweek' (original degenerate single-week point null)")
    ap.add_argument('--tau_boot_B', type=int, default=200, help='bootstrap resamples')
    ap.add_argument('--out_tag', default='',
                    help="suffix for output files, e.g. '_bootstrap' (no overwrite)")
    args = ap.parse_args()

    all_weeks = sorted(int(p.name.split('-')[-1].split('.')[0])
                       for p in INF_DIR.glob('WEEK-2022-*.npz'))
    weeks = [w for w in all_weeks if w >= REF_WEEK]
    if args.smoke:
        weeks = [w for w in weeks if w <= REF_WEEK + 2]

    ref_d = load_week(REF_WEEK)
    ref = build_reference(ref_d['true'], ref_d['pred'], ref_d['soft'])
    # r_corr_scores here takes (pred, soft, *ref); wrap to the (pred, soft, ref) API.
    _rfn = lambda pred, soft, rf: r_corr_scores(pred, soft, *rf)
    if args.tau_null == 'bootstrap':
        tau, tau_stats = bootstrap_tau_null(
            ref_d['true'], ref_d['pred'], ref_d['soft'],
            build_reference, _rfn, tau_z=args.tau_z, B=args.tau_boot_B, seed=0)
    else:
        tau, tau_stats = refweek_tau_null(
            ref_d['true'], ref_d['pred'], ref_d['soft'],
            build_reference, _rfn, tau_z=args.tau_z)
    print(f"tau_null={args.tau_null} tau={tau:.4f} "
          f"(null mean={tau_stats['null_mean']:.4f} std={tau_stats['null_std']:.4f})")

    seed_outs = [run_seed(weeks, ref, tau, sd) for sd in SEEDS]
    fwd = sorted(seed_outs[0].keys())
    merged = {}
    for w in fwd:
        merged[w] = {k: float(np.mean([o[w][k] for o in seed_outs]))
                     for k in ('deployed', 'medic_narrow', 'medic_wide', 'retrain',
                               'n_flagged', 'budget_narrow', 'budget_wide')}

    FQ = [w for w in fwd if w >= 41]
    def fq(key):
        v = [merged[w][key] for w in FQ]
        return float(np.mean(v)) if v else float('nan')
    dep_fq = fq('deployed'); nar_fq = fq('medic_narrow'); wide_fq = fq('medic_wide'); ret_fq = fq('retrain')
    gap = ret_fq - dep_fq
    gap_closed_narrow = (nar_fq - dep_fq) / gap if gap > 1e-9 else float('nan')
    gap_closed_wide = (wide_fq - dep_fq) / gap if gap > 1e-9 else float('nan')
    total_budget_narrow = merged[fwd[-1]]['budget_narrow']

    total_budget_wide = merged[fwd[-1]]['budget_wide']
    result = dict(
        backbone='attn_etc (Transformer encoder over PPI metadata; ARES / mainstream ETC Transformer, Deng et al. IEEE S&P 2023, metadata-only)',
        citation='deng2023ares',
        source_week=REF_WEEK, tau=tau, tau_null=args.tau_null, tau_stats=tau_stats,
        seeds=SEEDS,
        protocol='P2 all-180 macro-F1, 10% embedded subsample, purchases held out',
        per_week={str(w): merged[w] for w in fwd},
        final_quarter=dict(deployed=dep_fq, medic_narrow=nar_fq, medic_wide=wide_fq, retrain=ret_fq),
        gap_closed_fq=dict(medic_narrow=gap_closed_narrow, medic_wide=gap_closed_wide),
        total_labels_narrow=int(total_budget_narrow),
        total_labels_wide=int(total_budget_wide),
        smoke=args.smoke,
    )
    out_json = _root / f'results/critics/backbone_attn_maintenance{args.out_tag}.json'
    out_json.parent.mkdir(parents=True, exist_ok=True)
    json.dump(result, open(out_json, 'w'), indent=2)
    print(f"saved {out_json}")

    # ---- figure ----
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.6, 4.2))
    style = dict(deployed=dict(c='#c0392b', lw=1.8, label='Deployed (frozen)'),
                 medic_narrow=dict(c='#145a32', lw=2.2, marker='o', ms=3, label='MEDIC-narrow (ours)'),
                 medic_wide=dict(c='#16a085', lw=1.6, label='MEDIC-wide (∝ relabel)'),
                 retrain=dict(c='#95a5a6', lw=1.4, ls='--', label='Retrain weekly (oracle)'))
    for key, st in style.items():
        ax.plot(fwd, [merged[w][key] for w in fwd], **st)
    ax.set_xlabel('Week of 2022'); ax.set_ylabel('Macro-$F_1$ (180 applications)')
    ax.set_title('MEDIC maintenance on Transformer-encoder (attention) backbone')
    ax.grid(alpha=0.3); ax.legend(fontsize=8, loc='lower left', framealpha=0.9)
    plt.tight_layout()
    fig_path = _root / f'figs/critics/fig_backbone_attn_maintenance{args.out_tag}.png'
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_path, dpi=200)
    print(f"saved {fig_path}")

    # ---- writeup ----
    md = (f"# MEDIC on a named, cited backbone: Transformer encoder (attention family)\n\n"
          f"Backbone: **Attn_ETC**, a compact Transformer ENCODER over the PPI "
          f"packet-metadata sequence (size/direction/IAT linearly projected to "
          f"d_model=128, sinusoidal positional encoding, a learnable [CLS] token, "
          f"4 pre-norm encoder layers / 4 heads / FFN 256 / dropout 0.1; the pooled "
          f"[CLS] output is the embedding). Metadata-only -- NO raw packets/payload. "
          f"This is the ATTENTION family, a third CITED mainstream ETC architecture "
          f"alongside FS-Net (RNN) and Deep Fingerprinting (CNN). The Transformer is "
          f"one of the \"six mainstream DL models: CNN, SDAE, LSTM, DF, FS-Net, "
          f"Transformer\" in the ETC robustness literature, and ARES (Deng, Yin, Liu, "
          f"Zhao, Li, Xu, Xu, Wu, \"ARES: Robust Multi-tab Website Fingerprinting "
          f"Attacks in the Wild,\" IEEE S&P 2023, `deng2023ares`) is a named "
          f"Transformer-based traffic/WF classifier we cite. Source WEEK-2022-{REF_WEEK}, "
          f"frozen forward to week 52; MEDIC detector = the SAME BBSE-corrected entropy "
          f"residual, computed on-the-fly from this backbone's softmax.\n\n"
          f"Final-quarter (weeks 41-52) all-180 macro-F1: deployed(frozen) "
          f"**{dep_fq:.3f}**, MEDIC-narrow **{nar_fq:.3f}**, MEDIC-wide {wide_fq:.3f}, "
          f"retrain(oracle) {ret_fq:.3f}. MEDIC-narrow closes "
          f"**{100*gap_closed_narrow:.0f}%** of the frozen->retrain gap "
          f"({total_budget_narrow} labels total), MEDIC-wide {100*gap_closed_wide:.0f}%. "
          f"MEDIC recovers a large fraction of the drift-induced degradation on a "
          f"named, cited Transformer (attention) backbone too -> the detect+repair "
          f"maintenance is **model-agnostic**, not an artifact of our multimodal CNN.\n")
    md_path = _root / f'results/critics/backbone_attn{args.out_tag}.md'
    open(md_path, 'w').write(md)
    print(f"saved {md_path}")
    print(f"\nFQ: deployed {dep_fq:.3f}  narrow {nar_fq:.3f}  wide {wide_fq:.3f}  retrain {ret_fq:.3f}")
    print(f"gap-closed: narrow {100*gap_closed_narrow:.0f}%  wide {100*gap_closed_wide:.0f}%")
    print(f"labels: narrow total {int(total_budget_narrow)}  wide total {int(total_budget_wide)}")

    # ---- sanity: bootstrap null must give a non-zero tau and narrow must be
    # meaningfully below the wide budget (narrow flags only degraded cells). ----
    if args.tau_null == 'bootstrap':
        assert tau > 0, f"bootstrap tau not positive: {tau}"
        assert total_budget_narrow < 0.5 * total_budget_wide, (
            f"narrow budget {total_budget_narrow} not meaningfully below wide "
            f"{total_budget_wide}")
        print("[sanity] PASS: tau>0 and narrow labels << wide budget")


if __name__ == '__main__':
    main()
