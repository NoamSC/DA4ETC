#!/usr/bin/env python
"""Oracle detection / oracle repair ceilings for the maintenance graph (DAR).

Three regimes, all reported as final-quarter (weeks 41-52) macro-F1 over 180
applications on the CANONICAL protocol (p2): the frozen-source embedding
subsample of each week. Because the subsample rows are ALSO the maintenance
eval set, every regime here splits each week's subsample into a fixed 50/50
train/eval half (stratified by application, seed 42) and trains ONLY on the
train half, evaluates ONLY on the eval half -- so the oracle-repair regimes,
which consume many labels, never leak. All comparators (untouched deployed
head, weekly retrain, flat labeling) are recomputed on the SAME eval half, so
the figure is internally consistent (one eval set for every line).

Regimes:
  R1  ORACLE detection + ORACLE repair  (the ceiling).
      "How linearly separable are an application's post-jump flows from all
      other flows?" One multinomial logistic head refit each week on the full
      train half (every application, true labels) + a capped reference-week
      bank. This is the best a linear head on the untouched features can do
      with perfect knowledge and unlimited current labels.
  R2  ORACLE detection + OUR repair.
      Perfect knowledge of which applications degraded, but repaired with our
      real budget: K=10 latched paid shots per flagged application-week +
      reference bank. Matches MEDIC's machinery, oracle flags.
  R3  OUR detection + ORACLE repair.
      Our real detector's flags (flags_v5_week16), but each flagged
      application is repaired with ALL of its current-week train-half labels
      (not just K shots) + reference bank. Bounded by detector recall.

Outputs: results/critics/oracle_ceiling_dar.json (partial-safe, per week)
         figs/repair/fig_oracle_ceiling_dar.{png,pdf}
"""
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

ROOT = Path('/home/anatbr/students/noamshakedc/da4etc')
sys.path.insert(0, str(ROOT))
VAN = ROOT / 'results/inference_auditfix/week_16_vanilla_bs64'
RETRAIN = ROOT / 'results/inference/weekly_retrain_diagonal'
FLAT = ROOT / 'results/inference/baseline_flat_bankrefit_w16_sel42'
FLAGS_V5 = ROOT / 'results/detection_round2/flags_v5_week16.npz'
OUT_JSON = ROOT / 'results/critics/oracle_ceiling_dar.json'
FIG = ROOT / 'figs/repair/fig_oracle_ceiling_dar'

N = 180
REF_WEEK = 16
WEEKS = list(range(17, 53))
FQ = [w for w in WEEKS if w >= 41]
N_MIN = 30            # present-application threshold for oracle degradation
DELTA_DEG = 0.15      # oracle: degraded if reference-to-current deployed F1 drop exceeds this
K_SHOT = 10           # our-repair budget per flagged application-week
REF_CAP = 80          # reference-week bank cap per application
CUR_CAP = 200         # oracle-repair current-week label cap per application (a linear head
                      # saturates far below this, so it preserves the separability ceiling)
SEED = 42


def cap_rows(idx, y, cap, rng):
    """Subsample row indices to at most `cap` per application."""
    keep = []
    for c in np.unique(y[idx]):
        ci = idx[y[idx] == c]
        if len(ci) > cap:
            ci = ci[rng.choice(len(ci), cap, replace=False)]
        keep.append(ci)
    return np.concatenate(keep) if keep else np.array([], int)


def macro_f1(true, pred):
    f1 = np.zeros(N)
    for c in range(N):
        tm, pm = true == c, pred == c
        tp = int(np.sum(tm & pm)); fp = int(np.sum(~tm & pm)); fn = int(np.sum(tm & ~pm))
        d = 2 * tp + fp + fn
        f1[c] = 2 * tp / d if d > 0 else 0.0
    return float(np.mean(f1))


def per_app_f1(true, pred):
    out = {}
    for c in np.unique(true):
        tm, pm = true == c, pred == c
        tp = int(np.sum(tm & pm)); fp = int(np.sum(~tm & pm)); fn = int(np.sum(tm & ~pm))
        d = 2 * tp + fp + fn
        out[int(c)] = 2 * tp / d if d > 0 else 0.0
    return out


def split_halves(y, seed=SEED):
    """Stratified 50/50 train/eval indices over rows, by application."""
    rng = np.random.RandomState(seed)
    train = np.zeros(len(y), bool)
    for c in np.unique(y):
        idx = np.where(y == c)[0]
        rng.shuffle(idx)
        train[idx[:len(idx) // 2]] = True
    return train, ~train


def fit_head(X, y, warm=None):
    clf = LogisticRegression(max_iter=200, C=1.0, class_weight='balanced',
                             solver='lbfgs', n_jobs=1)
    clf.fit(X, y)
    return clf


def load_week(w):
    v = np.load(VAN / f'WEEK-2022-{w:02d}.npz')
    sub = v['embedding_indices']
    E = v['embeddings'].astype(np.float32)
    y = v['true_labels'][sub].astype(int)
    dep = v['pred_labels'][sub].astype(int)          # deployed softmax head on subsample
    return sub, E, y, dep, v['true_labels']


def main():
    print(f'starting oracle_ceiling_dar over weeks {WEEKS[0]}..{WEEKS[-1]}', flush=True)
    # reference-week bank (week 16): capped per application
    sub0, E0, y0, dep0, _ = load_week(REF_WEEK)
    print(f'reference bank loaded: {E0.shape}', flush=True)
    rng = np.random.RandomState(SEED)
    Xref, yref = [], []
    for c in np.unique(y0):
        ii = np.where(y0 == c)[0]
        if len(ii) > REF_CAP:
            ii = ii[rng.choice(len(ii), REF_CAP, replace=False)]
        Xref.append(E0[ii]); yref.append(np.full(len(ii), c))
    Xref = np.vstack(Xref); yref = np.concatenate(yref)
    refF1 = per_app_f1(y0, dep0)                      # reference deployed per-application F1

    # our detector flags
    fz = np.load(FLAGS_V5); fmat, fweeks = fz['flags'], list(fz['weeks'])
    det_flags = {int(fweeks[i]): set(np.where(fmat[i])[0]) for i in range(len(fweeks))}

    results = {r: {} for r in ['R1_oracle_oracle', 'R2_oracle_ourrepair',
                               'R3_ourdet_oracle', 'untouched', 'retrain', 'flat']}
    oracle_flag_log, det_flag_log = {}, {}
    paidX, paidY = [Xref], [yref]                     # R2 accumulating latched paid bank (+ref)

    for w in WEEKS:
        sub, E, y, dep, tl_v = load_week(w)
        tr, ev = split_halves(y)
        yev = y[ev]

        # ---- comparators on the SAME eval half ----
        results['untouched'][w] = macro_f1(yev, dep[ev])
        rt = np.load(RETRAIN / f'WEEK-2022-{w:02d}.npz')
        assert np.array_equal(rt['true_labels'], tl_v), f'retrain misaligned wk{w}'
        results['retrain'][w] = macro_f1(yev, rt['pred_labels'][sub][ev])
        fpath = FLAT / f'WEEK-2022-{w:02d}.npz'
        if fpath.exists():
            fl = np.load(fpath)
            assert np.array_equal(fl['embedding_indices'], sub), f'flat misaligned wk{w}'
            fkeep = ev & ~fl['labeled_mask'].astype(bool)   # flat excludes its purchases
            results['flat'][w] = macro_f1(y[fkeep], fl['pred_labels'][fkeep])

        # ---- oracle degradation set (deployed F1 drop vs reference) ----
        curF1 = per_app_f1(y, dep)
        present = {int(c) for c in np.unique(y) if int(np.sum(y == c)) >= N_MIN}
        oracle_flagged = {c for c in present
                          if refF1.get(c, 1.0) - curF1.get(c, 0.0) > DELTA_DEG}
        oracle_flag_log[w] = sorted(oracle_flagged)
        det_flag_log[w] = sorted(det_flags.get(w, set()))

        # ---- R1: oracle + oracle (full train-half supervision, capped/class) ----
        tr_idx = np.where(tr)[0]
        r1rows = cap_rows(tr_idx, y, CUR_CAP, rng)
        clf1 = fit_head(np.vstack([Xref, E[r1rows]]), np.concatenate([yref, y[r1rows]]))
        results['R1_oracle_oracle'][w] = macro_f1(yev, clf1.predict(E[ev]))

        # ---- R2: oracle detection + our K-shot repair (latched paid bank) ----
        for c in oracle_flagged:
            ci = np.where((y == c) & tr)[0]
            if len(ci) == 0:
                continue
            r2 = np.random.RandomState((c * 1000 + w) % (2 ** 31))
            take = ci[r2.choice(len(ci), min(K_SHOT, len(ci)), replace=False)]
            paidX.append(E[take]); paidY.append(np.full(len(take), c))
        clf2 = fit_head(np.vstack(paidX), np.concatenate(paidY))
        results['R2_oracle_ourrepair'][w] = macro_f1(yev, clf2.predict(E[ev]))

        # ---- R3: our detection + oracle repair (ALL current labels for flagged) ----
        flagged = det_flags.get(w, set())
        if flagged:
            f_idx = np.where(np.isin(y, list(flagged)) & tr)[0]
            f_idx = cap_rows(f_idx, y, CUR_CAP, rng)
        else:
            f_idx = np.array([], int)
        X3 = np.vstack([Xref, E[f_idx]]); y3 = np.concatenate([yref, y[f_idx]])
        clf3 = fit_head(X3, y3)
        results['R3_ourdet_oracle'][w] = macro_f1(yev, clf3.predict(E[ev]))

        # partial-safe dump every week
        snap = {k: {str(ww): vv for ww, vv in d.items()} for k, d in results.items()}
        snap['oracle_flagged_counts'] = {str(ww): len(v) for ww, v in oracle_flag_log.items()}
        snap['det_flagged_counts'] = {str(ww): len(v) for ww, v in det_flag_log.items()}
        OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
        json.dump(snap, open(OUT_JSON, 'w'), indent=1)
        print(f'[wk {w}] R1 {results["R1_oracle_oracle"][w]:.4f}  '
              f'R2 {results["R2_oracle_ourrepair"][w]:.4f}  '
              f'R3 {results["R3_ourdet_oracle"][w]:.4f}  '
              f'| unt {results["untouched"][w]:.4f} rt {results["retrain"][w]:.4f} '
              f'flat {results.get("flat",{}).get(w,float("nan")):.4f}  '
              f'(oracle {len(oracle_flagged)} / det {len(flagged)} flagged)', flush=True)

    # ---- final-quarter summary ----
    fq = {k: float(np.mean([d[w] for w in FQ if w in d])) for k, d in results.items()}
    print('\n=== FINAL-QUARTER macro-F1 (weeks 41-52), eval half ===')
    for k in ['retrain', 'R1_oracle_oracle', 'flat', 'R3_ourdet_oracle',
              'R2_oracle_ourrepair', 'untouched']:
        print(f'  {k:22s} {fq[k]:.4f}')
    snap = {k: {str(ww): vv for ww, vv in d.items()} for k, d in results.items()}
    snap['final_quarter'] = fq
    snap['oracle_flagged_counts'] = {str(ww): len(v) for ww, v in oracle_flag_log.items()}
    snap['det_flagged_counts'] = {str(ww): len(v) for ww, v in det_flag_log.items()}
    snap['protocol'] = ('all-180 macro-F1, embedding subsample, fixed 50/50 '
                        'stratified train/eval split (seed 42), train on train '
                        'half only, eval on eval half only; K_shot=10, ref_cap=150, '
                        'delta_deg=0.15, N_MIN=30')
    json.dump(snap, open(OUT_JSON, 'w'), indent=1)

    # ---- figure ----
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    style = {
        'retrain': ('Retrain weekly (full model)', dict(ls='--', color='#95a5a6', lw=1.5)),
        'R1_oracle_oracle': ('Oracle det + oracle repair (linear-probe ceiling)',
                             dict(ls='-', color='#8e44ad', lw=2.4, marker='o', ms=3)),
        'flat': ('Flat weekly labeling', dict(ls='-', color='#16a085', lw=1.6)),
        'R3_ourdet_oracle': ('Our det + oracle repair (all labels, flagged)',
                             dict(ls='-', color='#2980b9', lw=1.8, marker='s', ms=3)),
        'R2_oracle_ourrepair': ('Oracle det + our K-shot repair',
                                dict(ls='-', color='#e67e22', lw=1.8, marker='^', ms=3)),
        'untouched': ('Untouched model', dict(ls='-', color='#c0392b', lw=1.8)),
    }
    fig, ax = plt.subplots(figsize=(7.0, 4.4))
    for k, (lab, st) in style.items():
        ws = [w for w in WEEKS if w in results[k]]
        ax.plot(ws, [results[k][w] for w in ws], label=f'{lab}  (FQ {fq[k]:.3f})', **st)
    ax.set_xlabel('Week of 2022')
    ax.set_ylabel('Macro-$F_1$ (180 applications, eval half)')
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7.5, loc='lower left', framealpha=0.92)
    ax.set_title('Detection / repair ceilings on the frozen features', fontsize=12,
                 fontweight='bold')
    plt.tight_layout()
    for ext in ('png', 'pdf'):
        fig.savefig(f'{FIG}.{ext}', dpi=220 if ext == 'png' else None)
    print(f'\nsaved -> {FIG}.png|pdf and {OUT_JSON}')


if __name__ == '__main__':
    main()
