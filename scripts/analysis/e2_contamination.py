#!/usr/bin/env python
"""E2: cross-contamination decomposition of the detection residual (W16 regime).

The per-class corrected residual for region R_c (samples predicted as c) is

    r_corr(c) = obs_H(R_c) - sum_k w_k * cell_H[k,c],   w_k ∝ pi_hat[k] * C[k,c]

with C[k,c] = P(pred = c | true = k) estimated on the REFERENCE week (row-
normalised confusion matrix) and pi_hat the estimated current-week prior
(BBSE hard pinv / RLLS).  A drifting class k therefore contaminates the
residual of a healthy class c through TWO channels, both indexed by the same
entry C[k,c] (k's ROW, column c):

  (i)  drifted true-k flows physically land in region c (they did so at the
       reference rate C[k,c]; under drift they keep or increase that route),
       inflating obs_H(R_c);
  (ii) the expected-entropy weights w_k ∝ pi_hat[k] * C[k,c] shift when
       pi_hat[k] is misestimated (BBSE/RLLS assume P(X|Y) invariance, broken
       exactly for the drifting k).

Hence the "top confusers of k" are the classes c != k with the largest
reference-row mass C[k,c].  This is an attribution PROXY: the reference-week
confusion routing, not the (unobservable at deployment) current-week routing.

Deliverables
  1. Confuser false-flag stratification around detected genuine jumps.
  2. ||pi_hat - pi_true||_TV per week (RLLS + BBSE-hard), jump vs quiet weeks.
  3. Flag-volume decomposition at tau=0.10 (flags_v5): genuine /
     contamination-linked / residual-permissive.

Inputs (all read-only)
  results/inference_auditfix/week_16_vanilla_bs64/WEEK-2022-*.npz
  results/detection_round2/flags_v5_week16.npz
Outputs
  results/critics/e2_contamination.json
  results/critics/e2_contamination.md
"""

# --- repo path bootstrap ---
import sys as _sys
from pathlib import Path as _Path
_root = _Path(__file__).resolve().parents[2]
for _p in [_root, *sorted((_root / 'scripts').glob('*'))]:
    if _p.is_dir() and str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))
# --- end bootstrap ---

import json
import numpy as np
from pathlib import Path

INF_DIR   = Path('results/inference_auditfix/week_16_vanilla_bs64')
FLAGS_NPZ = Path('results/detection_round2/flags_v5_week16.npz')
OUT_JSON  = Path('results/critics/e2_contamination.json')
OUT_MD    = Path('results/critics/e2_contamination.md')

REF_WEEK   = 16
NUM_CLASSES = 180
N_MIN      = 30      # min true samples for a class to be evaluated at a week
DELTA_DEG  = 0.15    # genuine degradation threshold (task spec; also paper's)
TOP_K      = 5       # top confusers per drifting app
JUMP_HORIZON = 3     # weeks t..t+2
N_VALID_FIT = 100_000
SOFT_CLIP  = 1e-7
SEED       = 42
RCOND      = 1e-2


def per_class_f1(true, pred, n):
    f1 = np.full(n, np.nan)
    for c in range(n):
        tm = true == c
        if tm.sum() == 0:
            continue
        pm = pred == c
        tp = np.sum(tm & pm); fp = np.sum(~tm & pm); fn = np.sum(tm & ~pm)
        d = 2 * tp + fp + fn
        f1[c] = (2 * tp / d) if d > 0 else 0.0
    return f1


def tv(a, b):
    return 0.5 * float(np.abs(a - b).sum())


def main():
    from abstention.label_shift import RLLSImbalanceAdapter

    # ---- reference week: confusion matrix, f1_ref, RLLS fit sample ----------
    ref = np.load(INF_DIR / f'WEEK-2022-{REF_WEEK}.npz')
    rt, rp, rs = ref['true_labels'], ref['pred_labels'], ref['softmax']
    from sklearn.metrics import confusion_matrix
    cm = confusion_matrix(rt, rp, labels=list(range(NUM_CLASSES))).astype(float)
    row = cm.sum(axis=1, keepdims=True); row[row == 0] = 1
    C = cm / row                                  # C[k,c] = P(pred=c | true=k)
    C_T_pinv = np.linalg.pinv(C.T, rcond=RCOND)
    f1_ref = per_class_f1(rt, rp, NUM_CLASSES)

    rng = np.random.default_rng(SEED)
    nfit = min(N_VALID_FIT, len(rt))
    sub = rng.choice(len(rt), size=nfit, replace=False)
    v_soft = np.clip(rs[sub].astype(np.float64), SOFT_CLIP, 1.0)
    v_soft /= v_soft.sum(axis=1, keepdims=True)
    v_1hot = np.eye(NUM_CLASSES, dtype=np.float64)[rt[sub]]
    p_src = v_1hot.mean(axis=0)
    rlls_adapter = RLLSImbalanceAdapter()

    def pi_rlls(soft):
        t = np.clip(soft.astype(np.float64), SOFT_CLIP, 1.0)
        t /= t.sum(axis=1, keepdims=True)
        f = rlls_adapter(valid_labels=v_1hot,
                         tofit_initial_posterior_probs=t,
                         valid_posterior_probs=v_soft)
        w = np.array(f.multipliers, dtype=np.float64).ravel()
        p = np.clip(w * p_src, 0, None)
        s = p.sum()
        return p / s if (np.isfinite(s) and s > 0) else np.full(NUM_CLASSES, 1.0 / NUM_CLASSES)

    def pi_bbse(pred):
        q = np.bincount(pred, minlength=NUM_CLASSES).astype(float)
        q /= q.sum()
        p = np.clip(C_T_pinv @ q, 0, None)
        s = p.sum()
        return p / s if s > 0 else np.full(NUM_CLASSES, 1.0 / NUM_CLASSES)

    # top-K reference confusers per class (row direction, off-diagonal, mass>0)
    top_confusers = {}
    for k in range(NUM_CLASSES):
        rowk = C[k].copy(); rowk[k] = 0.0
        order = np.argsort(-rowk)
        sel = [int(c) for c in order[:TOP_K] if rowk[c] > 0]
        top_confusers[k] = sel

    # ---- flags -------------------------------------------------------------
    fz = np.load(FLAGS_NPZ)
    flags = fz['flags']                    # (36, 180) bool
    weeks = fz['weeks'].astype(int)        # 17..52
    widx = {int(w): i for i, w in enumerate(weeks)}

    # ---- per-week pass -----------------------------------------------------
    nW = len(weeks)
    F1 = np.full((nW, NUM_CLASSES), np.nan)
    NT = np.zeros((nW, NUM_CLASSES), dtype=int)
    TV_rlls = np.full(nW, np.nan)
    TV_bbse = np.full(nW, np.nan)
    for i, w in enumerate(weeks):
        d = np.load(INF_DIR / f'WEEK-2022-{w:02d}.npz')
        t, p, s = d['true_labels'], d['pred_labels'], d['softmax']
        F1[i] = per_class_f1(t, p, NUM_CLASSES)
        NT[i] = np.bincount(t, minlength=NUM_CLASSES)
        pi_true = NT[i].astype(float) / NT[i].sum()
        TV_bbse[i] = tv(pi_bbse(p), pi_true)
        TV_rlls[i] = tv(pi_rlls(s), pi_true)
        print(f'week {w}: TV_bbse={TV_bbse[i]:.4f} TV_rlls={TV_rlls[i]:.4f}', flush=True)

    present = (NT >= N_MIN) & np.isfinite(f1_ref)[None, :] & (f1_ref[None, :] > 0) \
              & np.isfinite(F1)
    drop = f1_ref[None, :] - F1
    degraded = present & (drop > DELTA_DEG)
    healthy  = present & (drop <= DELTA_DEG)

    # ---- deliverable 1: detected genuine jumps + confuser stratification ---
    jumps = []           # (k, onset_week)
    for k in range(NUM_CLASSES):
        fl = np.where(flags[:, k] & present[:, k])[0]
        if len(fl) == 0:
            continue
        i0 = int(fl[0])
        if degraded[i0, k]:
            jumps.append((k, int(weeks[i0])))

    conf_flag = conf_tot = rest_flag = rest_tot = 0
    per_jump = []
    for k, t0 in jumps:
        confs = set(top_confusers[k])
        cf = ct = rf = rtot = 0
        for w in range(t0, t0 + JUMP_HORIZON):
            if w not in widx:
                continue
            i = widx[w]
            for c in range(NUM_CLASSES):
                if c == k or not healthy[i, c]:
                    continue
                fl = bool(flags[i, c])
                if c in confs:
                    ct += 1; cf += fl
                else:
                    rtot += 1; rf += fl
        conf_flag += cf; conf_tot += ct; rest_flag += rf; rest_tot += rtot
        per_jump.append(dict(app=k, onset_week=t0,
                             top5_confusers=top_confusers[k],
                             conf_flagged=cf, conf_total=ct,
                             rest_flagged=rf, rest_total=rtot))

    d1 = dict(
        n_detected_genuine_jumps=len(jumps),
        confuser_false_flag_rate=(conf_flag / conf_tot) if conf_tot else None,
        confuser_flagged=conf_flag, confuser_total=conf_tot,
        rest_false_flag_rate=(rest_flag / rest_tot) if rest_tot else None,
        rest_flagged=rest_flag, rest_total=rest_tot,
        relative_risk=((conf_flag / conf_tot) / (rest_flag / rest_tot))
                      if (conf_tot and rest_tot and rest_flag) else None,
        per_jump=per_jump,
    )

    # ---- deliverable 2: TV by regime ---------------------------------------
    jump_weeks = sorted({t0 for _, t0 in jumps})
    jmask = np.array([int(w) in set(jump_weeks) for w in weeks])
    d2 = dict(
        jump_weeks=jump_weeks,
        n_jump_weeks=int(jmask.sum()), n_quiet_weeks=int((~jmask).sum()),
        tv_per_week=dict(weeks=[int(w) for w in weeks],
                         rlls=[float(x) for x in TV_rlls],
                         bbse=[float(x) for x in TV_bbse]),
        mean_tv=dict(
            rlls_jump=float(np.mean(TV_rlls[jmask])),
            rlls_quiet=float(np.mean(TV_rlls[~jmask])),
            bbse_jump=float(np.mean(TV_bbse[jmask])),
            bbse_quiet=float(np.mean(TV_bbse[~jmask])),
        ),
    )

    # ---- deliverable 3: flag-volume decomposition --------------------------
    n_gen = n_cont = n_perm = n_unattrib = 0
    for i in range(nW):
        active = np.where(degraded[i])[0]          # genuinely degraded this week
        cont_set = set()
        for j in active:
            cont_set.update(top_confusers[j])
        for k in range(NUM_CLASSES):
            if not flags[i, k]:
                continue
            if not present[i, k]:
                n_unattrib += 1
                continue
            if degraded[i, k]:
                n_gen += 1
            elif k in cont_set:
                n_cont += 1
            else:
                n_perm += 1
    n_eval = n_gen + n_cont + n_perm
    d3 = dict(
        tau=0.10, flags_source=str(FLAGS_NPZ),
        n_flagged_total=int(flags.sum()),
        n_flagged_evaluable=n_eval,
        n_flagged_not_evaluable=n_unattrib,
        genuine=n_gen, contamination_linked=n_cont, residual_permissive=n_perm,
        pct_genuine=100.0 * n_gen / n_eval,
        pct_contamination_linked=100.0 * n_cont / n_eval,
        pct_residual_permissive=100.0 * n_perm / n_eval,
    )

    out = dict(
        config=dict(reference_week=REF_WEEK, inference_dir=str(INF_DIR),
                    n_min=N_MIN, delta_deg=DELTA_DEG, top_k=TOP_K,
                    jump_horizon_weeks=JUMP_HORIZON, rcond=RCOND,
                    n_valid_fit=nfit, seed=SEED,
                    healthy_def=f'true F1 drop <= {DELTA_DEG} (task spec)',
                    confuser_direction='row: C[k,c]=P(pred=c|true=k), off-diagonal',
                    attribution='reference-week confuser set (proxy)'),
        deliverable1_confuser_stratification=d1,
        deliverable2_pihat_error=d2,
        deliverable3_flag_volume=d3,
    )
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_JSON, 'w') as f:
        json.dump(out, f, indent=2)
    print(f'wrote {OUT_JSON}')

    # ---- markdown ----------------------------------------------------------
    r1c = d1['confuser_false_flag_rate']; r1r = d1['rest_false_flag_rate']
    md = f"""# E2 — Cross-contamination decomposition of the detection residual (Week-16 regime)

## Methods

The corrected residual of class *c* is computed on the predicted region
R\\_c as `obs_H(R_c) - sum_k w_k cell_H[k,c]` with weights
`w_k ∝ pi_hat[k] · C[k,c]`, where `C[k,c] = P(pred=c | true=k)` is the
row-normalised reference-week (WEEK-2022-16) confusion matrix and `pi_hat`
the estimated current-week prior. A drifting class *k* can contaminate the
residual of a healthy class *c* through (i) its flows physically landing in
region c — routed at the reference rate `C[k,c]` — inflating the observed
entropy, and (ii) mis-estimation of `pi_hat[k]` perturbing the expected-entropy
weights, again through `C[k,c]`. Both channels are indexed by the **row** of
the drifting class, so we define the top-{TOP_K} confusers of *k* as the classes
with the largest off-diagonal row mass `C[k,c]`. This stratifies by the
**reference-week** confuser set, an attribution proxy: current-week routing of
drifted flows is what actually contaminates, but is unobservable without labels.

Data: frozen Week-16 source model, weeks 17–52
(`{INF_DIR}`, data_sample_frac=0.1, seed=42); detector flags
`{FLAGS_NPZ}` (v5, residual threshold tau=0.10); per-class true F1 and true
priors recomputed from the same npz files; genuine degradation = true F1 drop
> {DELTA_DEG} vs the reference week, healthy = drop ≤ {DELTA_DEG}, evaluated only
where a class has ≥ {N_MIN} true samples and a positive reference F1.
Detected genuine jump = app first flagged at week *t* with a genuine drop at
*t*; the stratification pools healthy app-weeks over weeks *t..t+2* across all
{d1['n_detected_genuine_jumps']} jumps. `pi_hat`: BBSE-hard (truncated pinv of
C^T, rcond={RCOND}) and RLLS (abstention reference implementation, fit on a
{nfit:,}-sample reference subsample); `pi_true` = per-week true class
frequencies; error = total-variation distance.

## Results

**(1) Confuser false-flag stratification.** Across {d1['n_detected_genuine_jumps']}
detected genuine jumps, healthy top-5 reference confusers of the jumping app are
falsely flagged in {d1['confuser_flagged']}/{d1['confuser_total']} app-weeks
({100*r1c:.1f}%) during weeks t..t+2, versus {d1['rest_flagged']}/{d1['rest_total']}
({100*r1r:.1f}%) for all other healthy apps — a relative risk of
{d1['relative_risk']:.2f}.

**(2) Prior-estimate error by regime.** Mean TV distance between the estimated
and true weekly prior: RLLS {d2['mean_tv']['rlls_jump']:.4f} in jump weeks
(≥1 new genuine jump; n={d2['n_jump_weeks']}) vs {d2['mean_tv']['rlls_quiet']:.4f}
in quiet weeks (n={d2['n_quiet_weeks']}); BBSE-hard
{d2['mean_tv']['bbse_jump']:.4f} vs {d2['mean_tv']['bbse_quiet']:.4f}.

**(3) Flag-volume decomposition (tau=0.10).** Of {d3['n_flagged_evaluable']}
evaluable flagged app-weeks over weeks 17–52 ({d3['n_flagged_not_evaluable']}
flagged app-weeks excluded for insufficient support):
{d3['pct_genuine']:.1f}% are genuine (true drop > {DELTA_DEG}),
{d3['pct_contamination_linked']:.1f}% are contamination-linked (healthy, but a
top-5 reference confuser of an app genuinely degraded that week), and
{d3['pct_residual_permissive']:.1f}% are residual/threshold-permissive (healthy,
not confuser-linked). "Active jump" in (3) means the source app is genuinely
degraded (drop > {DELTA_DEG}) in that same week, whether or not it was itself
flagged.

All numbers: `results/critics/e2_contamination.json`.
"""
    with open(OUT_MD, 'w') as f:
        f.write(md)
    print(f'wrote {OUT_MD}')


if __name__ == '__main__':
    main()
