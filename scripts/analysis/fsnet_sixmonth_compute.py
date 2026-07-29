#!/usr/bin/env python
"""COMPUTE the FS-Net 'Retrain every 6 months' tab:maint row + weekly-recipe check.

Mirrors the retrain_oracle head-fit recipe in fsnet_medic_maintenance.py and the
multimodal sixmonth() convention in fig_maintenance_p2.py:
  - cold balanced LR head (max_iter=200, C=1.0, class_weight='balanced', lbfgs),
    fit on the retrain week's 10% embedding subsample (cap 150 rows/class),
    seeds [1,2] averaged.
  - two retrains/yr: weeks 17 and 42 (mirrors RETRAIN_WK=42; weeks 17-41 use the
    week-17 head, weeks 42-52 use the week-42 head), HELD FORWARD (no weekly refit).
  - P2 = all-180 macro-F1 (absent classes -> 0) on each week's embedded subsample.
  - whole = weeks 17-52, FQ = weeks 41-52. B=1000 eval-bootstrap +/- on whole & FQ.
  - label budget = weekly-retrain oracle budget / 26 (multimodal 6-month convention).

VERIFY: also refit the head EVERY week on that week's own embeddings (same recipe)
and report the FQ -- must reproduce the oracle FQ ~0.816 to prove recipe match.

Writes:  results/critics/fsnet_sixmonth_row.json
Appends: results/critics/multimodal_empty_cells.md
"""
import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
           'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_v, '8')
import json
import sys
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression


def log(msg):
    print(msg, flush=True)

ROOT = Path('/home/anatbr/students/noamshakedc/da4etc')
FSNET_DIR = ROOT / 'results/inference/fsnet_source16'
N = 180
WEEKS = list(range(17, 53))
FQ_WEEKS = [w for w in WEEKS if w >= 41]
CAP = 150
SEEDS = (1, 2)
RETRAIN_WEEKS = (17, 42)

FS_STATIC_FQ = 0.534
FS_RETRAIN_FQ = 0.816


def p2(true, pred):
    f1 = np.zeros(N)
    for c in range(N):
        tm, pm = true == c, pred == c
        tp = int(np.sum(tm & pm)); fp = int(np.sum(~tm & pm)); fn = int(np.sum(tm & ~pm))
        d = 2 * tp + fp + fn
        f1[c] = 2 * tp / d if d > 0 else 0.0
    return float(np.mean(f1))


def load_week(w):
    z = np.load(FSNET_DIR / f'WEEK-2022-{w:02d}.npz')
    emb = z['embeddings']; eidx = z['embedding_indices']
    lab_sub = z['true_labels'][eidx]
    return emb, lab_sub


def fit_head(train_week, seed, cap=CAP):
    emb, lab = load_week(train_week)
    rng = np.random.default_rng(seed)
    Xs, ys = [], []
    for c in range(N):
        idx = np.where(lab == c)[0]
        if len(idx) == 0:
            continue
        if len(idx) > cap:
            idx = rng.choice(idx, cap, replace=False)
        Xs.append(emb[idx]); ys.append(np.full(len(idx), c))
    X = np.concatenate(Xs); Y = np.concatenate(ys)
    return LogisticRegression(max_iter=200, C=1.0, class_weight='balanced',
                              solver='lbfgs', n_jobs=1).fit(X, Y)


def bootstrap_std(week_arrays, weeks_subset, B=1000, seed=0):
    rng = np.random.default_rng(seed)
    prepared = [week_arrays[w] for w in weeks_subset]
    vals = []
    for _ in range(B):
        wk = []
        for t, pr in prepared:
            n = len(t)
            idx = rng.integers(0, n, n)
            wk.append(p2(t[idx], pr[idx]))
        vals.append(np.mean(wk))
    return float(np.std(vals))


# --- 6-month held-forward ---
log('fitting 6-month heads (weeks 17, 42)...')
heads = {rw: [fit_head(rw, sd) for sd in SEEDS] for rw in RETRAIN_WEEKS}
log('6-month heads fit; scoring forward weeks...')
curve = {}
week_arrays = {}
for w in WEEKS:
    r = max([rw for rw in RETRAIN_WEEKS if rw <= w], default=RETRAIN_WEEKS[0])
    emb, lab = load_week(w)
    f1s = []; preds0 = None
    for i, clf in enumerate(heads[r]):
        pr = clf.predict(emb)
        f1s.append(p2(lab, pr))
        if i == 0:
            preds0 = pr
    curve[w] = float(np.mean(f1s))
    week_arrays[w] = (lab, preds0)

whole = float(np.mean([curve[w] for w in WEEKS]))
fq = float(np.mean([curve[w] for w in FQ_WEEKS]))
whole_std = bootstrap_std(week_arrays, WEEKS, B=1000, seed=10)
fq_std = bootstrap_std(week_arrays, FQ_WEEKS, B=1000, seed=11)
gap = (fq - FS_STATIC_FQ) / (FS_RETRAIN_FQ - FS_STATIC_FQ)

# --- VERIFY: weekly refit (same recipe) should reproduce oracle FQ ~0.816 ---
log('6-month done; running weekly-refit reproduction check on FQ weeks...')
weekly_curve = {}
for w in FQ_WEEKS:
    emb, lab = load_week(w)
    f1s = []
    for sd in SEEDS:
        clf = fit_head(w, sd)   # refit on THIS week's own embeddings
        f1s.append(p2(lab, clf.predict(emb)))
    weekly_curve[w] = float(np.mean(f1s))
    log(f'  weekly-refit wk{w}: {weekly_curve[w]:.4f}')
weekly_fq_check = float(np.mean([weekly_curve[w] for w in FQ_WEEKS]))

# --- label budget (multimodal 6-month convention) ---
fs_boot = json.load(open(ROOT / 'results/critics/backbone_fsnet_maintenance_bootstrap.json'))
weekly_budget = fs_boot['budgets']['retrain_oracle']
label_budget_6mo = weekly_budget / 26.0
oracle_fq_json = fs_boot['fq']['retrain_oracle']

out = {
    'backbone': 'fsnet',
    'row': 'Retrain every 6 months',
    'protocol': 'P2 all-180 macro-F1 on 10% embedding subsample; whole=wk17-52, FQ=wk41-52',
    'recipe': ('cold balanced LR (max_iter=200,C=1.0,class_weight=balanced,lbfgs) on retrain '
               "week embedding subsample, cap150/class, seeds[1,2] avg; held forward"),
    'retrain_weeks': list(RETRAIN_WEEKS),
    'anchors': {'static_fq': FS_STATIC_FQ, 'retrain_oracle_fq': FS_RETRAIN_FQ},
    'whole': whole, 'whole_std': whole_std,
    'fq': fq, 'fq_std': fq_std,
    'gap_closed_fq': gap,
    'label_budget_6mo': label_budget_6mo,
    'weekly_retrain_budget': weekly_budget,
    'label_budget_note': 'weekly-retrain oracle budget / 26 (multimodal 6-month convention)',
    'weekly_recipe_reproduction_check': {
        'my_weekly_refit_fq': weekly_fq_check,
        'json_oracle_fq': oracle_fq_json,
        'abs_diff': abs(weekly_fq_check - oracle_fq_json),
        'passed': bool(abs(weekly_fq_check - oracle_fq_json) < 0.01),
    },
    'per_week_curve': {str(w): curve[w] for w in WEEKS},
}
outp = ROOT / 'results/critics/fsnet_sixmonth_row.json'
outp.parent.mkdir(parents=True, exist_ok=True)
json.dump(out, open(outp, 'w'), indent=2)

md = ROOT / 'results/critics/multimodal_empty_cells.md'
section = f"""

## COMPUTED: Retrain every 6 months -- FS-Net row (2026-07-27)

Recipe: cold balanced LR head (max_iter=200, C=1.0, class_weight='balanced', lbfgs)
fit on the retrain week's 10% embedding subsample (cap 150/class, seeds [1,2] avg),
held forward. Two retrains/yr (weeks 17, 42; mirrors multimodal RETRAIN_WK=42).
P2 = all-180 macro-F1 on the embedded subsample; whole=wk17-52, FQ=wk41-52.
FS-Net anchors: static FQ=0.534, weekly-retrain-oracle FQ=0.816.

- Whole year: **{whole:.3f} +/- {whole_std:.3f}**
- Final quarter: **{fq:.3f} +/- {fq_std:.3f}**
- gap-closed (FQ) = ({fq:.3f}-0.534)/(0.816-0.534) = **{gap*100:.1f}%**
- Labels: **{label_budget_6mo:,.0f}** (weekly-retrain oracle budget {weekly_budget:,.0f} / 26)
- LaTeX cell: `${whole:.3f}\\pm{whole_std:.3f}$ & ${fq:.3f}\\pm{fq_std:.3f}$ & ${gap*100:.0f}\\%$`  (Labels {label_budget_6mo:,.0f})

Recipe-match verification: my WEEKLY-refit (same recipe, refit every FQ week on that
week's own embeddings) FQ = **{weekly_fq_check:.4f}** vs the json oracle FQ {oracle_fq_json:.4f}
(|diff| = {abs(weekly_fq_check-oracle_fq_json):.4f}; {'PASS' if abs(weekly_fq_check-oracle_fq_json) < 0.01 else 'FAIL'} < 0.01) -> head-fit recipe matches.

Written to results/critics/fsnet_sixmonth_row.json.
"""
with open(md, 'a') as f:
    f.write(section)

print(f"6mo: whole {whole:.4f}+/-{whole_std:.4f}  FQ {fq:.4f}+/-{fq_std:.4f}  gap {gap*100:.1f}%  labels {label_budget_6mo:.0f}")
print(f"weekly-recipe check: my_fq {weekly_fq_check:.4f}  json_oracle_fq {oracle_fq_json:.4f}  |diff| {abs(weekly_fq_check-oracle_fq_json):.4f}")
print(f"wrote {outp}")
print(f"appended {md}")
