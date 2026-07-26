#!/usr/bin/env python
"""
SCORE + PLOT the label-BUDGET SWEEP of the class-balanced full-net fine-tune (FT).
===================================================================================

For each budget B in {137,300,550,900}, compute the FINAL-QUARTER (FQ) all-180
macro-F1 of the honest UNIFORM arm (raw argmax of the balanced fine-tuned model =
no prior knowledge, no leak) on a REPRESENTATIVE FQ subset of weeks {41,44,47,50,52}.

Sources:
  B=137,300,550 -> results/critics/budget_ft_sweep/B<B>/WEEK-2022-<w>.npz  (this sweep)
  B=900         -> results/critics/budget_matched_finetune_bal/WEEK-2022-<w>.npz
                   (the honest balanced run reused as the top point)

Scoring is byte-identical to medic_fullrlls_maintenance.p2 / frozen_curve and
score_budget_ft_priors: p2 (per-class F1 mean over 180) on the week-16 vanilla
subsample (results/inference_auditfix/week_16_vanilla_bs64 embedding_indices),
UNIFORM arm = raw pred_labels argmax.

Overlays the MEDIC operating points (FQ macro-F1, W16 source):
  MEDIC-narrow ~137 labels/wk -> 0.718
  MEDIC-wide   ~900 labels/wk -> 0.729
  deployed (frozen)           -> 0.573
  oracle (retrain weekly)     -> 0.806

OUT:
  results/critics/ft_budget_sweep.json          (per-budget FQ + matched weeks + buy-count verify)
  figs/critics/ft_budget_sweep_vs_medic.png     (cost-quality curve)

RUN (CPU-only, slurm cpu-killable NO gres):
  python scripts/critics/score_ft_budget_sweep.py
"""
import argparse
import json
import os
import sys
from pathlib import Path

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
           'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_v, '1')

import numpy as np

ROOT = Path('/home/anatbr/students/noamshakedc/da4etc')
VAN_DIR = ROOT / 'results/inference_auditfix/week_16_vanilla_bs64'
SWEEP_DIR = ROOT / 'results/critics/budget_ft_sweep'
BAL900_DIR = ROOT / 'results/critics/budget_matched_finetune_bal'
N = 180
FQ_WEEKS = [41, 44, 47, 50, 52]

# MEDIC / reference operating points (FULL final-quarter all-180 macro-F1, W16
# source; the headline numbers the task specifies).
MEDIC_NARROW = (137, 0.718)
MEDIC_WIDE = (900, 0.729)
DEPLOYED = 0.573
ORACLE = 0.806

# Canonical MEDIC per-week json (for the SAME-SUBSET fair overlay). The FT points
# are averaged over the 5 FQ subset weeks, so for an apples-to-apples reference we
# also average MEDIC / deployed / oracle over the SAME 5 weeks.
MEDIC_JSON = ROOT / 'results/critics/medic_fullrlls_maintenance_w16.json'


def medic_subset_refs():
    """Return dict of MEDIC-narrow(medic)/wide(flat)/deployed/oracle(retrain)
    averaged over the FQ_WEEKS subset, from the canonical maintenance json. Falls
    back to {} if the json is absent."""
    if not MEDIC_JSON.exists():
        return {}
    d = json.load(open(MEDIC_JSON))
    pw = d.get('per_week', {})
    sub = [str(w) for w in FQ_WEEKS]
    out = {}
    for key, arm in (('medic', 'medic_narrow'), ('flat', 'medic_wide'),
                     ('deployed', 'deployed'), ('retrain', 'oracle')):
        if key in pw:
            vals = [pw[key][k] for k in sub if k in pw[key]]
            if len(vals) == len(sub):
                out[arm] = float(np.mean(vals))
    return out


def p2(true, pred):
    """Per-class F1 mean over 180 classes (absent app -> 0)."""
    f1 = np.zeros(N)
    for cc in range(N):
        tm, pm = true == cc, pred == cc
        tp = int(np.sum(tm & pm)); fp = int(np.sum(~tm & pm)); fn = int(np.sum(tm & ~pm))
        d = 2 * tp + fp + fn
        f1[cc] = 2 * tp / d if d > 0 else 0.0
    return float(np.mean(f1))


def score_week_uniform(npz_path, w):
    """UNIFORM arm = raw pred_labels argmax, scored on the vanilla subsample."""
    if not npz_path.exists():
        return None
    d = np.load(npz_path)
    true_full = d['true_labels']
    pred_full = d['pred_labels']
    sm = d['softmax'] if 'softmax' in d.files else None

    vp = VAN_DIR / f'WEEK-2022-{w:02d}.npz'
    v = np.load(vp); sub = v['embedding_indices']; t_v = v['true_labels']
    aligned = (len(true_full) == len(t_v) and np.array_equal(true_full, t_v))
    if aligned:
        t, pr = true_full[sub], pred_full[sub]
    else:
        t, pr = true_full, pred_full

    # softmax sanity (sums-to-1) on a few rows, if present
    sm_ok = None
    if sm is not None:
        smf = sm[:64].astype(np.float64)
        s = smf.sum(axis=1)
        sm_ok = bool(np.all(np.abs(s - 1.0) < 5e-2))
        # verify raw argmax == pred_labels (UNIFORM arm consistency)
        argmax_matches = bool(np.array_equal(np.argmax(sm.astype(np.float64), 1),
                                             pred_full))
    else:
        argmax_matches = None
    return dict(macro_f1=p2(t, pr), aligned=bool(aligned),
                n_sub=int(len(t)), softmax_sums_to_1=sm_ok,
                argmax_eq_pred=argmax_matches)


def dir_for_budget(B):
    if B == 900:
        return BAL900_DIR
    return SWEEP_DIR / f'B{B}'


def parse_buy_verify_from_logs(B):
    """Best-effort: scan slurm logs for the [buy-verify] line for this budget to
    record the verified per-week buy count. Returns dict week->count or {}."""
    import glob, re
    out = {}
    if B == 900:
        pats = ['logs/*budget_ft_bal_*.out']
    else:
        pats = [f'logs/*budget_ft_sweep_B{B}_*.out']
    for pat in pats:
        for lf in glob.glob(str(ROOT / pat)):
            try:
                txt = Path(lf).read_text(errors='ignore')
            except Exception:
                continue
            for m in re.finditer(r"budget B=(\d+); per-week buys=\{([^}]*)\}", txt):
                bb = int(m.group(1))
                if bb != B:
                    continue
                body = m.group(2)
                for mm in re.finditer(r"(\d+):\s*(\d+)", body):
                    out[int(mm.group(1))] = int(mm.group(2))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--budgets', default='137,300,550,900,1800,3600,7200')
    ap.add_argument('--out_json', default='results/critics/ft_budget_sweep.json')
    ap.add_argument('--out_fig', default='figs/critics/ft_budget_sweep_vs_medic.png')
    a = ap.parse_args()
    budgets = [int(x) for x in a.budgets.split(',')]

    per_budget = {}
    for B in budgets:
        d = dir_for_budget(B)
        wk = {}
        for w in FQ_WEEKS:
            r = score_week_uniform(d / f'WEEK-2022-{w:02d}.npz', w)
            if r is not None:
                wk[w] = r
        buyv = parse_buy_verify_from_logs(B)
        have = sorted(wk.keys())
        fq = (float(np.mean([wk[w]['macro_f1'] for w in have]))
              if have else float('nan'))
        per_budget[B] = dict(
            budget=B, dir=str(d),
            fq_weeks_have=have, fq_weeks_target=FQ_WEEKS,
            complete=(len(have) == len(FQ_WEEKS)),
            fq_macro_f1=fq,
            per_week={str(w): wk[w] for w in have},
            buy_verify_per_week=buyv,
            buy_verify_ok=(all(c == B for c in buyv.values()) if buyv else None))
        status = 'COMPLETE' if per_budget[B]['complete'] else f'PARTIAL({len(have)}/{len(FQ_WEEKS)})'
        print(f'[B={B:4d}] FQ macro-F1={fq:.4f}  weeks={have}  {status}  '
              f'buy_verify={buyv or "n/a"}', flush=True)

    subset_refs = medic_subset_refs()   # MEDIC/deployed/oracle over the SAME 5 weeks

    out = dict(
        description='Label-budget sweep of the class-balanced full-net fine-tune '
                    '(honest UNIFORM arm = raw argmax, no prior leak). FQ subset.',
        arm='UNIFORM (raw argmax of balanced FT model)',
        fq_weeks=FQ_WEEKS,
        scoring='p2 (per-class F1 mean over 180) on week-16 vanilla subsample',
        note=('FT points and *_subset refs are averaged over the SAME 5 FQ weeks '
              '{41,44,47,50,52}; the *_fullfq refs are the headline full-FQ (17-52) '
              'MEDIC operating points the task specifies.'),
        medic_narrow=dict(labels_per_week=MEDIC_NARROW[0], fullfq_macro_f1=MEDIC_NARROW[1],
                          subset_macro_f1=subset_refs.get('medic_narrow')),
        medic_wide=dict(labels_per_week=MEDIC_WIDE[0], fullfq_macro_f1=MEDIC_WIDE[1],
                        subset_macro_f1=subset_refs.get('medic_wide')),
        deployed=dict(fullfq_macro_f1=DEPLOYED, subset_macro_f1=subset_refs.get('deployed')),
        oracle=dict(fullfq_macro_f1=ORACLE, subset_macro_f1=subset_refs.get('oracle')),
        per_budget={str(B): per_budget[B] for B in budgets})

    outp = ROOT / a.out_json
    outp.parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(outp, 'w'), indent=2)
    print(f'[json] -> {outp}', flush=True)

    # ---- cost-quality figure ------------------------------------------------ #
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    # FT curve (only budgets with a real number)
    xs = [B for B in budgets if np.isfinite(per_budget[B]['fq_macro_f1'])]
    ys = [per_budget[B]['fq_macro_f1'] for B in xs]
    complete = [per_budget[B]['complete'] for B in xs]
    ax.plot(xs, ys, '-o', color='#8e44ad', lw=2, ms=6,
            label='Full-net FT (balanced, ours-budget)')
    for x, y, c in zip(xs, ys, complete):
        ax.annotate(f'{y:.3f}' + ('' if c else '*'), (x, y),
                    textcoords='offset points', xytext=(6, -12), fontsize=8)
    # MEDIC operating points — use the SAME-SUBSET averages for a fair overlay
    # (fall back to the full-FQ headline if the canonical json is missing).
    mn = subset_refs.get('medic_narrow', MEDIC_NARROW[1])
    mw = subset_refs.get('medic_wide', MEDIC_WIDE[1])
    dep = subset_refs.get('deployed', DEPLOYED)
    orc = subset_refs.get('oracle', ORACLE)
    ax.scatter([MEDIC_NARROW[0]], [mn], color='#145a32', s=80, zorder=5, marker='D',
               label=f'MEDIC-narrow (head-refit) {mn:.3f}')
    ax.scatter([MEDIC_WIDE[0]], [mw], color='#16a085', s=80, zorder=5, marker='s',
               label=f'MEDIC-wide (head-refit) {mw:.3f}')
    ax.axhline(dep, color='#c0392b', ls=':', lw=1.4,
               label=f'Do nothing (frozen) {dep:.3f}')
    ax.axhline(orc, color='#95a5a6', ls='--', lw=1.4,
               label=f'Retrain weekly (oracle) {orc:.3f}')
    ax.set_xscale('log')
    ax.set_xlabel('Labels per week (budget, log scale)')
    ax.set_ylabel('Final-quarter macro-$F_1$ (180 apps, weeks 41/44/47/50/52)')
    ax.set_title('Cost-quality: full-net fine-tune vs MEDIC head-refit\n'
                 '(same label budget + same 5 FQ weeks, honest leak-free training)')
    ax.grid(alpha=0.3, which='both')
    ax.legend(fontsize=8, loc='lower right', framealpha=0.9)
    plt.tight_layout()
    figp = ROOT / a.out_fig
    figp.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(figp, dpi=200)
    print(f'[fig] -> {figp}', flush=True)

    # ---- verdict line ------------------------------------------------------- #
    mn_sub = subset_refs.get('medic_narrow', MEDIC_NARROW[1])
    print('\n==== FT budget sweep (UNIFORM arm) FQ macro-F1 on {41,44,47,50,52} ====')
    for B in budgets:
        v = per_budget[B]['fq_macro_f1']
        tag = '' if per_budget[B]['complete'] else f" (PARTIAL {len(per_budget[B]['fq_weeks_have'])}/5)"
        print(f"  B={B:4d} labels/wk -> {v:.4f}{tag}")
    print(f"  MEDIC-narrow(137) subset={mn_sub:.4f} fullFQ=0.718 | "
          f"MEDIC-wide(900) subset={subset_refs.get('medic_wide', MEDIC_WIDE[1]):.4f} fullFQ=0.729")
    if 137 in per_budget and np.isfinite(per_budget[137]['fq_macro_f1']):
        gap = per_budget[137]['fq_macro_f1'] - mn_sub
        print(f'\n[VERDICT] FT@137 FQ={per_budget[137]["fq_macro_f1"]:.4f} vs '
              f'MEDIC-narrow(subset) {mn_sub:.4f} -> gap {gap:+.4f} '
              f'({"BELOW" if gap < 0 else "AT/ABOVE"} MEDIC-narrow at the same budget)',
              flush=True)


if __name__ == '__main__':
    main()
