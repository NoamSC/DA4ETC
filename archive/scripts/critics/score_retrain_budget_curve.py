#!/usr/bin/env python
"""
SCORE + PLOT the RETRAIN-vs-LABEL-BUDGET scaling curve (retrain_budget_curve.py).
=================================================================================
Produces the common testbed-flow cost axis the "0.3% of the labels" critique says
is missing. For each per-app budget N, the diagonal from-scratch retrain (train on
week-w, eval week-w) is scored with the EXACT paper protocol (p2 = per-class F1
mean over 180, on the week-16 vanilla embedding subsample), then averaged over the
FQ subset weeks {41,44,47,50,52} -- byte-identical to score_ft_budget_sweep.py, so
the two curves (from-scratch retrain here; source-fine-tune there) overlay directly.

The N->full point is the paper's existing weekly-retrain oracle (subset 0.790).
We read off the N (and thus the testbed-flow budget) at which a from-scratch retrain
reaches MEDIC-narrow (subset ~0.710) and MEDIC-wide (~0.717).

OUT:
  results/critics/retrain_budget_curve.json
  figs/critics/retrain_budget_curve.png
RUN (CPU, cpu-killable NO gres):
  python scripts/critics/score_retrain_budget_curve.py --weeks 41,44,47,50,52
"""
import argparse, json, os
from pathlib import Path

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import numpy as np

ROOT = Path('/home/anatbr/students/noamshakedc/da4etc')
VAN_DIR = ROOT / 'results/inference_auditfix/week_16_vanilla_bs64'
CURVE_DIR = ROOT / 'results/critics/retrain_budget_curve'
MEDIC_JSON = ROOT / 'results/critics/medic_fullrlls_maintenance_w16.json'
N = 180
FQ_WEEKS = [41, 44, 47, 50, 52]

# Full-FQ (weeks 41-52) headline operating points, W16 source (Table III / master).
NARROW_FULLFQ, WIDE_FULLFQ, DEPLOYED_FULLFQ, ORACLE_FULLFQ = 0.718, 0.727, 0.573, 0.806
# Annual testbed-label costs on the common (ECH-honest) axis.
NARROW_LABELS_YR, WIDE_LABELS_YR = 27800, 46800
ONE_RETRAIN_SNI = 8_280_000     # one reference-week retrain (the paper's 0.3% denominator)


def p2(true, pred):
    f1 = np.zeros(N)
    for cc in range(N):
        tm, pm = true == cc, pred == cc
        tp = int(np.sum(tm & pm)); fp = int(np.sum(~tm & pm)); fn = int(np.sum(tm & ~pm))
        d = 2 * tp + fp + fn
        f1[cc] = 2 * tp / d if d > 0 else 0.0
    return float(np.mean(f1))


def score_week(npz_path, w):
    if not npz_path.exists():
        return None
    d = np.load(npz_path)
    true_full, pred_full = d['true_labels'], d['pred_labels']
    total_rows = int(d['total_train_rows']) if 'total_train_rows' in d.files else None
    vp = VAN_DIR / f'WEEK-2022-{w:02d}.npz'
    v = np.load(vp); sub = v['embedding_indices']; t_v = v['true_labels']
    aligned = (len(true_full) == len(t_v) and np.array_equal(true_full, t_v))
    if aligned:
        t, pr = true_full[sub], pred_full[sub]
    else:
        t, pr = true_full, pred_full
    return dict(macro_f1=p2(t, pr), aligned=bool(aligned),
                n_sub=int(len(t)), total_train_rows=total_rows)


def medic_subset_refs():
    """MEDIC-narrow/wide/deployed/oracle averaged over the SAME FQ_WEEKS subset."""
    if not MEDIC_JSON.exists():
        return {}
    d = json.load(open(MEDIC_JSON)); pw = d.get('per_week', {})
    sub = [str(w) for w in FQ_WEEKS]; out = {}
    for key, arm in (('medic', 'medic_narrow'), ('flat', 'medic_wide'),
                     ('deployed', 'deployed'), ('retrain', 'oracle')):
        if key in pw:
            vals = [pw[key][k] for k in sub if k in pw[key]]
            if len(vals) == len(sub):
                out[arm] = float(np.mean(vals))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--weeks', default='41,44,47,50,52')
    ap.add_argument('--budgets', default='100,250,500,1000,2000')
    ap.add_argument('--out_json', default='results/critics/retrain_budget_curve.json')
    ap.add_argument('--out_fig', default='figs/critics/retrain_budget_curve.png')
    a = ap.parse_args()
    weeks = [int(x) for x in a.weeks.split(',')]
    budgets = sorted(int(x) for x in a.budgets.split(','))

    per_budget = {}
    for Nb in budgets:
        wk = {}
        for w in weeks:
            r = score_week(CURVE_DIR / f'WEEK-{w:02d}_N{Nb}.npz', w)
            if r is not None:
                wk[w] = r
        have = sorted(wk.keys())
        fq = float(np.mean([wk[w]['macro_f1'] for w in have])) if have else float('nan')
        rows = [wk[w]['total_train_rows'] for w in have if wk[w]['total_train_rows']]
        mean_rows = int(np.mean(rows)) if rows else Nb * N
        per_budget[Nb] = dict(
            budget_per_app=Nb, fq_macro_f1=fq,
            mean_train_rows_per_event=mean_rows,
            weeks_have=have, complete=(len(have) == len(weeks)),
            per_week={str(w): wk[w] for w in have})
        st = 'COMPLETE' if per_budget[Nb]['complete'] else f'PARTIAL({len(have)}/{len(weeks)})'
        print(f'[N={Nb:5d}/app] FQ={fq:.4f}  rows/event~{mean_rows}  weeks={have}  {st}', flush=True)

    refs = medic_subset_refs()
    mn = refs.get('medic_narrow'); mw = refs.get('medic_wide')
    dep = refs.get('deployed'); orc = refs.get('oracle')

    # crossover: smallest N whose FQ >= MEDIC-narrow(subset); None if never
    cross_narrow = cross_wide = None
    for Nb in budgets:
        v = per_budget[Nb]['fq_macro_f1']
        if mn is not None and np.isfinite(v) and v >= mn and cross_narrow is None:
            cross_narrow = Nb
        if mw is not None and np.isfinite(v) and v >= mw and cross_wide is None:
            cross_wide = Nb

    out = dict(
        description='From-scratch retrain vs per-app label budget (diagonal '
                    'train-w/eval-w), the ECH-honest common testbed-flow axis for '
                    'the "0.3% of the labels" critique.',
        scoring='p2 (per-class F1 mean over 180) on week-16 vanilla subsample; '
                'FQ = mean over weeks 41/44/47/50/52 (matches score_ft_budget_sweep)',
        fq_weeks=FQ_WEEKS, seed_note='single seed (42); see caveats',
        refs_subset=dict(medic_narrow=mn, medic_wide=mw, deployed=dep, oracle=orc),
        refs_fullfq=dict(medic_narrow=NARROW_FULLFQ, medic_wide=WIDE_FULLFQ,
                         deployed=DEPLOYED_FULLFQ, oracle=ORACLE_FULLFQ),
        annual_label_cost=dict(medic_narrow=NARROW_LABELS_YR, medic_wide=WIDE_LABELS_YR,
                               one_reference_week_retrain=ONE_RETRAIN_SNI),
        crossover_narrow_Nperapp=cross_narrow, crossover_wide_Nperapp=cross_wide,
        per_budget={str(Nb): per_budget[Nb] for Nb in budgets})
    outp = ROOT / a.out_json
    outp.parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(outp, 'w'), indent=2)
    print(f'[json] -> {outp}', flush=True)

    # ---- figure: FQ vs testbed flows per retrain event (log x) -------------- #
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.8, 4.8))
    xs = [per_budget[Nb]['mean_train_rows_per_event'] for Nb in budgets
          if np.isfinite(per_budget[Nb]['fq_macro_f1'])]
    ys = [per_budget[Nb]['fq_macro_f1'] for Nb in budgets
          if np.isfinite(per_budget[Nb]['fq_macro_f1'])]
    labs = [Nb for Nb in budgets if np.isfinite(per_budget[Nb]['fq_macro_f1'])]
    ax.plot(xs, ys, '-o', color='#8e44ad', lw=2, ms=6, label='Retrain from scratch (per-app budget)')
    for x, y, Nb in zip(xs, ys, labs):
        ax.annotate(f'{Nb}/app\n{y:.3f}', (x, y), textcoords='offset points',
                    xytext=(6, -16), fontsize=7)
    if orc is not None:
        ax.axhline(orc, color='#95a5a6', ls='--', lw=1.4, label=f'Retrain full data (oracle) {orc:.3f}')
    if mw is not None:
        ax.axhline(mw, color='#16a085', ls='-', lw=1.4, label=f'MEDIC-wide (head-refit) {mw:.3f}')
    if mn is not None:
        ax.axhline(mn, color='#145a32', ls='-', lw=1.4, label=f'MEDIC-narrow (head-refit) {mn:.3f}')
    if dep is not None:
        ax.axhline(dep, color='#c0392b', ls=':', lw=1.4, label=f'Do nothing (frozen) {dep:.3f}')
    # MEDIC-narrow annual budget marker (per-retrain-event equivalents vary by cadence;
    # annotate the counter-argument's 90k point)
    ax.axvline(90000, color='#7f8c8d', ls='-.', lw=1, alpha=0.7)
    ax.annotate('180 apps x 500\n= 90k (critique)', (90000, ax.get_ylim()[0]),
                fontsize=7, color='#7f8c8d', ha='center', va='bottom')
    ax.set_xscale('log')
    ax.set_xlabel('Testbed flows per retrain event (log scale)')
    ax.set_ylabel('Final-quarter macro-$F_1$ (180 apps, weeks 41/44/47/50/52)')
    ax.set_title('How many testbed flows does a retrain need?\n'
                 'From-scratch retrain vs MEDIC head-refit (same protocol + weeks)')
    ax.grid(alpha=0.3, which='both'); ax.legend(fontsize=8, loc='lower right', framealpha=0.9)
    plt.tight_layout()
    figp = ROOT / a.out_fig; figp.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(figp, dpi=200); print(f'[fig] -> {figp}', flush=True)

    # ---- verdict ------------------------------------------------------------ #
    print('\n==== RETRAIN-from-scratch budget curve (FQ on {41,44,47,50,52}) ====')
    for Nb in budgets:
        pb = per_budget[Nb]
        print(f"  N={Nb:5d}/app (~{pb['mean_train_rows_per_event']} flows/event) -> "
              f"{pb['fq_macro_f1']:.4f}" + ('' if pb['complete'] else ' (PARTIAL)'))
    print(f"  refs(subset): narrow={mn} wide={mw} deployed={dep} oracle={orc}")
    print(f"  crossover: from-scratch reaches MEDIC-narrow at N>={cross_narrow}/app, "
          f"MEDIC-wide at N>={cross_wide}/app (None = never within swept range)")


if __name__ == '__main__':
    main()
