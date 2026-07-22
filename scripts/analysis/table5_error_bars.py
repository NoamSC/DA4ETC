#!/usr/bin/env python
"""Error bars for Table V (tab:maint, "A year of maintenance").

Two independent uncertainties, per the hybrid design:

  eval-bootstrap std  (ALL rows): hold every trained model frozen, resample the
      per-week EVALUATION flows with replacement B times, recompute whole-year
      and final-quarter macro-F1 each time, report the std of the B replicates.
      Measures evaluation-sampling uncertainty of each fixed model. Done PER ROW
      on that row's own eval set (the buy-methods hold out purchased flows, so a
      single shared flow index set across rows is not well defined).

  seed std  (MEDIC-narrow + MEDIC-wide only): std over the 5 repair/buy seeds
      {1,2,3,4,42} of the full-RLLS pipeline (medic + flat arms reseed the K-shot
      / random buy). deployed + retrain are seed-invariant (frozen eval), so no
      seed std. Read straight from results/critics/medic_fullrlls_maintenance_w16_seed*.json.

Point estimates are the canonical seed-42 numbers already in Table V.

Row -> data source
  Untouched / Retrain weekly            frozen P2 npz (via fullrlls seed42 arms 'deployed'/'retrain' == same npz)
  MEDIC-narrow  (medic arm)             per-flow preds  table5_preds_w16_seed42.npz  (medic_*)
  MEDIC-wide    (flat arm)              per-flow preds  table5_preds_w16_seed42.npz  (flat_*)
  Retrain every 6 months                frozen P2, sixmonth() composition of frozen+diagonal+fwd npz
  CoTTA / DANN / Self-training / DroidEvolver++ / UniAlign   frozen P2 npz dirs

Output: results/critics/table5_error_bars.json  (+ printed table)
"""
import glob
import json
from pathlib import Path

import numpy as np

ROOT = Path('/home/anatbr/students/noamshakedc/da4etc')
VAN = ROOT / 'results/inference_auditfix/week_16_vanilla_bs64'
N = 180
WEEKS = list(range(17, 53))
FQ = [w for w in WEEKS if w >= 41]
RETRAIN_WK = 42
B = 1000
RNG = np.random.default_rng(20260722)   # fixed: Date.now-free, reproducible


# --------------------------------------------------------------------------- #
# macro-F1 over all 180 classes from a (true,pred) flow vector.
# --------------------------------------------------------------------------- #
def macro_f1(true, pred):
    # f1_c = 2*tp_c / (pred_count_c + true_count_c); 0 when denom 0.
    # (2tp+fp+fn = pc+tc, so this is identical to the per-class loop.)
    tp = np.bincount(true[true == pred], minlength=N)[:N]
    pc = np.bincount(pred, minlength=N)[:N]
    tc = np.bincount(true, minlength=N)[:N]
    denom = pc + tc
    f1 = np.divide(2 * tp, denom, out=np.zeros(N, float), where=denom > 0)
    return float(np.mean(f1))


# --------------------------------------------------------------------------- #
# Per-week (true,pred) flow vectors for the frozen-npz rows. Verbatim alignment
# of fig_maintenance_p2.curve_dir (subsample + own-holdout).
# --------------------------------------------------------------------------- #
def sub_info(w):
    v = np.load(VAN / f'WEEK-2022-{w:02d}.npz')
    return v['true_labels'], v['embedding_indices']


def rows_dir(dirname, holdout_key=None, weeks=WEEKS):
    """Return {week: (true, pred)} flow vectors on the eval set of that method."""
    out = {}
    for w in weeks:
        p = ROOT / dirname / f'WEEK-2022-{w:02d}.npz'
        if not p.exists():
            continue
        d = np.load(p)
        t_v, sub = sub_info(w)
        t, pr = d['true_labels'], d['pred_labels']
        keep = None
        if holdout_key and holdout_key in d.files:
            keep = ~d[holdout_key].astype(bool)
        if len(t) == len(t_v) and np.array_equal(t, t_v):
            t, pr = t[sub], pr[sub]
            if keep is not None:
                keep = keep[sub] if len(keep) == len(t_v) else keep
                t, pr = t[keep], pr[keep]
        elif len(t) == len(sub):
            if keep is not None:
                t, pr = t[keep], pr[keep]
        # else: unaligned -> full-file (kept as-is), matches p2 fallback
        out[w] = (np.asarray(t), np.asarray(pr))
    return out


def sixmonth_rows(froz_rows):
    """6-month retrain: <42 frozen, ==42 weekly-diagonal, >42 fwd-from-42."""
    diag = rows_dir('results/inference/weekly_retrain_diagonal')
    fwd = rows_dir('results/inference/retrain_w42_fwd')
    out = {}
    for w in WEEKS:
        if w < RETRAIN_WK:
            out[w] = froz_rows.get(w)
        elif w == RETRAIN_WK:
            out[w] = diag.get(w)
        else:
            out[w] = fwd.get(w)
    return {w: v for w, v in out.items() if v is not None}


def medic_flat_rows(npz_path):
    """Per-flow preds dumped by medic_fullrlls_maintenance.py --dump_preds."""
    z = np.load(npz_path)
    out = {'medic': {}, 'flat': {}}
    for w in WEEKS:
        for arm in ('medic', 'flat'):
            tk, pk = f'{arm}_true_{w}', f'{arm}_pred_{w}'
            if tk in z.files:
                out[arm][w] = (z[tk].astype(int), z[pk].astype(int))
    return out['medic'], out['flat']


# --------------------------------------------------------------------------- #
# bootstrap: resample each week's flows with replacement, recompute whole & FQ.
# --------------------------------------------------------------------------- #
def bootstrap(rows):
    weeks = sorted(rows)
    fqw = [w for w in weeks if w >= 41]
    point_w = float(np.mean([macro_f1(*rows[w]) for w in weeks]))
    point_fq = float(np.mean([macro_f1(*rows[w]) for w in fqw])) if fqw else np.nan
    whole_b, fq_b = np.empty(B), np.empty(B)
    per_week_cache = {w: rows[w] for w in weeks}
    for b in range(B):
        wk_f1 = {}
        for w in weeks:
            t, pr = per_week_cache[w]
            n = len(t)
            idx = RNG.integers(0, n, n)
            wk_f1[w] = macro_f1(t[idx], pr[idx])
        whole_b[b] = np.mean([wk_f1[w] for w in weeks])
        fq_b[b] = np.mean([wk_f1[w] for w in fqw]) if fqw else np.nan
    return dict(whole=point_w, whole_std=float(whole_b.std(ddof=1)),
                fq=point_fq, fq_std=float(fq_b.std(ddof=1)))


# --------------------------------------------------------------------------- #
def seed_std():
    """seed std for medic (narrow) + flat (wide) from the 5 seed JSONs."""
    acc = {'medic': {'whole': [], 'fq': []}, 'flat': {'whole': [], 'fq': []}}
    for s in (1, 2, 3, 4, 42):
        d = json.load(open(ROOT / f'results/critics/medic_fullrlls_maintenance_w16_seed{s}.json'))
        for arm in acc:
            acc[arm]['whole'].append(d['summary'][arm]['whole'])
            acc[arm]['fq'].append(d['summary'][arm]['final_quarter'])
    out = {}
    for arm in acc:
        w = np.array(acc[arm]['whole']); f = np.array(acc[arm]['fq'])
        out[arm] = dict(whole_seed_std=float(w.std(ddof=1)),
                        fq_seed_std=float(f.std(ddof=1)),
                        whole_seed_mean=float(w.mean()), fq_seed_mean=float(f.mean()))
    return out


def main():
    froz = rows_dir('results/inference_auditfix/week_16_vanilla_bs64')
    results = {}

    # frozen-npz rows
    npz_rows = {
        'Untouched model': froz,
        'CoTTA': rows_dir('results/inference_auditfix/week_16_cotta_bs256'),
        'DANN': rows_dir('results/inference/dann_fwd_w16_diagonal'),
        'Self-training': rows_dir('results/inference/baseline_netttt_st_w16'),
        'DroidEvolver++': rows_dir('results/inference/baseline_droidevolver_w16'),
        'UniAlign': rows_dir('results/inference/baseline_unialign_w16'),
        'Retrain every 6 months': sixmonth_rows(froz),
        'Retrain weekly': rows_dir('results/inference/weekly_retrain_diagonal'),
    }
    for name, rows in npz_rows.items():
        if len(rows) >= 30:
            results[name] = bootstrap(rows)
            print(f"[boot] {name:26s} whole {results[name]['whole']:.4f}±{results[name]['whole_std']:.4f}  "
                  f"FQ {results[name]['fq']:.4f}±{results[name]['fq_std']:.4f}", flush=True)
        else:
            print(f"[skip] {name}: only {len(rows)} weeks", flush=True)

    # medic + flat (per-flow preds from the seed-42 dump)
    pred_npz = ROOT / 'results/critics/table5_preds_w16_seed42.npz'
    if pred_npz.exists():
        medic, flat = medic_flat_rows(pred_npz)
        for name, rows in (('MEDIC-narrow (ours)', medic), ('MEDIC-wide (ours)', flat)):
            results[name] = bootstrap(rows)
            print(f"[boot] {name:26s} whole {results[name]['whole']:.4f}±{results[name]['whole_std']:.4f}  "
                  f"FQ {results[name]['fq']:.4f}±{results[name]['fq_std']:.4f}", flush=True)
    else:
        print(f"[wait] {pred_npz} not present yet — rerun after job 676416 finishes", flush=True)

    ss = seed_std()
    results['_seed_std'] = {'MEDIC-narrow (ours)': ss['medic'], 'MEDIC-wide (ours)': ss['flat']}

    out = ROOT / 'results/critics/table5_error_bars.json'
    json.dump({'B': B, 'eval_bootstrap': {k: v for k, v in results.items() if not k.startswith('_')},
               'seed_std': results['_seed_std'],
               'note': 'eval_bootstrap = per-row flow resampling (B=%d); seed_std = 5 seeds {1,2,3,4,42} of the full-RLLS medic/flat arms' % B},
              open(out, 'w'), indent=2)
    print(f"\n[json] -> {out}")


if __name__ == '__main__':
    main()
