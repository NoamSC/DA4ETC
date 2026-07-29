#!/usr/bin/env python
"""B=1000 eval-bootstrap std for the weekly-retrain MULTIMODAL oracle.

Point estimate reproduces compute_oracle_corrected_repro.py EXACTLY: full
diagonal file (no subsample), macro-F1 over 180 classes (0 when no support),
mean over weeks. Whole-year = weeks 17-52, final-quarter = weeks 41-52.

Bootstrap = resample each week's eval flows WITH replacement. Done via a
multinomial over the week's confusion cells (true*N+pred), which is identical
in distribution to per-flow resampling but O(unique cells) not O(flows).
"""
import glob
import json
from pathlib import Path
import numpy as np

ROOT = Path('/home/anatbr/students/noamshakedc/da4etc')
DIAG = ROOT / 'results/inference_repro/weekly_retrain_diagonal'
OUT = ROOT / 'results/critics_repro/oracle_bootstrap_std.json'
N = 180
YEAR_WEEKS = list(range(17, 53))
FQ_WEEKS = list(range(41, 53))
B = 1000
RNG = np.random.default_rng(20260722)  # same seed convention as table5_error_bars


def load_cells(w):
    """Return (true_cell, pred_cell, counts) for the unique confusion cells."""
    d = np.load(DIAG / f'WEEK-2022-{w:02d}.npz')
    t = d['true_labels'].astype(np.int64)
    p = d['pred_labels'].astype(np.int64)
    cell = t * N + p
    ids = np.bincount(cell, minlength=N * N)
    nz = np.nonzero(ids)[0]
    counts = ids[nz].astype(np.float64)
    return (nz // N).astype(np.int64), (nz % N).astype(np.int64), counts


def macro_f1_from_counts(tc_true, tc_pred, weights):
    diag = tc_true == tc_pred
    tp = np.bincount(tc_true[diag], weights=weights[diag], minlength=N)[:N]
    pc = np.bincount(tc_pred, weights=weights, minlength=N)[:N]
    tct = np.bincount(tc_true, weights=weights, minlength=N)[:N]
    denom = pc + tct
    f1 = np.divide(2 * tp, denom, out=np.zeros(N), where=denom > 0)
    return float(np.mean(f1))


def main():
    weeks = [w for w in YEAR_WEEKS
             if (DIAG / f'WEEK-2022-{w:02d}.npz').exists()]
    cells = {w: load_cells(w) for w in weeks}
    n_of = {w: int(cells[w][2].sum()) for w in weeks}

    # point estimates (full file) -> must match 0.930 / 0.935
    point = {w: macro_f1_from_counts(*cells[w]) for w in weeks}
    whole_pt = float(np.mean([point[w] for w in weeks]))
    fq_pt = float(np.mean([point[w] for w in weeks if w in FQ_WEEKS]))

    whole_b = np.empty(B)
    fq_b = np.empty(B)
    for b in range(B):
        wk = {}
        for w in weeks:
            tt, pp, cnt = cells[w]
            p = cnt / cnt.sum()
            resamp = RNG.multinomial(n_of[w], p).astype(np.float64)
            wk[w] = macro_f1_from_counts(tt, pp, resamp)
        whole_b[b] = np.mean([wk[w] for w in weeks])
        fq_b[b] = np.mean([wk[w] for w in weeks if w in FQ_WEEKS])

    res = dict(
        B=B, weeks=weeks,
        whole=whole_pt, whole_std=float(whole_b.std(ddof=1)),
        fq=fq_pt, fq_std=float(fq_b.std(ddof=1)),
        method='eval-bootstrap over full diagonal confusion cells (== per-flow '
               'resample with replacement); matches compute_oracle_corrected_repro.py point est',
    )
    OUT.parent.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(OUT, 'w'), indent=2)
    print(f"whole-year  {whole_pt:.4f} ± {res['whole_std']:.4f}")
    print(f"final-qtr   {fq_pt:.4f} ± {res['fq_std']:.4f}")
    print(f"-> {OUT}")


if __name__ == '__main__':
    main()
