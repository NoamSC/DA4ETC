#!/usr/bin/env python
"""Score the Proteus FS-Net maintenance row for Table III.

P2 protocol EXACTLY as scripts/analysis/fsnet_table3_baselines.py: all-180 macro-F1
on the 10% embedded subsample (rows given by embedding_indices), true_labels vs
pred_labels. Whole-year = mean weeks 17-52; final-quarter = mean weeks 41-52.
B=1000 per-week-resample eval bootstrap std on both. Gap-closed anchored on
FS-Net's OWN static/retrain-oracle FQ (static_fq=0.534, oracle_fq=0.816).

Writes results/critics_repro/proteus_fsnet_row.json.
"""
import json
from pathlib import Path
import numpy as np
from sklearn.metrics import f1_score

ROOT = Path('/home/anatbr/students/noamshakedc/da4etc')
DIRNAME = 'proteus_fsnet_w16'
N = 180
WEEKS = list(range(17, 53))
FQ = [w for w in WEEKS if w >= 41]

STATIC_FQ, STATIC_WHOLE = 0.534, 0.645
ORACLE_FQ, ORACLE_WHOLE = 0.816, 0.845
GAP = ORACLE_FQ - STATIC_FQ


def src_eidx(w):
    z = np.load(ROOT / 'results/inference/fsnet_source16' / f'WEEK-2022-{w:02d}.npz')
    return z['embedding_indices'], z['true_labels']


def week_f1(dirname, w):
    p = ROOT / 'results/inference' / dirname / f'WEEK-2022-{w:02d}.npz'
    if not p.exists():
        return None
    z = np.load(p)
    t, pr = z['true_labels'], z['pred_labels']
    seidx, strue = src_eidx(w)
    if len(t) == len(strue) and np.array_equal(t, strue):
        eidx = z['embedding_indices'] if 'embedding_indices' in z.files else seidx
        ts, ps = t[eidx], pr[eidx]
    elif len(t) == len(seidx) and np.array_equal(t, strue[seidx]):
        ts, ps = t, pr
    else:
        raise ValueError(f'{dirname} wk{w}: rows unaligned (n={len(t)})')
    return float(f1_score(ts, ps, labels=list(range(N)), average='macro', zero_division=0))


def summarize(dirname):
    per = {w: week_f1(dirname, w) for w in WEEKS}
    present = {w: v for w, v in per.items() if v is not None}
    if not present:
        return None
    whole_ws = [w for w in WEEKS if w in present]
    fq_ws = [w for w in FQ if w in present]
    whole = float(np.mean([present[w] for w in whole_ws]))
    fq = float(np.mean([present[w] for w in fq_ws])) if fq_ws else float('nan')
    rng = np.random.default_rng(0)
    wv = np.array([present[w] for w in whole_ws]); fv = np.array([present[w] for w in fq_ws])
    wb = np.array([np.mean(rng.choice(wv, len(wv), replace=True)) for _ in range(1000)])
    fb = np.array([np.mean(rng.choice(fv, len(fv), replace=True)) for _ in range(1000)]) if len(fv) else np.array([np.nan])
    return dict(per_week={str(w): present[w] for w in whole_ws},
                whole=whole, whole_std=float(wb.std()),
                fq=fq, fq_std=float(fb.std()),
                n_whole=len(whole_ws), n_fq=len(fq_ws),
                missing_whole=[w for w in WEEKS if w not in present],
                missing_fq=[w for w in FQ if w not in present],
                gap_closed=float((fq - STATIC_FQ) / GAP))


def main():
    s = summarize(DIRNAME)
    out = {'method': 'Proteus', 'dir': DIRNAME,
           'anchors': dict(static_fq=STATIC_FQ, static_whole=STATIC_WHOLE,
                           oracle_fq=ORACLE_FQ, oracle_whole=ORACLE_WHOLE, gap=GAP)}
    if s is None:
        out['status'] = 'PENDING'
        print("Proteus FS-Net: PENDING (0 npz)")
    else:
        out.update(status='OK' if s['n_whole'] == len(WEEKS) else 'PARTIAL', **s)
        print(f"Proteus  {out['status']}  {s['n_whole']}/{len(WEEKS)}  "
              f"whole={s['whole']:.3f}+-{s['whole_std']:.3f}  "
              f"FQ={s['fq']:.3f}+-{s['fq_std']:.3f}  gap={100*s['gap_closed']:+.1f}%"
              + (f"  miss_fq{s['missing_fq']}" if s['missing_fq'] else ""))
    outdir = ROOT / 'results/critics_repro'
    outdir.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(outdir / 'proteus_fsnet_row.json', 'w'), indent=2)
    print(f"wrote {outdir / 'proteus_fsnet_row.json'}")


if __name__ == '__main__':
    main()
