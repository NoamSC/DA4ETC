#!/usr/bin/env python
"""Cadence-retrain forward inference for tab:maint (Table III) NaN rows, NEW backbone.

The per-week retrain ORACLE models already exist on disk for every forward week:
    exps/repro/weekly_retrain/WEEK-2022-{w:02d}/weights/best_model.pth  (w=17..52)
A cadence policy just chooses WHICH of those to actually deploy and for how long:
each retrain week's model is held frozen and forward-evaluated on the weeks it
covers (until the next retrain). This script emits exactly the off-diagonal
(model_week -> eval_week) forward-inference npz files for a chosen cadence,
reusing the benchmark inference machinery (data_sample_frac=0.1, seed=42) from
run_retrain_curves.py. Diagonal weeks (model==eval) are symlinked/copied from the
already-computed weekly_retrain_diagonal to avoid recompute.

Cadences
--------
  monthly : retrain every --period weeks (default 4) starting at week 17;
            model_k covers [wk_k, wk_{k+1}).                 -> retrain_monthly/
  sixmo   : retrain at weeks 17 and 41 (two ~6-month retrains over 17..52);
            (the single-source w42_fwd already on disk is the classic Table III
            "retrain every 6 months" leg; this adds the full 17.. schedule).  -> retrain_6mo/
  mfwdd   : retrain whenever a population-level MFWDD drift statistic crosses a
            reference self-null threshold (mean+K*sigma over the pre-source weeks);
            model of the trigger week covers until the next trigger.          -> mfwdd_triggered/
            PROTOCOL NOTE: this trigger rule (global-mean MFWDD, self-null mean+2sigma)
            is a defensible choice, NOT a previously-frozen repo protocol; documented
            here and echoed into the output json so it can be audited/changed.

Output npz per eval week: results/inference_repro/<cadence_dir>/WEEK-2022-{ew:02d}.npz
    with true_labels, pred_labels, model_week  (same schema as run_retrain_curves).
Scoring (P2 macro-F1) is done downstream by the parent, same as sixmonth_rows().
GPU job (model inference).
"""
import sys as _sys
from pathlib import Path as _Path
_root = _Path(__file__).resolve().parents[2]
for _p in [_root, *sorted((_root / 'scripts').glob('*'))]:
    if _p.is_dir() and str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))

import argparse
import json
import shutil
from pathlib import Path

import numpy as np

from run_inference import run_vanilla
from temporal_generalization import load_model_from_checkpoint, create_week_loader
from train_per_week_cesnet import load_label_mapping

ROOT = Path('/home/anatbr/students/noamshakedc/da4etc')
DATASET_ROOT = Path('/home/anatbr/dataset/CESNET-TLS-Year22_v2')
EXP = ROOT / 'exps/repro/weekly_retrain'
DIAG = ROOT / 'results/inference_repro/weekly_retrain_diagonal'
WEEKS = list(range(17, 53))


def monthly_schedule(period):
    return list(range(17, 53, period))


def sixmo_schedule():
    return [17, 41]


def mfwdd_schedule(cache, ksig):
    """Trigger weeks from a global MFWDD self-null threshold."""
    z = np.load(cache, allow_pickle=True)
    wn = z['week_nums']; S = z['S_mfwdd']; Nt = z['Ntrue']
    pres = Nt >= 30
    gw = {}
    for i, w in enumerate(wn):
        row = S[i][pres[i]]
        row = row[np.isfinite(row)]
        gw[int(w)] = float(np.nanmean(row)) if len(row) else np.nan
    # self-null over pre-source clean weeks 1..15 excluding the wk10 artifact
    null = np.array([gw[w] for w in range(1, 16) if w != 10 and w in gw and np.isfinite(gw[w])])
    thr = float(null.mean() + ksig * null.std(ddof=1))
    trig = [17]  # always retrain at deployment onset
    for w in WEEKS:
        if w > 17 and np.isfinite(gw.get(w, np.nan)) and gw[w] > thr:
            trig.append(w)
    return sorted(set(trig)), thr, {str(w): gw.get(w) for w in WEEKS}


def build_pairs(schedule):
    """schedule -> [(model_week, eval_week)]: each retrain covers until the next."""
    sched = sorted(schedule)
    pairs = []
    for i, mw in enumerate(sched):
        hi = sched[i + 1] if i + 1 < len(sched) else 53
        for ew in range(mw, hi):
            if ew in WEEKS:
                pairs.append((mw, ew))
    return pairs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cadence', required=True, choices=['monthly', 'sixmo', 'mfwdd'])
    ap.add_argument('--period', type=int, default=4, help='monthly cadence period (weeks)')
    ap.add_argument('--ksig', type=float, default=2.0, help='mfwdd self-null sigma multiplier')
    ap.add_argument('--cache', default=str(ROOT / 'figs_repro/isolation_scores_cache.npz'))
    ap.add_argument('--out_root', default=str(ROOT / 'results/inference_repro'))
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--batch_size', type=int, default=64)
    ap.add_argument('--num-shards', type=int, default=1)
    ap.add_argument('--shard-id', type=int, default=0)
    args = ap.parse_args()

    if args.cadence == 'monthly':
        sched = monthly_schedule(args.period); mfwdd_meta = None
        out_dir = Path(args.out_root) / 'retrain_monthly'
    elif args.cadence == 'sixmo':
        sched = sixmo_schedule(); mfwdd_meta = None
        out_dir = Path(args.out_root) / 'retrain_6mo'
    else:
        sched, thr, gw = mfwdd_schedule(args.cache, args.ksig)
        mfwdd_meta = dict(threshold=thr, ksig=args.ksig, global_mfwdd=gw)
        out_dir = Path(args.out_root) / 'mfwdd_triggered'

    out_dir.mkdir(parents=True, exist_ok=True)
    pairs = build_pairs(sched)
    print(f"[cadence={args.cadence}] schedule={sched}", flush=True)
    print(f"[cadence={args.cadence}] {len(pairs)} (model,eval) pairs -> {out_dir}", flush=True)

    # write schedule metadata once (shard 0)
    if args.shard_id == 0:
        meta = dict(cadence=args.cadence, schedule=sched, pairs=pairs,
                    backbone='clipmask+cosine (new)', mfwdd=mfwdd_meta)
        json.dump(meta, open(out_dir / '_schedule.json', 'w'), indent=2)

    label_mapping, num_classes = load_label_mapping(DATASET_ROOT)
    my_pairs = pairs[args.shard_id::args.num_shards]
    model_cache = {}
    for mw, ew in my_pairs:
        out = out_dir / f'WEEK-2022-{ew:02d}.npz'
        if out.exists():
            print(f"  m{mw:02d}->w{ew:02d}: exists, skipping", flush=True)
            continue
        # diagonal week: reuse the already-computed weekly_retrain_diagonal npz
        if mw == ew:
            src = DIAG / f'WEEK-2022-{ew:02d}.npz'
            if src.exists():
                shutil.copyfile(src, out)
                print(f"  m{mw:02d}->w{ew:02d}: copied diagonal from {src}", flush=True)
                continue
        mdir = EXP / f'WEEK-2022-{mw:02d}'
        ckpt = mdir / 'weights' / 'best_model.pth'
        if not ckpt.exists() or ckpt.stat().st_size == 0:
            print(f"  m{mw:02d}->w{ew:02d}: MISSING CKPT {ckpt}, skipping", flush=True)
            continue
        if mw not in model_cache:
            model_cache.clear()
            model_cache[mw] = load_model_from_checkpoint(
                ckpt, mdir / 'config.json', num_classes, args.device)
        model = model_cache[mw]
        loader = create_week_loader(DATASET_ROOT / f'WEEK-2022-{ew:02d}', label_mapping,
                                    batch_size=args.batch_size, num_workers=0,
                                    data_sample_frac=0.1, seed=42, use_multimodal=True)
        if loader is None:
            print(f"  m{mw:02d}->w{ew:02d}: no data, skipping", flush=True)
            continue
        true_labels, pred_labels, _, _ = run_vanilla(model, loader, args.device)
        tmp = out.with_name(out.name + '.tmp')
        with open(tmp, 'wb') as fh:
            np.savez_compressed(fh, true_labels=true_labels,
                                pred_labels=pred_labels, model_week=mw)
        tmp.replace(out)
        acc = float((true_labels == pred_labels).mean())
        print(f"  m{mw:02d}->w{ew:02d}: n={len(true_labels)} acc={acc:.4f} -> {out}", flush=True)
    print("Done.", flush=True)


if __name__ == '__main__':
    main()
