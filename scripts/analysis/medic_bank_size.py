#!/usr/bin/env python
"""N40: MEDIC bank-size ablation -- how many training-week (source) flows per app the repair bank keeps.

Paper protocol (NUMBERS R1) with ONLY the source part of the bank changed; recordings, seeds, eval rows, prior and anchors
are those of R1 (lab_labels_grid.bank_spec; src_cap in the point id). Caps: 0 / 50 / 150 (R1) / 'all' = standard week-16 rows
(35,416; <= 150 rows for 125 of 179 apps), d500 / dall = drawn from the dense week-16 rows (354,166 = the 10% week sample).
  TLS K=5 S=1 full fine-tune (ft_ep16, R1 54%)   : lab_labels_nettrain.py, task file nettasks_bank_size_k5.json; 150 rerun
                                                   as a control in two week chunks (ft_ep16_w41-46 / _w47-52).
  TLS K=1000 S=4 from scratch (scratch, R1 88%) : per-run week chunks scratch_w41-43 .. _w50-52; 150 = the R1 runs;
                                                   control rerun scratch_w41-41 seed 0.
  TLS refit (context, existing 'recipe' points)  : points_dense_gpu ..._mp_cap{0,50,all}.
  QUIC K=5 refit (source_final, R4 realistic)    : b1_repair.py --refit --src_cap c -> refit_K5_S1_seed<s>_v2_cap<c>.json.
Metric: FQ = macro-F1 over 180 apps, weeks 41-52, frozen week-16 prior with bank-count pi_s (R1 key 'w16_frozen'); also
'w16_frozen_unif_s' (uniform pi_s; the class-balanced network's implicit prior). Gap closed = (FQ - 0.62462) / (0.91612 - 0.62462).
QUIC: 50-app macro-F1, frozen source prior with uniform pi_s (R4 headline key), static 0.655.

RUN: python scripts/analysis/medic_bank_size.py   ->   results/critics_repro/lab_labels/medic_bank_size.json
"""
import glob
import json
import os
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
NET = ROOT / 'results/critics_repro/lab_labels/points_net'
REFIT = ROOT / 'results/critics_repro/lab_labels/points_dense_gpu'
QDIR = ROOT / 'results/anatomy/quic/repair'
OUT = ROOT / 'results/critics_repro/lab_labels/medic_bank_size.json'
STATIC = 0.62462
ANCHOR = json.load(open(ROOT / 'results/critics_repro/lab_labels/corrected_anchor.json'))['corrected_eval_rows']
FQ = [str(w) for w in range(41, 53)]
KEYS = ('w16_frozen', 'w16_frozen_unif_s', 'none')
CAPS = ('0', '50', '150', '150r', 'all', 'd500', 'dall')   # 150r = the 150 control rerun (chunk files)
SRC_ROWS = {'0': 0, '50': 7139, '150': 14374, '150r': 14374, 'all': 35416, 'd500': 72406, 'dall': 354166}
BUDGETS = {'K5_ft': ('ft_ep16', 'all_equal_K5_S1_I1_L1_client-asn-day_none_shipped_gnone_mp'),
           'K1000S4_scratch': ('scratch', 'all_equal_K1000_S4_I1_L1_client-asn-day_none_shipped_gnone_mp')}


def gap(x):
    return (x - STATIC) / (ANCHOR - STATIC)


def pid(base, cap, s):
    return f'{base}{"" if cap in ("150", "150r") else "_cap" + cap}_s{s}'


def per_week(tag, p, chunked_only=False):
    """Merge per-week F1 of a run: the full-run file, else its week-chunk files ({tag}_wA-B__pid)."""
    pw, bank, files = {}, {}, []
    full = NET / f'{tag}__{p}.json'
    cands = ([] if chunked_only else [full]) + [Path(f) for f in sorted(glob.glob(str(NET / f'{tag}_w*__{p}.json')))]
    for f in cands:
        if not f.exists():
            continue
        d = json.load(open(f))
        files.append(f.name)
        for w, v in d['per_week_by_prior'].items():
            pw.setdefault(w, v)
            bank.setdefault(w, d['train_stats'][w]['bank'])
        if f == full:
            break
    return pw, bank, files


def stats(vals):
    v = np.array(vals, float)
    return dict(mean=float(v.mean()), sd=float(v.std(ddof=1)) if len(v) > 1 else None, seeds=[float(x) for x in v])


def tls_net():
    out = {}
    for bname, (tag, base) in BUDGETS.items():
        out[bname] = {}
        for cap in CAPS:
            seeds, banks, files, miss = {k: [] for k in KEYS}, [], [], []
            for s in range(3):
                pw, bank, fl = per_week(tag, pid(base, cap, s), chunked_only=(cap == '150r'))
                files += fl
                if not all(w in pw for w in FQ):
                    miss.append(dict(seed=s, weeks_done=sorted(pw, key=int)))
                    continue
                for k in KEYS:                 # R1-era files lack the *_unif_s keys
                    if all(k in pw[w] for w in FQ):
                        seeds[k].append(float(np.mean([pw[w][k] for w in FQ])))
                banks.append([bank['41'], bank['52']])
            r = dict(src_rows=SRC_ROWS[cap], n_seeds=len(seeds['w16_frozen']), missing=miss, files=files,
                     bank_rows_w41_w52=(np.mean(banks, 0).round().astype(int).tolist() if banks else None))
            if seeds['w16_frozen']:
                for k in KEYS:
                    if seeds[k]:
                        r[k] = stats(seeds[k])
                r['gap_closed'] = stats([gap(x) for x in seeds['w16_frozen']])
                if seeds['w16_frozen_unif_s']:
                    r['gap_closed_unif_s'] = stats([gap(x) for x in seeds['w16_frozen_unif_s']])
            out[bname][cap] = r
        # control: 150 rerun vs the R1 files, week by week, same seed
        ctl = []
        for s in range(3):
            p = pid(base, '150', s)
            orig, _, _ = per_week(tag, p)
            rer, _, fl = per_week(tag, p, chunked_only=True)
            common = sorted(set(orig) & set(rer), key=int)
            if common:
                d = [rer[w]['w16_frozen'] - orig[w]['w16_frozen'] for w in common]
                ctl.append(dict(seed=s, weeks=common, files=fl, mean_diff=float(np.mean(d)),
                                max_abs_diff=float(np.max(np.abs(d))),
                                rerun_mean=float(np.mean([rer[w]['w16_frozen'] for w in common])),
                                orig_mean=float(np.mean([orig[w]['w16_frozen'] for w in common]))))
        out[bname]['control_150_rerun'] = ctl
    return out


def tls_refit():
    out = {}
    for K in (5, 100):
        out[f'K{K}'] = {}
        for cap in ('0', '50', '150', 'all'):
            suf = '' if cap == '150' else f'_cap{cap}'
            fs = sorted(glob.glob(str(REFIT / f'all_equal_K{K}_S1_I1_L1_client-asn-day_none_shipped_gnone_mp{suf}_s[0-9].json')))
            v = [json.load(open(f))['fq_by_prior']['w16_frozen'] for f in fs]
            if v:
                out[f'K{K}'][cap] = dict(w16_frozen=stats(v), gap_closed=stats([gap(x) for x in v]), n_seeds=len(v))
    return out


def quic():
    out = {}
    for cap in ('0', '50', '150', '500', 'all'):
        suf = '' if cap == '150' else f'_cap{cap}'
        fs = [QDIR / f'refit_K5_S1_seed{s}_v2{suf}.json' for s in range(3)]
        fs = [f for f in fs if f.exists()]
        if not fs:
            continue
        ds = [json.load(open(f)) for f in fs]
        out[cap] = dict(n_seeds=len(ds), files=[f.name for f in fs],
                        bank_rows_first_last=[list(ds[0]['per_week'].values())[0]['bank'],
                                              list(ds[0]['per_week'].values())[-1]['bank']],
                        **{k: stats([d['fq_by_prior'][k] for d in ds]) for k in ('src_frozen_unif_s', 'src_frozen', 'none')})
    return out


def main():
    res = dict(protocol=__doc__.split('RUN:')[0].strip(), static=STATIC, anchor=ANCHOR,
               tls_network=tls_net(), tls_refit_context=tls_refit(), quic_refit_K5=quic())
    tmp = OUT.with_suffix('.tmp')
    json.dump(res, open(tmp, 'w'), indent=1)
    os.replace(tmp, OUT)
    for b, rows in res['tls_network'].items():
        for cap, r in rows.items():
            if cap == 'control_150_rerun':
                for c in r:
                    print(f'{b} control s{c["seed"]} weeks {c["weeks"][0]}-{c["weeks"][-1]}: rerun {c["rerun_mean"]:.4f} '
                          f'vs R1 {c["orig_mean"]:.4f} (max |d| {c["max_abs_diff"]:.4f})')
            elif 'w16_frozen' in r:
                print(f'{b} cap {cap:>4}: FQ {r["w16_frozen"]["mean"]:.4f} +- {r["w16_frozen"]["sd"] or 0:.4f} '
                      f'gap {100 * r["gap_closed"]["mean"]:.1f}% (unif {r.get("w16_frozen_unif_s", {}).get("mean", float("nan")):.4f}) '
                      f'n={r["n_seeds"]} bank {r["bank_rows_w41_w52"]}')
            else:
                print(f'{b} cap {cap:>4}: incomplete {r["missing"]}')
    for K, rows in res['tls_refit_context'].items():
        for cap, r in rows.items():
            print(f'refit {K} cap {cap:>4}: {r["w16_frozen"]["mean"]:.4f} gap {100 * r["gap_closed"]["mean"]:.1f}% n={r["n_seeds"]}')
    for cap, r in res['quic_refit_K5'].items():
        print(f'QUIC refit K5 cap {cap:>4}: {r["src_frozen_unif_s"]["mean"]:.4f} +- {r["src_frozen_unif_s"]["sd"] or 0:.4f} '
              f'(gain {r["src_frozen_unif_s"]["mean"] - 0.655:+.3f}) n={r["n_seeds"]} bank {r["bank_rows_first_last"]}')
    print('->', OUT)


if __name__ == '__main__':
    main()
