#!/usr/bin/env python
"""Phase 2b P4: FS-Net static scored on the SAME rows as the FS-Net baselines (CPU).

The paper's FS static (.645/.534) is scored on the rows left after MEDIC's bought flows are removed
(fsnet_medic_maintenance.py "deployed"); every FS baseline is scored on the full 10% embedded subsample. This rescores static
and every kept FS row (unsupervised methods already run + DANN as run) with one function on one row set: all-180 macro-F1 on
the 10% embedded subsample (embedding_indices of results/inference/fsnet_source16), whole year 17-52, final quarter 41-52.
Scoring reuses fsnet_table3_baselines.summarize (imported read-only).
OUT: results/critics_repro/lab_labels/fsnet_static_rows.json; prints a markdown table.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts/analysis'))
import fsnet_table3_baselines as FB                       # noqa: E402

ROWS = [('static', 'fsnet_source16'), ('AdaBN', 'fsnet_bnstats_w16'), ('TENT', 'fsnet_tent_w16'),
        ('CoTTA', 'fsnet_cotta_w16'), ('Self-training', 'fsnet_netttt_st_w16'), ('DroidEvolver++', 'fsnet_droidevolver_w16'),
        ('UniAlign', 'fsnet_unialign_w16'), ('Proteus', 'proteus_fsnet_w16'),
        ('DANN (as run; checkpoint on target labels)', 'fsnet_dann_fwd_w16_diagonal')]


def main():
    out = {}
    for name, d in ROWS:
        try:
            s = FB.summarize(d)
        except (ValueError, FileNotFoundError) as e:
            s = None
            print(f'{name}: {e}')
        out[name] = s and {k: s[k] for k in ('whole', 'fq', 'n_whole', 'n_fq', 'missing_whole', 'missing_fq')}
    st = out['static']
    L = ['| row | whole 17-52 | FQ 41-52 | Δ whole vs static | Δ FQ vs static | weeks |', '|---|---|---|---|---|---|']
    for name, _ in ROWS:
        r = out[name]
        if r is None:
            L.append(f'| {name} | missing | | | | |'); continue
        L.append(f"| {name} | {r['whole']:.3f} | {r['fq']:.3f} | {r['whole'] - st['whole']:+.3f} | {r['fq'] - st['fq']:+.3f} | "
                 f"{r['n_whole']}/36 |")
    out['_note'] = ('All rows: all-180 macro-F1 on the 10% embedded subsample of FS-Net inference (same rows for every row). '
                    'Paper static .645/.534 used the rows minus MEDIC bought flows.')
    dst = ROOT / 'results/critics_repro/lab_labels/fsnet_static_rows.json'
    json.dump(out, open(dst, 'w'), indent=1)
    print('\n'.join(L)); print('wrote', dst)


if __name__ == '__main__':
    main()
