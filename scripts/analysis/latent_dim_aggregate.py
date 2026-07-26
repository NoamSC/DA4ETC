#!/usr/bin/env python
"""Merge per-dim latent-search results into results/critics/latent_dim_search.{json,md}.

Reads results/critics/latent_dim_search/dim_*.json (one per latent dim, written by
latent_dim_eval.py) and produces a combined JSON + a short markdown table comparing
in-distribution source-week macro-F1/acc against frozen-forward drift macro-F1, so the
key question ("does 32-d match/beat 600 in-dist AND under drift?") is answerable at a
glance.
"""
import json
import glob
from pathlib import Path

ROOT = Path('/home/anatbr/students/noamshakedc/da4etc')
SRC = ROOT / 'results/critics/latent_dim_search'


def main():
    files = sorted(glob.glob(str(SRC / 'dim_*.json')))
    rows = [json.load(open(f)) for f in files]
    rows.sort(key=lambda r: r['latent_dim'])
    combined = {'variants': rows}
    json.dump(combined, open(ROOT / 'results/critics/latent_dim_search.json', 'w'), indent=2)

    eval_weeks = sorted({int(w) for r in rows for w in r.get('forward', {})})
    lines = []
    lines.append('# Latent (embedding) dimension architecture search')
    lines.append('')
    lines.append('Multimodal CESNET backbone, source week WEEK-2022-01, val_week 40, '
                 'seed 42, 100 epochs, best-on-val checkpoint. Only `mlp_shared_size` '
                 '(the latent/embedding dim feeding the 180-class head) varies; all else '
                 'matches the current 600-d source model.')
    lines.append('')
    lines.append('Metric: all-180 macro-F1 (absent class -> 0), 10% subsample, seed 42, '
                 'shared normalization (same protocol as fig_maintenance_p2 / P2).')
    lines.append('')
    hdr = ['latent', 'in-dist F1 (W01)', 'in-dist acc', 'ckpt top1%', 'best ep'] \
        + [f'fwd W{w:02d} F1' for w in eval_weeks] + ['fwd mean F1']
    lines.append('| ' + ' | '.join(hdr) + ' |')
    lines.append('|' + '|'.join(['---'] * len(hdr)) + '|')
    for r in rows:
        idd = r['in_distribution']
        cells = [str(r['latent_dim']), f"{idd['macro_f1']:.4f}", f"{idd['acc']:.4f}",
                 f"{r.get('ckpt_val_top1_acc_pct', float('nan')):.2f}",
                 str(r.get('best_epoch', '?'))]
        for w in eval_weeks:
            fw = r.get('forward', {}).get(str(w))
            cells.append(f"{fw['macro_f1']:.4f}" if fw else '-')
        fm = r.get('forward_mean_macro_f1')
        cells.append(f"{fm:.4f}" if fm is not None else '-')
        lines.append('| ' + ' | '.join(cells) + ' |')
    lines.append('')
    if rows:
        base = next((r for r in rows if r['latent_dim'] == 600), rows[-1])
        b_id = base['in_distribution']['macro_f1']; b_fw = base.get('forward_mean_macro_f1')
        lines.append(f'Baseline = latent 600: in-dist F1 {b_id:.4f}, fwd mean F1 '
                     f'{b_fw:.4f}.' if b_fw else '')
        lines.append('')
        lines.append('| latent | in-dist ΔF1 vs 600 | fwd-mean ΔF1 vs 600 |')
        lines.append('|---|---|---|')
        for r in rows:
            d_id = r['in_distribution']['macro_f1'] - b_id
            d_fw = (r.get('forward_mean_macro_f1', 0) - b_fw) if b_fw is not None else 0
            lines.append(f"| {r['latent_dim']} | {d_id:+.4f} | {d_fw:+.4f} |")
    lines.append('')
    (ROOT / 'results/critics/latent_dim_search.md').write_text('\n'.join(lines))
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
