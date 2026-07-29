#!/usr/bin/env python
"""Assemble the FS-Net sub-block for Table III: merge computed baseline rows
(fsnet_table3_rows.json) with the MEDIC / oracle rows from the FS-Net MEDIC
bootstrap json, and emit the numeric table + ready-to-paste LaTeX."""
import json
from pathlib import Path
import numpy as np

ROOT = Path('/home/anatbr/students/noamshakedc/da4etc')
rows = json.load(open(ROOT / 'results/critics/fsnet_table3_rows_raw.json'))
medic = json.load(open(ROOT / 'results/critics/backbone_fsnet_maintenance_bootstrap.json'))

STATIC_FQ = rows['anchors']['static_fq']      # 0.534
ORACLE_FQ = rows['anchors']['oracle_fq']       # 0.816
GAP = rows['anchors']['gap']


def gc(fq):
    return (fq - STATIC_FQ) / GAP


# Canonical anchor rows straight from the FS-Net MEDIC json (do NOT recompute).
fq = medic['fq']; b = medic['budgets']
curve = medic['curve']; weeks = [int(w) for w in curve['deployed']]
FQw = [w for w in weeks if w >= 41]


def json_whole(arm):
    return float(np.mean([curve[arm][str(w)] for w in weeks]))


anchor = {
    'Static model':          dict(labels=0,      whole=json_whole('deployed'),       fq=fq['deployed']),
    'Retrain weekly (oracle)':dict(labels=int(round(b['retrain_oracle'])), whole=json_whole('retrain_oracle'), fq=fq['retrain_oracle']),
    'MEDIC-narrow':          dict(labels=int(round(b['medic_narrow'])),   whole=json_whole('medic_narrow'),   fq=fq['medic_narrow']),
    'MEDIC-wide':            dict(labels=int(round(b['medic_wide'])),     whole=json_whole('medic_wide'),     fq=fq['medic_wide']),
}
# eval bootstrap std on anchor rows (per-week resample of the json curve).
rng = np.random.default_rng(0)
armmap = {'Static model': 'deployed', 'Retrain weekly (oracle)': 'retrain_oracle',
          'MEDIC-narrow': 'medic_narrow', 'MEDIC-wide': 'medic_wide'}
for name, arm in armmap.items():
    wv = np.array([curve[arm][str(w)] for w in weeks])
    fv = np.array([curve[arm][str(w)] for w in FQw])
    anchor[name]['whole_std'] = float(np.array([rng.choice(wv, len(wv), True).mean() for _ in range(1000)]).std())
    anchor[name]['fq_std'] = float(np.array([rng.choice(fv, len(fv), True).mean() for _ in range(1000)]).std())

# 6-month retrain: one retrain event's labels (mirror multimodal single-retrain cost).
sixmonth_labels = int(round(b['retrain_oracle'] / len(weeks)))

merged = {'anchors': rows['anchors'], 'baselines': rows['results'],
          'anchor_rows': anchor, 'sixmonth_labels': sixmonth_labels,
          'sixmonth_f1_status': 'NOT-REPRODUCIBLE from current artifacts '
          '(needs a held-forward wk42 FS-Net head / retrain_w42_fwd dir; the '
          'oracle curve is a fresh weekly head, not a 6-month schedule)',
          'pending': [p[0] for p in rows['pending'] if rows['results'][p[0]]['status'] == 'PENDING']}
json.dump(merged, open(ROOT / 'results/critics/fsnet_table3_rows.json', 'w'), indent=2)

# ---------- numeric table ----------
def fmt(v, s):
    return f"${v:.3f}\\pm{s:.3f}$"

lines = []
lines.append("## FS-Net Table III rows  (P2: all-180 macro-F1, 10% embedding subsample; whole=wk17-52, FQ=wk41-52; B=1000 eval bootstrap)\n")
lines.append("| Method | Labels | Whole year | Final quarter | Gap closed | Status |")
lines.append("|---|---:|---|---|---:|---|")

# order: baselines (computed) then anchor rows
order = ['Static model', 'Retrain every 6 months', 'Retrain weekly (oracle)',
         'AdaBN', 'TENT', 'CoTTA', 'DANN', 'Self-training', 'DroidEvolver++',
         'UniAlign', 'MEDIC-wide', 'MEDIC-narrow']

# gather rows
def baseline_row(name):
    r = rows['results'][name]
    if r['status'] == 'PENDING':
        return f"| {name} | 0 | PENDING | PENDING | -- | PENDING (0 npz) |"
    st = f"{r['whole']:.3f}±{r['whole_std']:.3f}"
    fqs = f"{r['fq']:.3f}±{r['fq_std']:.3f}"
    note = 'OK' if r['status'] == 'OK' else f"PARTIAL {r['n_whole']}/36 (miss FQ {r['missing_fq']})"
    return f"| {name} | 0 | {st} | {fqs} | {100*r['gap_closed']:+.0f}% | {note} |"

for name in order:
    if name == 'Retrain every 6 months':
        lines.append(f"| Retrain every 6 months | {sixmonth_labels:,} | PENDING* | PENDING* | -- | F1 not reproducible from current artifacts |")
    elif name in anchor:
        a = anchor[name]
        gcs = '0%' if name == 'Static model' else ('100%' if 'weekly' in name else f"{100*gc(a['fq']):.0f}%")
        lines.append(f"| {name} | {a['labels']:,} | {a['whole']:.3f}±{a['whole_std']:.3f} | "
                     f"{a['fq']:.3f}±{a['fq_std']:.3f} | {gcs} | from FS-Net MEDIC json |")
    else:
        lines.append(baseline_row(name))

lines.append("\n*6-month F1 needs a held-forward wk42 FS-Net head (retrain_w42_fwd); "
             "label budget = one retrain event's labels.\n")

# ---------- LaTeX sub-block ----------
# taxonomy (Family / handles-app-dist-shift / needs-retrain) copied per method
# from the multimodal tab:maint rows.
tax = {
    'Static model':   ('Baseline',        '--',  'No'),
    'AdaBN':          ('Unsupervised DA', 'No',  'No'),
    'TENT':           ('Unsupervised DA', 'No',  'No'),
    'CoTTA':          ('Unsupervised DA', 'No',  'No'),
    'DANN':           ('Unsupervised DA', 'No',  'Yes'),
    'Self-training':  ('Unsupervised DA', 'No',  'No'),
    'DroidEvolver++': ('Unsupervised DA', 'No',  'No'),
    'UniAlign':       ('Unsupervised DA', 'No',  'Yes'),
    'MEDIC-wide':     ('Few-shot DA',     'Yes', 'No'),
    'MEDIC-narrow':   ('Few-shot DA',     'Yes', 'No'),
    'Retrain every 6 months': ('Retraining', 'Yes', 'Yes'),
    'Retrain weekly (oracle)':('Retraining', 'Yes', 'Yes'),
}
cite = {
    'AdaBN': '\\cite{li2016adabn}', 'TENT': '\\cite{wang2020tent}',
    'CoTTA': '\\cite{wang2022cotta}', 'DANN': '\\cite{ganin2016dann}',
    'Self-training': '\\cite{chen2025drift}',
    'DroidEvolver++ (labelless)': '\\cite{kan2021investigating}',
    'UniAlign (training-time)': '\\cite{wang2026unialign}',
}


def cell_whole(name):
    if name in anchor:
        return fmt(anchor[name]['whole'], anchor[name]['whole_std'])
    r = rows['results'][name]
    if r['status'] == 'PENDING':
        return '\\textsc{pending}'
    return fmt(r['whole'], r['whole_std'])


def cell_fq(name):
    if name in anchor:
        return fmt(anchor[name]['fq'], anchor[name]['fq_std'])
    r = rows['results'][name]
    if r['status'] == 'PENDING':
        return '\\textsc{pending}'
    return fmt(r['fq'], r['fq_std'])


def cell_gc(name):
    if name == 'Static model':
        return '--'
    if 'weekly' in name:
        return '100\\%'
    if name in anchor:
        return f"{100*gc(anchor[name]['fq']):.0f}\\%"
    r = rows['results'][name]
    if r['status'] == 'PENDING':
        return '\\textsc{pending}'
    v = 100 * r['gap_closed']
    return f"${v:+.0f}\\%$" if v < 0 else f"{v:.0f}\\%"


def latex_labels(name):
    if name in anchor:
        return f"{anchor[name]['labels']:,}"
    return '0'


lx = []
lx.append('% ==== FS-Net sub-block for Table~\\ref{tab:maint} (same column layout: llrccccc) ====')
lx.append('\\midrule')
lx.append('\\multicolumn{8}{@{}l}{\\emph{FS-Net backbone \\cite{liu2019fsnet}}} \\\\')
lx.append('\\midrule')

disp = [
    ('Static model', 'Static model'),
    ('Retrain every 6 months', 'Retrain every 6 months'),
    ('Retrain weekly (oracle)', 'Retrain weekly (oracle)'),
    ('AdaBN \\cite{li2016adabn}', 'AdaBN'),
    ('TENT \\cite{wang2020tent}', 'TENT'),
    ('CoTTA \\cite{wang2022cotta}', 'CoTTA'),
    ('DANN \\cite{ganin2016dann}', 'DANN'),
    ('Self-training \\cite{chen2025drift}', 'Self-training'),
    ('DroidEvolver++ (labelless) \\cite{kan2021investigating}', 'DroidEvolver++'),
    ('UniAlign (training-time) \\cite{wang2026unialign}', 'UniAlign'),
    ('\\textbf{MEDIC-wide (ours)}', 'MEDIC-wide'),
    ('\\textbf{MEDIC-narrow (ours)}', 'MEDIC-narrow'),
]

for label, key in disp:
    fam, hnd, ret = tax[key]
    if key == 'Retrain every 6 months':
        w, f, g = '\\textsc{pending}', '\\textsc{pending}', '--'
        lab = f"{sixmonth_labels:,}"
    else:
        w, f, g = cell_whole(key), cell_fq(key), cell_gc(key)
        lab = latex_labels(key)
    bold = key in ('MEDIC-wide', 'MEDIC-narrow')
    if bold and w != '\\textsc{pending}':
        # match multimodal convention: $\mathbf{x\pm0.00y}$
        w = '$\\mathbf{' + w.strip('$') + '}$'
        f = '$\\mathbf{' + f.strip('$') + '}$'
    lx.append(f"{label} & {fam} & {lab} & {hnd} & {ret} & {w} & {f} & {g} \\\\")

md = ROOT / 'results/critics/fsnet_table3_rows.md'
with open(md, 'w') as fh:
    fh.write('\n'.join(lines))
    fh.write('\n\n## Ready-to-paste LaTeX sub-block (Table III, tab:maint; columns llrccccc)\n\n```latex\n')
    fh.write('\n'.join(lx))
    fh.write('\n```\n\n## PENDING\n')
    for p in rows['pending']:
        r = rows['results'][p[0]]
        fh.write(f"- {p[0]} ({r['dir']}): {r.get('npz_count', p[2])} npz "
                 f"{'(0 = training/inference still queued)' if r['status']=='PENDING' else '(PARTIAL)'}\n")
    fh.write(f"- Retrain every 6 months: F1 PENDING (needs held-forward wk42 head); label budget {sixmonth_labels:,}\n")

print('\n'.join(lines))
print('\n' + '\n'.join(lx))
print('\nwrote', md)
