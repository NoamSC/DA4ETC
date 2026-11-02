#!/usr/bin/env python
"""Compact markdown tables for docs/results/ANATOMY_RESULTS.md from the A1/A2/A3
JSON outputs (no hand transcription). Writes results/anatomy/tables_<item>.md."""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from anat_common import ROOT  # noqa: E402

R = f'{ROOT}/results/anatomy'


def dname(m):
    if m.startswith('DANN as-run'):
        return 'DANN as-run (ref only: checkpoint on scored rows)'
    if m.startswith('DANN last epoch'):
        return 'DANN, last epoch (label-free)'
    return m


def s(x, p=3, sign=True):
    if x is None:
        return '–'
    return f'{x:+.{p}f}' if sign else f'{x:.{p}f}'


def a1():
    r = json.load(open(f'{R}/a1_adaptation_damage.json'))
    L = []
    for bb in ('MM-w16', 'FS-w16'):
        for per, lab in (('fq', 'final quarter, wk 41-52'), ('year', 'whole year, wk 17-52')):
            L += [f'**{bb}, {lab}.** Mean per-app dF1 vs static over present app-weeks [95% app-bootstrap CI]; '
                  '"harm/help" = share of app-weeks with dF1 < -0.05 / > +0.05; "neg share" = share of the method\'s '
                  'total negative dF1 mass that falls in stable apps.', '',
                  '| method | wks | d macro-F1 | stable (never changed) | stable harm/help | jumped, before jump | jumped, after jump | ramp | neg share in stable | split-half stable |',
                  '|---|---|---|---|---|---|---|---|---|---|']
            for m, v in r[bb]['methods'].items():
                a = v[per]
                if a['n_weeks'] == 0:
                    continue

                def g(k):
                    x = a[k]
                    if not x.get('n_app_weeks'):
                        return '–'
                    ci = x['ci95']
                    return f"{s(x['mean_dF1'])} [{s(ci[0])}, {s(ci[1])}]"
                st = a['stable']
                name = dname(m)
                L.append(f"| {name} | {a['n_weeks']} | {s(a['d_macroF1'])} | {g('stable')} | "
                         f"{s(st['frac_harmed'], 2, False)} / {s(st['frac_helped'], 2, False)} | {g('jump_pre')} | "
                         f"{g('jump_post')} | {g('ramp')} | {s(st['neg_mass_share'], 2, False)} | "
                         f"{s(v[per + '_split_half']['even']['mean_dF1_stable'])} |")
            L.append('')
    open(f'{R}/tables_a1.md', 'w').write('\n'.join(L) + '\n')


def a3():
    r = json.load(open(f'{R}/a3_anatomy_robustness.json'))
    L = ['| panel | weeks | degraded | step fraction [CI] | permutation null | lost-F1 mass in steps [CI] | median width, all degraded (wk) | median width, step apps (wk) | without boundary steps: step frac / mass |',
         '|---|---|---|---|---|---|---|---|---|']
    for k, v in r.items():
        t = [x for x in v['sweep'] if x['threshold'] == 0.15][0]
        ci = v['ci_thr015']
        e = v['edge']['thr015_without_edge_steps']
        L.append(f"| {k} | {v['weeks'][0]}-{v['weeks'][1]} | {t['n_degraded']} | {s(t['step_fraction'], 3, False)} "
                 f"[{s(ci['step_fraction_ci95'][0], 2, False)}, {s(ci['step_fraction_ci95'][1], 2, False)}] | "
                 f"{s(v['null_thr015']['null_step_fraction_mean'], 2, False)} | {s(t['lost_mass_share_step'], 3, False)} "
                 f"[{s(ci['mass_share_ci95'][0], 2, False)}, {s(ci['mass_share_ci95'][1], 2, False)}] | "
                 f"{s(t['median_width_all'], 2, False)} | {s(t['median_width_step'], 2, False)} | "
                 f"{s(e['step_fraction'], 3, False)} / {s(e['lost_mass_share_step'], 3, False)} |")
    L += ['', 'Threshold sweep (step fraction / mass share at drop cutoffs 0.10, 0.15, 0.20, 0.25):', '']
    for k, v in r.items():
        L.append(f"- {k}: " + '; '.join(f"{x['threshold']}: {s(x['step_fraction'], 2, False)} / "
                                        f"{s(x['lost_mass_share_step'], 2, False)}" for x in v['sweep']))
    open(f'{R}/tables_a3.md', 'w').write('\n'.join(L) + '\n')




def a1_compact():
    r = json.load(open(f'{R}/a1_adaptation_damage.json'))
    L = ['| backbone | method | d macro-F1 FQ / yr | stable FQ [CI] | stable yr | stable app-weeks harmed / helped (FQ) | jumped, after jump FQ [CI] | jumped, after jump yr | jumped, before jump yr | ramp FQ | share of negative dF1 mass in stable FQ / yr |',
         '|---|---|---|---|---|---|---|---|---|---|---|']
    for bb in ('MM-w16', 'FS-w16'):
        for m, v in r[bb]['methods'].items():
            q, y = v['fq'], v['year']
            if q['n_weeks'] == 0:
                continue

            def ci(a, k):
                x = a[k]
                if not x.get('n_app_weeks'):
                    return '–'
                return f"{s(x['mean_dF1'])} [{s(x['ci95'][0], 2)}, {s(x['ci95'][1], 2)}]"
            name = dname(m)
            L.append(f"| {bb} | {name} | {s(q['d_macroF1'])} / {s(y['d_macroF1'])} | {ci(q, 'stable')} | "
                     f"{s(y['stable']['mean_dF1'])} | {s(q['stable']['frac_harmed'], 2, False)} / {s(q['stable']['frac_helped'], 2, False)} | "
                     f"{ci(q, 'jump_post')} | {s(y['jump_post'].get('mean_dF1'))} | {s(y['jump_pre'].get('mean_dF1'))} | "
                     f"{s(q['ramp'].get('mean_dF1'))} | {s(q['stable']['neg_mass_share'], 2, False)} / {s(y['stable']['neg_mass_share'], 2, False)} |")
    open(f'{R}/tables_a1_compact.md', 'w').write('\n'.join(L) + '\n')


if __name__ == '__main__':
    for f in sys.argv[1:] or ['a1', 'a3']:
        globals()[f]()
