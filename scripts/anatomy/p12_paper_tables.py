#!/usr/bin/env python
"""IMC27 condensed paper tables, every cell read from the analysis outputs (no hand-copied numbers):
  \\TabAnatomy  step anatomy, TLS (without the 22 June artifact steps) and QUIC                   <- p1_side_by_side.json
  \\TabCauses   cause shares of the F1 lost in steps (step apps per class)                       <- p2_taxonomy.json
  \\TabFeb      17 Feb 2025: Google full handshakes vs the controls                              <- p8_feb17_why.json
  \\TabMedic    what does not help MEDIC: steering, partial retraining, estimating the application mix <- medic_target_summary.json,
                points_medic_net/, points_net/, p7_bbse_heldout.json
Row and column labels are drafts for the authors. Output: figs/anatomy/paper/tabp_paper_tables.tex (one file, four macros).
Switch (N30): ANAT_NO_W50=1 also removes the week-50 collection-change steps (anat_common.W50_MECH, NUMBERS A9c): the corrected
TLS cells are then read from p25_w50_anatomy.json (A9_w50mech) and the file is written as tabp_paper_tables_no_w50.tex.
"""
import glob
import json
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from anat_common import ROOT, EXCL_W50, W50_SFX  # noqa: E402

P = f'{ROOT}/results/anatomy/paper'
LL = f'{ROOT}/results/critics_repro/lab_labels'
OUT = f'{ROOT}/figs/anatomy/paper/tabp_paper_tables{W50_SFX}.tex'
WO = 'w/o artifacts' if EXCL_W50 else 'w/o artifact'   # TLS column without the measurement-artifact steps
J = lambda p: json.load(open(p))  # noqa: E731
pc = lambda x: f'{100 * x:.0f}\\%'  # noqa: E731
two = lambda a, b: f'\\begin{{tabular}}[b]{{@{{}}r@{{}}}}{a}\\\\{b}\\end{{tabular}}'  # noqa: E731  two-line header (dataset names fit one column)


def table(name, spec, head, rows):
    body = '\n'.join(' & '.join(r) + r' \\' for r in rows)
    return (f'\\newcommand{{\\{name}}}{{%\n\\begin{{tabular}}{{{spec}}}\n\\toprule\n' + ' & '.join(head) + ' \\\\\n\\midrule\n'
            + body + '\n\\bottomrule\n\\end{tabular}}\n')


def anatomy():
    """Two columns: TLS without the 22 June 2022 artifact steps (the paper's TLS numbers) and QUIC; all-apps TLS is in the text."""
    r = J(f'{P}/p1_side_by_side.json')
    tls = J(f'{P}/p25_w50_anatomy.json')['p1']['A9_w50mech']['gated'] if EXCL_W50 else r['TLS_wo_cluster']['gated']
    cols = [tls, r['QUIC']['gated']]
    rows = [['apps tracked'] + [str(c['stats']['n_eligible']) for c in cols],
            ['apps losing $>$0.15 F1'] + [str(c['stats']['n_degraded']) for c in cols],
            ['\\quad lost it in one step'] + [pc(c['stats']['step_fraction']) for c in cols],
            ['\\quad by chance (weeks shuffled)'] + [pc(c['null']['null_mean']) for c in cols],
            ['lost F1 that came in steps'] + [pc(c['stats']['lost_mass_share_step']) for c in cols],  # no CIs in the table (user 14 Nov)
            ['weeks with a step'] + [str(c['timing']['n_distinct_step_weeks']) for c in cols]]
    return table('TabAnatomy', 'lrr', ['', two('CESNET-', 'TLS-Year22'), two('CESNET-', 'QUICEXT-25')], rows)


def causes():
    r = J(f'{P}/p2_taxonomy.json')
    if EXCL_W50:
        r['TLS_wo_22Jun'] = J(f'{P}/p25_w50_anatomy.json')['p2']['A9_w50mech']
    groups = [('same clients and servers', ['server']), ('collateral', ['collateral']),
              ('client update or server move', ['client', 'endpoint', 'mixed']), ('unexplained', ['unexplained', 'insufficient'])]
    rows = []
    for lab, cl in groups:
        cells = []
        for k in ('TLS', 'TLS_wo_22Jun', 'QUIC'):
            c = r[k]['classes']
            cells.append(f"{pc(sum(c[x]['mass_share'] for x in cl))} ({sum(c[x]['n'] for x in cl)})")
        rows.append([lab] + cells)
    rows.append(['step apps'] + [str(r[k]['n_apps']) for k in ('TLS', 'TLS_wo_22Jun', 'QUIC')])
    return table('TabCauses', 'lrrr', ['share of F1 lost in steps (apps)', 'CESNET-TLS-Year22', f'CESNET-TLS-Year22 {WO}', 'CESNET-QUICEXT-25'], rows)


def feb():
    r = J(f'{P}/p8_feb17_why.json')
    s, so, sh = r['structure_google_full'], r['server_only'], r['input_shift']['server_share_by_position']
    ads = r['sni_experiment']['apps']['google-ads']
    ar = lambda a, b: f'{a} $\\rightarrow$ {b}'  # noqa: E731
    rows = [['Google, full: server bytes in first 10 packets', ar(f"{s['pre']['srv10_median']:,.0f}", f"{s['post']['srv10_median']:,.0f}")],
            ['Google, full: leading full-size server datagrams', ar(f"{so['pre_full']['lead_fullsize_median']:.0f}", f"{so['post_full']['lead_fullsize_median']:.0f}")],
            ['Google, full: packet 7 sent by the server', ar(pc(sh['pre_full'][6]), pc(sh['post_full'][6]))],
            ['Google, full: client bytes in first 10 packets', ar(f"{s['pre']['cli10_median']:,.0f}", f"{s['post']['cli10_median']:,.0f}")],
            ['Google, resumed: server bytes', ar(f"{s['pre']['Google resumed']['srv10_median']:,.0f}", f"{s['post']['Google resumed']['srv10_median']:,.0f}")],
            ['Cloudflare, full: server bytes', ar(f"{s['pre']['Cloudflare full']['srv10_median']:,.0f}", f"{s['post']['Cloudflare full']['srv10_median']:,.0f}")],
            ['google-ads recall, hostnames that changed', ar(f"{ads['changed']['recall_pre']:.2f}", f"{ads['changed']['recall_post']:.2f}")],
            ['google-ads recall, hostnames that did not', ar(f"{ads['unchanged']['recall_pre']:.2f}", f"{ads['unchanged']['recall_post']:.2f}")]]
    return table('TabFeb', 'lr', ['10--14 Feb $\\rightarrow$ 17--21 Feb 2025 (medians)', ''], rows)


def medic():
    """Differences in macro-F1 (last 12 weeks, frozen prior) against the equal split / full fine-tune / frozen prior."""
    summ = J(f'{LL}/medic_target_summary.json')['rows']
    d = lambda key: summ[key].get('mean_delta_vs_equal')  # noqa: E731
    ks = ('K5', 'K25', 'K100')
    fmt = lambda v: '--' if v is None else f'{v:+.3f}'  # noqa: E731
    # network heads vs stored ft equal (same seeds)
    def net(meth, rule, K):
        ds = []
        for f in glob.glob(f'{LL}/points_medic_net/{meth}__{rule}_b0.5_M18__all_equal_K{K}_S1_*_s[0-2].json'):
            s = re.search(r'_s(\d)\.json$', f).group(1)
            b = f'{LL}/points_net/ft__all_equal_K{K}_S1_I1_L1_client-asn-day_none_shipped_gnone_mp_s{s}.json'
            if os.path.exists(b):
                ds.append(J(f)['fq_by_prior']['w16_frozen'] - J(b)['fq_by_prior']['w16_frozen'])
        return float(np.mean(ds)) if ds else None
    bb = J(f'{P}/p7_bbse_heldout.json')
    bdiff = [bb[k]['fq']['bbse_fixed'] - bb[k]['fq']['frozen'] if k else None for k in ('tls_K5', None, 'tls_K100')]   # ~900 / - / ~17k
    rows = [['steer labels to apps with a step (hindsight)'] + [fmt(d(f'oracle_b0.5_M18_{k}_S1')) for k in ks],
            ['steer labels with a label-free drift detector'] + [fmt(d(f'shift_b0.5_M18_{k}_S1')) for k in ks],
            ['all labels to apps with a step (hindsight)'] + [fmt(d(f'oracle_b0.0_M18_{k}_S1')) if f'oracle_b0.0_M18_{k}_S1' in summ else '--' for k in ks],
            ['retrain only the last block (vs full fine-tune)'] + [fmt(net('block', 'equal', k[1:])) for k in ks],
            ['estimate the application mix (BBSE) instead of the training week\'s'] + [fmt(x) for x in bdiff]]
    return table('TabMedic', 'lrrr', ['macro-F1 change vs MEDIC\'s choice', '$\\sim$900/wk', '$\\sim$4.4k/wk', '$\\sim$17k/wk'], rows)


if __name__ == '__main__':
    tex = '% auto-generated by scripts/anatomy/p12_paper_tables.py; \\input this file, then use \\TabAnatomy, \\TabCauses, \\TabFeb, \\TabMedic\n'
    tex += anatomy() + causes() + feb() + medic()
    open(OUT, 'w').write(tex)
    print(tex)
