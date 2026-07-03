#!/usr/bin/env python
"""F2 'Alignment gain is event-locked to the week-10 sensor change'.

Addresses Critic A Finding 3 (and B Finding 5's bookkeeping): the paper's claim
"global alignment helps only a genuinely global shift" was supported by two
means (W1 +0.067 vs W16 +0.006).  This figure shows the within-stream causal
test: the alignment-only gain (DANN minus the lambda=0 retraining control) is
~zero on the pre-event weeks and jumps exactly at week 10 -- the documented
ipfixprobe exporter change -- and stays up for the rest of the year.

Data source (no invented numbers):
  results/critics/dann_prepost_week10.json  -- rows [week, vanilla_acc, dann_acc,
    lambda0_acc, dann-vanilla, dann-lambda0], computed by critic A from
    results/inference_auditfix/week_1_vanilla_bs64, results/inference/
    dann_fwd_w01_diagonal and dann_lambda0_w01_diagonal (10% sample, seed 42).
  Weeks 36-42 are absent: the lambda=0 control timed out there (disclosed).

Output: figs/critics/fig_alignment_event_locked.png
"""
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = '/home/anatbr/students/noamshakedc/da4etc'
rows = np.array(json.load(open(f'{ROOT}/results/critics/dann_prepost_week10.json'))['rows'])
wk, van, dann, lam0, d_v, align = rows.T

pre = wk <= 9
post = wk >= 10
m_pre, m_post = align[pre].mean(), align[post].mean()

plt.rcParams.update({'font.size': 7.5, 'axes.titlesize': 8, 'axes.labelsize': 7.5,
                     'xtick.labelsize': 7, 'ytick.labelsize': 7, 'legend.fontsize': 6.6})
fig, (ax0, ax1) = plt.subplots(2, 1, figsize=(3.5, 3.4), dpi=150, sharex=True,
                               gridspec_kw=dict(height_ratios=[1, 1.55], hspace=0.12,
                                                left=0.19, right=0.97, top=0.90, bottom=0.115))

# ---- (a) context: frozen-source accuracy shows the week-10 sensor cliff ----
ax0.plot(wk, van, '-', color='0.45', lw=1.1, marker='.', ms=3, label='frozen source (vanilla)')
ax0.plot(wk, dann, '-', color='#1565c0', lw=1.1, marker='.', ms=3, label='DANN (per-week diagonal)')
ax0.axvline(9.5, color='#c62828', lw=0.9, ls='--')
ax0.set_ylabel('accuracy')
ax0.legend(frameon=False, loc='lower left')
ax0.set_title('Week-1 source, TLS-Year22 (10% sample, seed 42)', fontsize=7.5)
ax0.text(9.9, 0.87, 'wk-10 exporter\nchange (global\nfeature shift)', fontsize=6.2,
         color='#c62828', va='top')

# ---- (b) alignment-only gain = DANN - lambda0 control ----------------------
colors = np.where(wk <= 9, '0.55', '#1565c0')
ax1.bar(wk, align, color=colors, width=0.85)
ax1.axvline(9.5, color='#c62828', lw=0.9, ls='--')
ax1.axhline(0, color='k', lw=0.6)
# pre/post mean guides
ax1.hlines(m_pre, wk[pre].min() - .5, 9.5, color='k', lw=1.0, ls=':')
ax1.hlines(m_post, 9.5, wk.max() + .5, color='k', lw=1.0, ls=':')
ax1.text(1.6, 0.018, 'pre-event mean\n%+.3f' % m_pre, fontsize=6.5, ha='left')
ax1.annotate('post-event mean %+.3f' % m_post, xy=(24, m_post), xytext=(13.5, 0.118),
             fontsize=6.5, va='top',
             arrowprops=dict(arrowstyle='-', color='0.3', lw=0.6))
# missing control weeks
ax1.axvspan(35.5, 42.5, color='0.92', zorder=0)
ax1.text(39, 0.028, '$\\lambda{=}0$ control\nunavailable\n(wk 36-42)', fontsize=6.0,
         ha='center', color='0.45')
ax1.set_xlabel('evaluation week')
ax1.set_ylabel('alignment-only gain\nDANN $-$ $\\lambda{=}0$ control (acc)')
ax1.set_xlim(1, 53)

fig.savefig(f'{ROOT}/figs/critics/fig_alignment_event_locked.png')
print('wrote fig_alignment_event_locked.png')
print('pre mean %+.4f (weeks %s), post mean %+.4f (n=%d weeks, 36-42 missing)'
      % (m_pre, wk[pre].astype(int).tolist(), m_post, post.sum()))
