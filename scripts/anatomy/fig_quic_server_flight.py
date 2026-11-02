#!/usr/bin/env python
"""Figure: server handshake flight (server->client bytes in the first 10 packets), median per app,
full handshakes only, Mon-Fri 10-14 Feb vs 17-21 Feb 2025, for apps on Google (AS15169) and
Cloudflare (AS13335) with >= 100 full handshakes per period. Grouped: Google front end, F1 jumped in
W08 / Google front end, no F1 jump / Google network, own TLS termination / Cloudflare. PNG only.
Output: figs/anatomy/fig_quic_server_flight.png"""
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = '/home/anatbr/students/noamshakedc/da4etc'
rows = [r for r in json.load(open(f'{ROOT}/results/anatomy/b1_infra.json'))
        if r['full_pre_n'] >= 100 and r['full_post_n'] >= 100]
SELF = {'spotify', 'snapchat'}           # on Google's network, own TLS termination (unchanged handshake)
def grp(r):
    if r['operator'] == 'Cloudflare':
        return 'Cloudflare'
    if r['app'] in SELF:
        return 'Google network, own TLS'
    return 'Google front end, F1 jumped (W08)' if r['status'] == 'jumped W08' else 'Google front end, no W08 jump'
ORDER = ['Google front end, F1 jumped (W08)', 'Google front end, no W08 jump', 'Google network, own TLS', 'Cloudflare']
INK, INK2, GRID, SURF = '#0b0b0b', '#52514e', '#e4e3df', '#fcfcfb'
BEFORE, AFTER = '#2a78d6', '#eb6834'
plt.rcParams.update({'font.size': 7.5, 'axes.edgecolor': INK2, 'xtick.color': INK2, 'ytick.color': INK, 'axes.labelcolor': INK})
items = []
for g in ORDER:
    rs = sorted([r for r in rows if grp(r) == g], key=lambda r: -r['full_pre_srv_median'])
    if rs:
        items.append(('__hdr__', g))
        items += [(r['app'], r) for r in rs]
fig, ax = plt.subplots(figsize=(4.6, 0.19 * len(items) + 0.9), facecolor=SURF)
ax.set_facecolor(SURF)
y = 0
yt, yl = [], []
for name, r in items:
    if name == '__hdr__':
        ax.text(3300, y, r, fontsize=7.5, fontweight='bold', color=INK, va='center')
    else:
        a, b = r['full_pre_srv_median'], r['full_post_srv_median']
        ax.plot([a, b], [y, y], color=INK2, lw=1, zorder=1)
        ax.scatter([a], [y], s=42, facecolor='none', edgecolor=BEFORE, linewidth=1.4, zorder=3)
        ax.scatter([b], [y], s=16, color=AFTER, zorder=2)
        yt.append(y); yl.append(name)
    y -= 1
ax.set_yticks(yt); ax.set_yticklabels(yl)
ax.set_xlim(3200, 8800)
ax.set_xlabel('server handshake flight, median bytes (full handshakes)')
ax.grid(axis='x', color=GRID, lw=0.6); ax.set_axisbelow(True)
for sp in ('top', 'right', 'left'):
    ax.spines[sp].set_visible(False)
ax.tick_params(axis='y', length=0)
ax.scatter([], [], s=42, facecolor='none', edgecolor=BEFORE, linewidth=1.4, label='10-14 Feb 2025'); ax.scatter([], [], s=16, color=AFTER, label='17-21 Feb 2025')
ax.legend(loc='lower right', frameon=False, fontsize=7)
fig.tight_layout()
fig.savefig(f'{ROOT}/figs/anatomy/fig_quic_server_flight.png', dpi=300, facecolor=SURF)
print(len(rows), 'apps')
