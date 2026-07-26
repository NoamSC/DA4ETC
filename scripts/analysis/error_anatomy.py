#!/usr/bin/env python
"""Error-anatomy diagnostics for the frozen Week-16 CESNET-TLS source model.

Root-cause visualizations: when applications drift, WHERE do their flows go,
do they collide with a specific other application, and does that create victim
(precision-eroded) applications?

Data: results/inference_auditfix/week_16_vanilla_bs64/WEEK-2022-XX.npz
      keys: true_labels, pred_labels, softmax, embeddings, embedding_indices
Reference week = 16. Forward weeks = 17..52.
Degraded app-week: present & (f1_ref - F1_true > 0.15), present = Ntrue>=30 & isfinite(f1_ref) & f1_ref>0.
"""
import sys, os, json
from pathlib import Path
import numpy as np

sys.path.insert(0, '.')
sys.path.insert(0, 'scripts')

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import networkx as nx

from data_utils.cesnet_labels import load_label_mapping

# ---------------------------------------------------------------- config
INFDIR = Path('results/inference_auditfix/week_16_vanilla_bs64')
CACHE = np.load('figs/isolation_w16/isolation_scores_cache.npz', allow_pickle=True)
FIGDIR = Path('figs/error_anatomy'); FIGDIR.mkdir(parents=True, exist_ok=True)
MDPATH = Path('results/critics/error_anatomy.md')

REF_WEEK = 16
FWD_WEEKS = list(range(17, 53))
LATE_WEEKS = [48, 49, 50]          # "late-year" destination breakdown window
FINAL_QUARTER = list(range(40, 53))
DEGRADE_THRESH = 0.15

name2idx, NCLS = load_label_mapping(Path('/home/anatbr/dataset/CESNET-TLS-Year22_v2'))
IDX2NAME = {v: k for k, v in name2idx.items()}
def nm(i): return IDX2NAME.get(int(i), f'app{i}')

def wk_path(w): return INFDIR / f'WEEK-2022-{w:02d}.npz'

# ---------------------------------------------------------------- load helpers
def load_week(w, need_emb=False):
    d = np.load(wk_path(w))
    keys = list(d.keys())
    sm = d['softmax'] if 'softmax' in keys else d['probs']
    out = dict(true=d['true_labels'], pred=d['pred_labels'], softmax=sm)
    if need_emb:
        out['emb'] = d['embeddings']
        out['emb_idx'] = d['embedding_indices']
    return out

# ---------------------------------------------------------------- degraded set
wn = CACHE['week_nums']; F1t = CACHE['F1_true']; f1ref = CACHE['f1_ref']; N = CACHE['Ntrue']
wk_row = {int(w): r for r, w in enumerate(wn)}

def is_present(app, w):
    r = wk_row[w]
    return (N[r, app] >= 30) and np.isfinite(f1ref[app]) and (f1ref[app] > 0)

def is_degraded(app, w):
    r = wk_row[w]
    return is_present(app, w) and ((f1ref[app] - F1t[r, app]) > DEGRADE_THRESH)

# rank apps by total degradation over forward weeks (severity = mean F1 drop while present)
sev = {}
for app in range(NCLS):
    if not (np.isfinite(f1ref[app]) and f1ref[app] > 0):
        continue
    drops = []
    for w in FWD_WEEKS:
        if is_present(app, w):
            r = wk_row[w]
            drops.append(f1ref[app] - F1t[r, app])
    if len(drops) >= 4 and np.mean(drops) > DEGRADE_THRESH:
        sev[app] = np.mean(drops)
DEGRADED_APPS = sorted(sev, key=lambda a: -sev[a])
print(f'[info] {len(DEGRADED_APPS)} degraded applications (mean fwd F1 drop > {DEGRADE_THRESH})')

# ---------------------------------------------------------------- destination matrices
# For each degraded app, accumulate over LATE_WEEKS the distribution of pred labels
# among flows whose TRUE label == app (i.e. where do the app's flows get predicted).
def dest_dist(app, weeks):
    counts = np.zeros(NCLS, dtype=np.int64)
    tot = 0
    for w in weeks:
        d = load_week(w)
        mask = d['true'] == app
        p = d['pred'][mask]
        if len(p):
            counts += np.bincount(p, minlength=NCLS)
            tot += len(p)
    return counts, tot

print('[info] computing late-week destination distributions...')
DEST = {}
for app in DEGRADED_APPS:
    c, tot = dest_dist(app, LATE_WEEKS)
    if tot >= 30:
        DEST[app] = (c, tot)

# collision classification: fraction of LOST flows going to a single other app
def collision_stats(app):
    c, tot = DEST[app]
    self_c = c[app]
    lost = tot - self_c
    if lost <= 0:
        return None
    off = c.copy(); off[app] = 0
    top = int(np.argmax(off))
    frac_top_of_lost = off[top] / lost
    return dict(tot=tot, self_frac=self_c / tot, lost=lost,
                top_dest=top, top_frac_of_lost=frac_top_of_lost,
                off=off)

COLL = {a: collision_stats(a) for a in DEST}
COLL = {a: v for a, v in COLL.items() if v is not None}

# ================================================================ FIGURE 1
def fig1_destination_breakdown():
    apps = [a for a in DEGRADED_APPS if a in COLL]
    apps = sorted(apps, key=lambda a: COLL[a]['self_frac'])[:]
    # take 10 biggest degraders (by severity) then order by self-frac
    big = sorted(sev, key=lambda a: -sev[a])
    big = [a for a in big if a in COLL][:10]
    big = sorted(big, key=lambda a: -COLL[a]['self_frac'])

    fig, ax = plt.subplots(figsize=(11, 6.5))
    ypos = np.arange(len(big))
    green = '#2ca02c'
    dest_palette = ['#1f77b4', '#ff7f0e', '#d62728', '#9467bd', '#8c564b']
    labels_seen = {}
    for yi, app in enumerate(big):
        c, tot = DEST[app]
        self_f = c[app] / tot
        off = c.copy(); off[app] = 0
        top4 = np.argsort(off)[::-1][:4]
        left = 0.0
        # self
        ax.barh(yi, self_f, left=left, color=green, edgecolor='white')
        left += self_f
        used = 0.0
        for k, dst in enumerate(top4):
            f = off[dst] / tot
            if f <= 0:
                continue
            ax.barh(yi, f, left=left, color=dest_palette[k], edgecolor='white')
            # label the destination inline
            if f > 0.04:
                ax.text(left + f / 2, yi, nm(dst), ha='center', va='center',
                        fontsize=7, color='white', rotation=0, clip_on=True)
            left += f; used += f
        other = 1.0 - self_f - used
        if other > 0.001:
            ax.barh(yi, other, left=left, color='#cccccc', edgecolor='white')
    ax.set_yticks(ypos)
    ax.set_yticklabels([f'{nm(a)}' for a in big], fontsize=9)
    ax.set_xlim(0, 1); ax.set_xlabel('fraction of application flows (weeks 48-50)')
    ax.set_title('Destination breakdown of the 10 biggest-degrading applications\n(green = correctly predicted as self; colored = top-4 named destination applications)')
    handles = [Patch(color=green, label='self (correct)'),
               Patch(color='#cccccc', label='other')]
    ax.legend(handles=handles, loc='lower right', fontsize=8, framealpha=0.9)
    ax.invert_yaxis()
    plt.tight_layout()
    for ext in ('png', 'pdf'):
        fig.savefig(FIGDIR / f'fig1_destination_breakdown.{ext}', dpi=200, bbox_inches='tight')
    plt.close(fig)
    return big

# ================================================================ FIGURE 2
def fig2_collision_network():
    # edges: source(drifted) -> dest, weight = fraction of source flows landing on dest
    # late-year avg (LATE_WEEKS aggregate already in DEST). threshold > 0.10, exclude self.
    G = nx.DiGraph()
    src_nodes = set()
    edges = []
    for app in DEGRADED_APPS:
        if app not in DEST:
            continue
        c, tot = DEST[app]
        for dst in range(NCLS):
            if dst == app:
                continue
            f = c[dst] / tot
            if f > 0.10:
                edges.append((app, dst, f))
                src_nodes.add(app)
    if not edges:
        print('[warn] no collision edges above threshold')
        return {}
    for s, d, f in edges:
        G.add_edge(nm(s), nm(d), weight=f)
    src_names = {nm(a) for a in src_nodes}
    pure_targets = set(G.nodes()) - src_names

    # count fan-in per target to find shared collision hubs
    fanin = {t: G.in_degree(t) for t in G.nodes()}

    pos = nx.spring_layout(G, k=1.4, iterations=200, seed=42)
    fig, ax = plt.subplots(figsize=(13, 10))
    node_colors = []
    node_sizes = []
    for node in G.nodes():
        if node in src_names:
            node_colors.append('#d62728')  # drifted source
        else:
            node_colors.append('#1f77b4')  # pure target
        node_sizes.append(300 + 400 * fanin[node])
    nx.draw_networkx_nodes(G, pos, node_color=node_colors, node_size=node_sizes,
                           alpha=0.9, ax=ax, edgecolors='black', linewidths=0.5)
    ews = [G[u][v]['weight'] for u, v in G.edges()]
    nx.draw_networkx_edges(G, pos, width=[1 + 5 * w for w in ews], alpha=0.5,
                           edge_color='#555555', arrows=True, arrowsize=14,
                           connectionstyle='arc3,rad=0.08', ax=ax, node_size=node_sizes)
    nx.draw_networkx_labels(G, pos, font_size=8, ax=ax)
    handles = [Patch(color='#d62728', label='drifted source application'),
               Patch(color='#1f77b4', label='pure target application (impostor recipient)')]
    ax.legend(handles=handles, loc='upper left', fontsize=9)
    ax.set_title('Collision network: drifted applications -> destinations\n(edge weight = fraction of source flows landing on destination, weeks 48-50; edges > 0.10)')
    ax.axis('off')
    plt.tight_layout()
    for ext in ('png', 'pdf'):
        fig.savefig(FIGDIR / f'fig2_collision_network.{ext}', dpi=200, bbox_inches='tight')
    plt.close(fig)
    # shared hubs: targets receiving from >1 source
    shared = {t: fanin[t] for t in pure_targets if fanin[t] > 1}
    return dict(n_edges=len(edges), n_src=len(src_names), shared_hubs=shared,
                target_names=sorted(pure_targets))

# ================================================================ FIGURE 3
def fig3_victim_precision(target_apps):
    # precision over weeks: correct / total-predicted-as-app; contrast with recall
    weeks = FWD_WEEKS
    prec = {a: [] for a in target_apps}
    rec = {a: [] for a in target_apps}
    for w in weeks:
        d = load_week(w)
        pred = d['pred']; true = d['true']
        for a in target_apps:
            pmask = pred == a
            tmask = true == a
            np_pred = pmask.sum(); nt = tmask.sum()
            tp = np.sum(pmask & tmask)
            prec[a].append(tp / np_pred if np_pred > 0 else np.nan)
            rec[a].append(tp / nt if nt > 0 else np.nan)
    ncol = 3
    nrow = int(np.ceil(len(target_apps) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.2 * ncol, 3.2 * nrow), squeeze=False)
    for k, a in enumerate(target_apps):
        ax = axes[k // ncol][k % ncol]
        ax.plot(weeks, prec[a], '-o', color='#d62728', ms=3, label='precision')
        ax.plot(weeks, rec[a], '-s', color='#1f77b4', ms=3, label='recall')
        ax.set_title(nm(a), fontsize=10)
        ax.set_ylim(0, 1.02); ax.set_xlabel('week'); ax.set_ylabel('score')
        ax.grid(alpha=0.3)
        if k == 0:
            ax.legend(fontsize=8, loc='lower left')
    for k in range(len(target_apps), nrow * ncol):
        axes[k // ncol][k % ncol].axis('off')
    fig.suptitle('Victim applications: precision erodes as drifted impostor flows arrive, recall holds',
                 fontsize=12, y=1.0)
    plt.tight_layout()
    for ext in ('png', 'pdf'):
        fig.savefig(FIGDIR / f'fig3_victim_precision.{ext}', dpi=200, bbox_inches='tight')
    plt.close(fig)
    return {nm(a): dict(prec=prec[a], rec=rec[a]) for a in target_apps}

# ================================================================ FIGURE 4
def fig4_confident_wrong():
    # max-softmax confidence on MISCLASSIFIED post-jump flows, per drifter.
    # Reported per-application (not pooled) because the confident-wrong signature
    # turns out to be application-specific: eset-edf lands on instagram with HIGH
    # confidence (traffic genuinely resembles the target), docker-registry lands on
    # adobe-cloud by argmax but with LOW peak confidence, eset-edtd scatters.
    drifters = [(56, 'eset-edf -> instagram (collision)', '#d62728'),
                (49, 'docker-registry -> adobe-cloud (collision)', '#ff7f0e'),
                (57, 'eset-edtd (scatter)', '#1f77b4')]
    post = FINAL_QUARTER
    def gather_conf(app):
        vals = []
        for w in post:
            d = load_week(w)
            m = (d['true'] == app) & (d['pred'] != app)
            if m.any():
                vals.append(d['softmax'][m].max(axis=1))
        return np.concatenate(vals) if vals else np.array([])

    fig, ax = plt.subplots(figsize=(9.5, 5.8))
    bins = np.linspace(0, 1, 41)
    stats = {}
    # collect first so we can size the y-axis before placing median labels
    collected = [(app, lab, color, gather_conf(app)) for app, lab, color in drifters]
    for app, lab, color, vals in collected:
        if len(vals):
            ax.hist(vals, bins=bins, density=True, alpha=0.4, color=color,
                    label=f'{lab}  (n={len(vals)})')
    ymax = ax.get_ylim()[1]
    ax.set_ylim(0, ymax * 1.05)
    med_ys = [0.62, 0.50, 0.38]   # staggered, below the legend to avoid overlap
    for (app, lab, color, vals), my in zip(collected, med_ys):
        if len(vals) == 0:
            continue
        med = float(np.median(vals))
        ax.axvline(med, color=color, ls='--', lw=2)
        ax.text(med + 0.01, ymax * my, f'median={med:.2f}', color=color,
                ha='left', va='center', fontsize=9,
                bbox=dict(fc='white', ec=color, alpha=0.95, pad=1.5))
        stats[nm(app)] = dict(median=med, frac_gt_0p7=float(np.mean(vals > 0.7)),
                              frac_gt_0p9=float(np.mean(vals > 0.9)), n=int(len(vals)))
    ax.set_xlabel('max-softmax confidence on misclassified post-jump flows')
    ax.set_ylabel('density')
    ax.set_title('Confident-wrong test (final quarter, weeks 40-52): the confident-wrong signature is application-specific.\n'
                 'eset-edf resembles instagram (confident); docker-registry lands on adobe-cloud by argmax only (diffuse); scatter is uncertain.')
    ax.legend(fontsize=8.5, loc='upper right')
    ax.grid(alpha=0.3)
    plt.tight_layout()
    for ext in ('png', 'pdf'):
        fig.savefig(FIGDIR / f'fig4_confident_wrong.{ext}', dpi=200, bbox_inches='tight')
    plt.close(fig)
    return stats

# ================================================================ FIGURE 5
def fig5_error_budget():
    # decompose macro-F1 loss (final quarter, all 180) into
    #  (a) recall loss on drifted apps (flows leave)
    #  (b) precision loss on victim apps (impostor flows arrive)
    #  (c) residual
    # Approach: per-app F1 = 2PR/(P+R). Reference F1 = f1_ref (week16).
    # Compute observed macro-F1 in final quarter, and two counterfactuals.
    weeks = FINAL_QUARTER
    # aggregate confusion over final quarter for all present apps
    tp = np.zeros(NCLS); fp = np.zeros(NCLS); fn = np.zeros(NCLS)
    present = np.zeros(NCLS, dtype=bool)
    for w in weeks:
        d = load_week(w)
        true = d['true']; pred = d['pred']
        for a in np.unique(true):
            present[a] = present[a] or True
        # vectorized confusion contributions
        # tp
        tpc = np.bincount(true[true == pred], minlength=NCLS)
        tp += tpc
        pc = np.bincount(pred, minlength=NCLS)   # predicted-as-a
        tc = np.bincount(true, minlength=NCLS)   # true-a
        fp += (pc - tpc)
        fn += (tc - tpc)
    # only apps with reference F1 and present in final quarter
    valid = np.array([np.isfinite(f1ref[a]) and f1ref[a] > 0 and (tp[a] + fn[a]) >= 30
                      for a in range(NCLS)])
    P = np.where((tp + fp) > 0, tp / (tp + fp), 0.0)
    R = np.where((tp + fn) > 0, tp / (tp + fn), 0.0)
    F1obs = np.where((P + R) > 0, 2 * P * R / (P + R), 0.0)
    F1ref = f1ref.copy()

    idx = np.where(valid)[0]
    macro_ref = F1ref[idx].mean()
    macro_obs = F1obs[idx].mean()
    total_loss = macro_ref - macro_obs

    # counterfactual A: fix recall to reference-level (use R_ref implied). We only have
    # ref F1, not ref P/R separately; approximate ref P=R=f1_ref (balanced) is too strong.
    # Better decomposition: per app, loss = f1ref - f1obs. Attribute each app's loss to
    # recall-drop (flows leaving) if its recall fell most, precision-drop (impostors) if
    # its precision fell most. Use reference recall/precision proxy = f1ref for both.
    # Cleaner: compute, per app, delta_from_recall and delta_from_precision holding the
    # other at observed, relative to a balanced reference.
    #   f1(P,R). ref point (f1ref,f1ref). Move R obs->ref keeping P=Pobs => recall_gain.
    #   Move P obs->ref keeping R=Robs => precision_gain.
    def f1(p, r):
        return np.where((p + r) > 0, 2 * p * r / (p + r), 0.0)
    Rref = F1ref; Pref = F1ref  # balanced reference proxy
    gain_recall = f1(P, Rref) - f1(P, R)      # improvement if recall restored
    gain_prec = f1(Pref, R) - f1(P, R)        # improvement if precision restored
    a_recall = gain_recall[idx].clip(min=0).sum() / len(idx)
    b_prec = gain_prec[idx].clip(min=0).sum() / len(idx)
    residual = total_loss - a_recall - b_prec

    fig, ax = plt.subplots(figsize=(8, 5.5))
    comps = [('recall loss\n(drifted flows leave)', a_recall, '#1f77b4'),
             ('precision loss\n(impostor flows arrive)', b_prec, '#d62728'),
             ('residual', max(residual, 0.0), '#999999')]
    # waterfall
    running = macro_ref
    xs = ['reference\nmacro-F1']
    ax.bar(0, macro_ref, color='#2ca02c', width=0.6)
    ax.text(0, macro_ref + 0.01, f'{macro_ref:.3f}', ha='center', fontsize=9)
    for k, (lab, val, col) in enumerate(comps, start=1):
        ax.bar(k, val, bottom=running - val, color=col, width=0.6)
        ax.text(k, running - val / 2, f'-{val:.3f}', ha='center', va='center',
                fontsize=8, color='white')
        xs.append(lab)
        running -= val
    ax.bar(len(comps) + 1, macro_obs, color='#8c564b', width=0.6)
    ax.text(len(comps) + 1, macro_obs + 0.01, f'{macro_obs:.3f}', ha='center', fontsize=9)
    xs.append('observed\nmacro-F1')
    ax.set_xticks(range(len(xs))); ax.set_xticklabels(xs, fontsize=8)
    ax.set_ylabel('macro-F1 (all 180 applications)')
    ax.set_title('Error budget: what causes the macro-F1 loss (final quarter, weeks 40-52)')
    ax.set_ylim(0, macro_ref * 1.15)
    ax.grid(alpha=0.3, axis='y')
    plt.tight_layout()
    for ext in ('png', 'pdf'):
        fig.savefig(FIGDIR / f'fig5_error_budget.{ext}', dpi=200, bbox_inches='tight')
    plt.close(fig)
    return dict(macro_ref=float(macro_ref), macro_obs=float(macro_obs),
                total_loss=float(total_loss), recall_loss=float(a_recall),
                precision_loss=float(b_prec), residual=float(residual),
                n_apps=int(len(idx)))

# ================================================================ FIGURE 6
def fig6_embedding_collision():
    # one clean case: eset-edf(56) -> instagram(87)
    src = 56; dst = 87
    # reference centroids from week 16 embeddings
    ref = load_week(REF_WEEK, need_emb=True)
    r_true = ref['true'][ref['emb_idx']]
    def centroid(true_arr, emb, app):
        m = true_arr == app
        return emb[m].mean(axis=0) if m.sum() >= 5 else None
    c_src = centroid(r_true, ref['emb'], src)
    c_dst = centroid(r_true, ref['emb'], dst)
    if c_src is None or c_dst is None:
        print('[warn] missing reference centroid for fig6')
        return {}
    weeks = FWD_WEEKS
    d_own = []; d_dst = []
    for w in weeks:
        d = load_week(w, need_emb=True)
        t = d['true'][d['emb_idx']]
        m = t == src
        if m.sum() >= 5:
            mean_emb = d['emb'][m].mean(axis=0)
            d_own.append(np.linalg.norm(mean_emb - c_src))
            d_dst.append(np.linalg.norm(mean_emb - c_dst))
        else:
            d_own.append(np.nan); d_dst.append(np.nan)
    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.plot(weeks, d_own, '-o', color='#d62728', ms=4, label=f'distance to OWN reference centroid ({nm(src)})')
    ax.plot(weeks, d_dst, '-s', color='#1f77b4', ms=4, label=f'distance to DESTINATION reference centroid ({nm(dst)})')
    ax.set_xlabel('week'); ax.set_ylabel('mean embedding L2 distance')
    ax.set_title(f'Literal teleport: {nm(src)} embedding moves away from its own region toward {nm(dst)}')
    ax.legend(fontsize=9); ax.grid(alpha=0.3)
    plt.tight_layout()
    for ext in ('png', 'pdf'):
        fig.savefig(FIGDIR / f'fig6_embedding_collision.{ext}', dpi=200, bbox_inches='tight')
    plt.close(fig)
    return dict(src=nm(src), dst=nm(dst),
                d_own=[None if np.isnan(x) else float(x) for x in d_own],
                d_dst=[None if np.isnan(x) else float(x) for x in d_dst])

# ---------------------------------------------------------------- collision/scatter fraction
def collision_scatter_summary():
    coll_apps = []; scat_apps = []
    for a, v in COLL.items():
        if v['top_frac_of_lost'] >= 0.40:
            coll_apps.append((a, v['top_dest'], v['top_frac_of_lost']))
        else:
            scat_apps.append((a, v['top_frac_of_lost']))
    n = len(COLL)
    # do collisions cluster? group by top_dest
    from collections import Counter
    dest_counter = Counter(td for _, td, _ in coll_apps)
    shared = {nm(td): [nm(a) for a, d2, _ in coll_apps if d2 == td]
              for td, cnt in dest_counter.items() if cnt > 1}
    return dict(n_degraded_with_dest=n,
                n_collision=len(coll_apps), n_scatter=len(scat_apps),
                frac_collision=len(coll_apps) / n if n else 0.0,
                collision_list=[(nm(a), nm(td), round(f, 3)) for a, td, f in coll_apps],
                scatter_list=[(nm(a), round(f, 3)) for a, f in scat_apps],
                shared_targets=shared)

# ================================================================ main
def main():
    print('[fig1] destination breakdown'); big = fig1_destination_breakdown()
    print('[fig2] collision network'); net = fig2_collision_network()
    # top collision destinations across degraded apps.
    # Rank deterministically by (number of distinct drifters that collide into it,
    # total impostor flow volume it receives), so victim selection is reproducible.
    from collections import defaultdict
    fanin = defaultdict(int); impostor_vol = defaultdict(float)
    for a, v in COLL.items():
        if v['top_frac_of_lost'] >= 0.40:
            fanin[v['top_dest']] += 1
            impostor_vol[v['top_dest']] += v['off'][v['top_dest']]
    ranked = sorted(fanin.keys(),
                    key=lambda t: (-fanin[t], -impostor_vol[t], t))
    targets = [t for t in ranked if np.isfinite(f1ref[t]) and f1ref[t] > 0][:6]
    if len(targets) < 4:
        for t in [name2idx[x] for x in net.get('target_names', []) if x in name2idx]:
            if t not in targets and np.isfinite(f1ref[t]) and f1ref[t] > 0:
                targets.append(t)
            if len(targets) >= 6:
                break
    print('[fig3] victim precision, targets:', [nm(t) for t in targets])
    victims = fig3_victim_precision(targets)
    print('[fig4] confident-wrong'); cw = fig4_confident_wrong()
    print('[fig5] error budget'); eb = fig5_error_budget()
    print('[fig6] embedding collision'); ec = fig6_embedding_collision()
    cs = collision_scatter_summary()

    summary = dict(degraded_apps=[nm(a) for a in DEGRADED_APPS],
                   fig1_apps=[nm(a) for a in big], network=net,
                   victims=[nm(t) for t in targets], confident_wrong=cw,
                   error_budget=eb, embedding=ec, collision_scatter=cs)
    with open('results/critics/error_anatomy_data.json', 'w') as f:
        json.dump(summary, f, indent=2, default=str)
        f.flush()
        os.fsync(f.fileno())
    os.sync()
    print('[done] wrote results/critics/error_anatomy_data.json')
    return summary

if __name__ == '__main__':
    main()
