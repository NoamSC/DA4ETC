#!/usr/bin/env python
"""MEDIC targeting study: does putting part of the weekly lab-recording budget on applications that just changed beat
recording every application equally?

Same protocol as lab_labels_grid (dense pool, sessions client x ASN x day, lag 1, GPU last-layer refit, F1 under every
head prior incl. the frozen week-16 prior); same nominal budget T = 180 x K x S per recording week. Only the split of T
over apps changes (lab_labels_grid.select with split 'bbse' reads per-week weights from ctx.pi_bbse; we put ours there):
  equal          K x S per app (control: must reproduce points_dense_gpu all_equal_..._mp exactly)
  oracle         share beta equal, 1 - beta over the apps whose gated step (paper rule, p1) happened in a week <= u
                 (hindsight upper bound for any jump detector)
  oracle_recent  as oracle, but an app is boosted only in its step week and the 3 weeks after
  shift          label-free: flags F_v = top-M apps by |log ratio| of the frozen model's predicted share in week v vs the
                 mean of weeks v-2, v-1 (pseudo-count 5 flows); boosted in week u = union of F_v, v = u-3..u
  drift          label-free: boosted = top-2M apps by |log ratio| of predicted share in week u vs week 16
--stress frozen_client | other_asn (lab realism, equal split): the lab keeps recording the clients it used in week 16 / never
reaches the app's main server network (lab_labels.record_app stress modes). --fallback (fair lab): every app stays recorded;
frozen_client: flows the frozen client cannot supply come from a normal session (a lab replaces a device that no longer runs
the app); other_asn: the main network is excluded only when >= 10% of the app's flows that week are on other networks.
--by_sessions: a boosted app's extra labels come as extra sessions of K flows (sessions = round(n / K)), not as more
flows from one session (sessions beat volume, NUMBERS R3); equal is unchanged (n = K -> 1 session).
Network heads on the same recordings (--net, via lab_labels_nettrain.run): ft (all layers), or block = only the post-fusion
MLP + classifier train (mlp_shared, classifier; the CNN / flow-stat branches and their BatchNorm statistics stay at the source).
--schedule even|tv|conf|oracle|weekly --n_rec n (WHEN to record, equal split over all apps, same K): n recording weeks out of
weeks 17-51 (week 52 serves no scored week), scored on every week 17-52 (whole year) and on FQ 41-52. even = every 36/n weeks
from week 17 (= the --interval points: n 18/9/5 = every 2/4/8 weeks); tv / conf = week 17 + the n-1 weeks with the largest label-free
change of the predicted app mix (total variation vs the previous two weeks) / drop of the mean max-softmax (p16_detector.json;
picked with the whole year's scores in view, so an upper bound for any trigger on that score); oracle = week 17 + the n-1 weeks holding the most gated steps
(hindsight; ties by the score); weekly = every week (n 36); causal = week 17 + the weeks the p16 trigger fires (mean max-softmax
drop above the largest pre-deployment drop; no look-ahead); p26energy / p26cred = the same causal rule on the
weekly energy / conformal-credibility score of scripts/anatomy/p26_detector_baselines.py; random --draw d = week 17 + n-1 random weeks (chance baseline for
any WHEN rule; the summary pools the draws, rec_weeks shown = the first draw's). Same recordings per recording week (K flows x 1 session per app).
RUN:  python scripts/analysis/medic_target.py --rules equal,oracle --K 5 --seeds 0,1,2 [--beta 0.5 --M 18] [--net ft|block]
      python scripts/analysis/medic_target.py --schedule score --n_rec 9 --K 5 --seeds 0,1,2
      python scripts/analysis/medic_target.py --summary
OUT:  results/critics_repro/lab_labels/points_medic/<rule>_b<beta>_M<M>__<grid point id>.json (--schedule: <grid point id
      with _sch<name><n>>.json),
      results/critics_repro/lab_labels/points_medic_net/<method>__<same id>.json,
      results/critics_repro/lab_labels/medic_target_summary.json (--summary: FQ by rule/K, detector precision/recall)
"""
import argparse
import glob
import json
import os
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts/analysis'))
sys.path.insert(0, str(ROOT / 'scripts/anatomy'))
import lab_labels_grid as G                                           # noqa: E402 (sets env + paths)

OUT = G.BASE / 'points_medic'
SUMMARY = G.BASE / 'medic_target_summary.json'
N, PSEUDO, PERSIST = G.N, 5.0, 4
RULES = ('equal', 'oracle', 'oracle_recent', 'shift', 'drift')
RECORD = G.LL.record_app


def oracle_steps():
    """app -> step week for degraded apps with a gated step (TLS, week-16 source; p1 / NUMBERS A1 population)."""
    from anat_common import fit_all, gate_steps
    from a3_anatomy_robustness import from_cache
    W, F1, Nt, ref = from_cache('figs_repro/isolation_scores_cache.npz', 17)
    fits = gate_steps(fit_all(W, F1, Nt, ref))
    return {c: r['step_week'] for c, r in fits.items() if r['drop'] > 0.15 and r['step_wins']}


def pred_share(ctx, w):
    return np.bincount(ctx.pred_pool[w], minlength=N).astype(float)


def log_ratio(a, b):
    return np.abs(np.log((a + PSEUDO) / (a.sum() + PSEUDO * N)) - np.log((b + PSEUDO) / (b.sum() + PSEUDO * N)))


def boosted_sets(ctx, rule, M, steps):
    weeks = G.ALL_WEEKS
    if rule == 'equal':
        return {u: np.empty(0, np.int64) for u in weeks}
    if rule in ('oracle', 'oracle_recent'):
        hi = 10 ** 6 if rule == 'oracle' else PERSIST - 1
        return {u: np.array(sorted(c for c, t in steps.items() if t <= u <= t + hi), np.int64) for u in weeks}
    cnt = {w: pred_share(ctx, w) for w in [G.REF] + weeks}
    if rule == 'drift':
        return {u: np.argsort(-log_ratio(cnt[u], cnt[G.REF]), kind='stable')[:2 * M] for u in weeks}
    flags = {}
    for v in weeks:                                                     # shift
        prev = [cnt[x] for x in (v - 2, v - 1) if x in cnt]
        flags[v] = np.argsort(-log_ratio(cnt[v], np.mean(prev, 0)), kind='stable')[:M]
    return {u: np.unique(np.concatenate([flags[v] for v in range(u - PERSIST + 1, u + 1) if v in flags])) for u in weeks}


def weights(boost, beta):
    out = {}
    for u, b in boost.items():
        w = np.full(N, (beta if len(b) else 1.0) / N)
        if len(b):
            w[b] += (1 - beta) / len(b)
        out[u] = w
    return out


def record_fallback(m, c, n, S, lim, rng, stress=None, frozen_anchors=None):
    if stress == 'other_asn':
        pool = m.by_class.get(int(c))
        if pool is None or len(pool) == 0:
            return RECORD(m, c, n, S, lim, rng)
        _, cnt = np.unique(m.fields(pool)['asn'], return_counts=True)
        return RECORD(m, c, n, S, lim, rng, stress='other_asn' if 1 - cnt.max() / cnt.sum() >= 0.10 else None)
    rows, lg = RECORD(m, c, n, S, lim, rng, stress=stress, frozen_anchors=frozen_anchors)
    if stress == 'frozen_client' and len(rows) < n:
        more, lg2 = RECORD(m, c, n - len(rows), S, lim, rng)
        rows = np.unique(np.concatenate([rows, more]))
        lg['sessions'] = [s for s in lg['sessions'] if not s['missing']] + lg2['sessions']
        lg['no_flows'] = lg2['no_flows']
    return rows, lg


def run(a):
    steps = oracle_steps()
    ctx = G.Ctx(pool='dense')
    tag = ('_ss' if a.by_sessions else '') + ('_fb' if a.fallback else '')
    if a.fallback:
        G.LL.record_app = record_fallback
    for rule in a.rules.split(','):
        boost = boosted_sets(ctx, rule, a.M, steps)
        ctx.pi_bbse = weights(boost, a.beta)
        for K in [int(k) for k in a.K.split(',')]:
            if a.by_sessions:
                G.LL.record_app = lambda m, c, n, S, *x, _f=RECORD, _K=K, **kw: _f(m, c, n, max(S, round(n / _K)), *x, **kw)
            for seed in [int(s) for s in a.seeds.split(',')]:
                cfg = dict(G.DEFAULT, tau=None, split='bbse', K=K, multiprior=True, medic_rule=rule, beta=a.beta, M=a.M,
                           by_sessions=a.by_sessions, stress=a.stress)
                pid = f'{rule}{tag}_b{a.beta}_M{a.M}__' + G.point_id(dict(cfg, split='equal'), seed)
                if (OUT / f'{pid}.json').exists():
                    continue
                o = G.run_point(ctx, pid, dict(cfg=cfg, seed=seed), G.FQ_WEEKS, a.n_jobs, OUT, 'gpu')
                print(f"  {rule} K={K} s{seed}: frozen-prior FQ {o['fq_by_prior']['w16_frozen']:.4f}, "
                      f"mean boosted apps {np.mean([len(boost[u]) for u in G.ALL_WEEKS]):.1f}", flush=True)


EVEN_I = {18: 2, 9: 4, 5: 8, 36: 1}
P16 = ROOT / 'results/anatomy/paper/p16_detector.json'


def schedule(name, n):
    wd = json.load(open(P16))['tls']['when']
    wk = [int(w) for w in wd['weeks']]
    tv, ns = dict(zip(wk, wd['tv' if name != 'conf' else 'conf_drop'])), dict(zip(wk, wd['n_steps']))
    cand = [u for u in wk if 18 <= u <= 51]
    if name in ('even', 'weekly'):
        return [u for u in G.ALL_WEEKS if (u - 17) % EVEN_I[n] == 0 and u <= 51]
    if name == 'causal':                         # p16 trigger: conf drop above the largest pre-deployment drop
        return [17] + [int(w) for w in json.load(open(P16))['tls']['trigger']['fired'] if 17 < int(w) <= 51]
    if name.startswith('p26'):                   # same causal rule on a stronger weekly score (p26energy / p26cred; N32)
        P26 = ROOT / 'results/anatomy/paper/p26_detector_baselines.json'
        return [17] + [int(w) for w in json.load(open(P26))['tls']['weekly'][name[3:]]['trigger']['fired'] if 17 < int(w) <= 51]
    if name.startswith('random'):                # chance baseline for any WHEN rule: week 17 + n-1 random weeks (draw d)
        rng = np.random.default_rng([4242, n, int(name[len('random'):] or 0)])
        return sorted([17] + rng.choice(cand, n - 1, replace=False).tolist())
    key = (lambda u: (-tv[u],)) if name in ('tv', 'conf') else (lambda u: (-ns[u], -tv[u]))
    return sorted([17] + sorted(cand, key=key)[:n - 1])


def run_sched(a):
    ctx = G.Ctx(pool='dense')
    for K in [int(k) for k in a.K.split(',')]:
        nm = a.schedule + (str(a.draw) if a.schedule == 'random' else '')
        rw = schedule(nm, a.n_rec)
        tag = f'random{a.n_rec}d{a.draw}' if a.schedule == 'random' else f'{a.schedule}{a.n_rec}'
        for seed in [int(s) for s in a.seeds.split(',')]:
            cfg = dict(G.DEFAULT, tau=None, K=K, multiprior=True, rec_weeks=[int(u) for u in rw], sched=tag)
            pid = G.point_id(cfg, seed)
            if (OUT / f'{pid}.json').exists():
                continue
            o = G.run_point(ctx, pid, dict(cfg=cfg, seed=seed), G.ALL_WEEKS, a.n_jobs, OUT, 'gpu')
            print(f"  {a.schedule}{a.n_rec} K={K} s{seed} weeks {rw}: FQ {o['fq_by_prior']['w16_frozen']:.4f} "
                  f"whole {np.mean([o['per_week_by_prior'][str(w)]['w16_frozen'] for w in G.ALL_WEEKS]):.4f}", flush=True)


BLOCK = ('mlp_shared', 'classifier')


def run_net(a):
    import torch
    import lab_labels_nettrain as NT
    NT.OUT = G.BASE / 'points_medic_net'
    NT.HP['block'] = dict(lr=1e-3, epochs=8, patience=3)
    NT.BASE_HP['block'] = dict(NT.HP['block'])
    src_load = NT.load_source

    def load_block(device):
        m = src_load(device)
        for n, prm in m.named_parameters():
            prm.requires_grad = n.startswith(BLOCK)
        base_train = m.train

        def train(mode=True):                      # frozen branches keep their source BatchNorm statistics
            base_train(mode)
            for n, mod in m.named_modules():
                if isinstance(mod, torch.nn.BatchNorm1d) and not n.startswith(BLOCK):
                    mod.eval()
            return m
        m.train = train
        return m

    steps = oracle_steps()
    for rule in a.rules.split(','):
        class Ctx(G.Ctx):
            def __init__(self, **kw):
                super().__init__(**kw)
                self.pi_bbse = weights(boosted_sets(self, rule, a.M, steps), a.beta)
        G.Ctx = Ctx
        NT.load_source = load_block if a.net == 'block' else src_load
        for K in [int(k) for k in a.K.split(',')]:
            for seed in [int(s) for s in a.seeds.split(',')]:
                cfg = dict(G.DEFAULT, tau=None, split='bbse', K=K, multiprior=True, medic_rule=rule, beta=a.beta, M=a.M)
                pid = f'{rule}_b{a.beta}_M{a.M}__' + G.point_id(dict(cfg, split='equal'), seed)
                G.build_grid = lambda: {pid: dict(cfg=cfg, seed=seed)}   # noqa: B023 (used inside NT.run below)
                NT.run(a.net, pid, G.FQ_WEEKS, 'cuda')


def summary(a):
    steps = oracle_steps()
    ctx = G.Ctx(pool='dense')
    det = {}
    for rule in ('shift', 'drift'):
        b = boosted_sets(ctx, rule, a.M, steps)
        o = boosted_sets(ctx, 'oracle_recent', a.M, steps)
        tp = [len(set(b[u]) & set(o[u])) for u in G.ALL_WEEKS]
        det[rule] = dict(mean_boosted=float(np.mean([len(b[u]) for u in G.ALL_WEEKS])),
                         precision_vs_recent_steps=float(sum(tp) / max(1, sum(len(b[u]) for u in G.ALL_WEEKS))),
                         recall_of_recent_steps=float(sum(tp) / max(1, sum(len(o[u]) for u in G.ALL_WEEKS))))
    rows = {}
    sched = {}
    for f in sorted(glob.glob(str(OUT / '*_sch*.json'))):
        d = json.load(open(f))
        name = re.search(r'_K(\d+)_.*_sch(\w+?)_s\d+$', Path(f).stem)
        r = sched.setdefault(re.sub(r'd[0-9]+$', '', name.group(2)) + f'_K{name.group(1)}', dict(rec_weeks=d['config']['rec_weeks'], seeds=[], fq=[],
                                                                       whole=[], labels_per_week=[]))
        pw = d['per_week_by_prior']
        r['seeds'].append(d['seed'])
        r['fq'].append(d['fq_by_prior']['w16_frozen'])
        r['whole'].append(float(np.mean([pw[str(w)]['w16_frozen'] for w in G.ALL_WEEKS])))
        r['labels_per_week'].append(d['labels_per_week'])
    for r in sched.values():
        r.update(mean_fq=float(np.mean(r['fq'])), mean_whole=float(np.mean(r['whole'])))
    for f in sorted(glob.glob(str(OUT / '*.json'))):
        if '_sch' in Path(f).stem:
            continue
        d = json.load(open(f))
        m = re.match(r'(\w+?)_b([\d.]+)_M(\d+)__.*_K(\d+)_S(\d+)_.*_s(\d+)$', Path(f).stem)
        key = f'{m.group(1)}_b{m.group(2)}_M{m.group(3)}_K{m.group(4)}_S{m.group(5)}'
        r = rows.setdefault(key, dict(seeds=[], fq_frozen=[], fq_none=[], labels_per_week=[], apps_recorded=[], pct_widened=[]))
        r['seeds'].append(int(m.group(6)))
        r['fq_frozen'].append(d['fq_by_prior']['w16_frozen'])
        r['fq_none'].append(d['fq_by_prior']['none'])
        r['labels_per_week'].append(d['labels_per_week'])
        r['apps_recorded'].append(d['apps_recorded_per_week'])
        r['pct_widened'].append(d['pct_sessions_widened'])
    for key, r in rows.items():
        K, S = re.search(r'_K(\d+)_S(\d+)$', key).groups()
        ref = G.BASE / 'points_dense_gpu' / f'all_equal_K{K}_S{S}_I1_L1_client-asn-day_none_shipped_gnone_mp_s{{}}.json'
        base = [json.load(open(str(ref).format(s)))['fq_by_prior']['w16_frozen'] for s in r['seeds']
                if Path(str(ref).format(s)).exists()]
        r['mean_fq_frozen'] = float(np.mean(r['fq_frozen']))
        if len(base) == len(r['seeds']):
            d = np.array(r['fq_frozen']) - np.array(base)
            r['delta_vs_equal_per_seed'] = d.tolist()
            r['mean_delta_vs_equal'] = float(d.mean())
    out = dict(n_oracle_step_apps=len(steps), detector=det, rows=rows, schedules=sched)
    SUMMARY.write_text(json.dumps(out, indent=1))
    print(json.dumps(det, indent=1))
    for key in sorted(rows):
        r = rows[key]
        print(f"{key:40s} n={len(r['seeds'])} FQ {r['mean_fq_frozen']:.4f} d_vs_equal {r.get('mean_delta_vs_equal', float('nan')):+.4f} "
              f"lab/wk {np.mean(r['labels_per_week']):.0f} widened {np.mean(r['pct_widened']):.0f}%")
    for key in sorted(sched):
        r = sched[key]
        print(f"{key:20s} n={len(r['seeds'])} FQ {r['mean_fq']:.4f} whole {r['mean_whole']:.4f} lab/wk {np.mean(r['labels_per_week']):.0f} "
              f"weeks {r['rec_weeks']}")


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--rules', default='equal')
    ap.add_argument('--K', default='5')
    ap.add_argument('--seeds', default='0')
    ap.add_argument('--beta', type=float, default=0.5)
    ap.add_argument('--M', type=int, default=18)
    ap.add_argument('--n_jobs', type=int, default=1)
    ap.add_argument('--net', choices=['ft', 'block'])
    ap.add_argument('--by_sessions', action='store_true')
    ap.add_argument('--stress', default='none', choices=['none', 'frozen_client', 'other_asn'])
    ap.add_argument('--fallback', action='store_true')
    ap.add_argument('--summary', action='store_true')
    ap.add_argument('--schedule', choices=['even', 'tv', 'conf', 'oracle', 'weekly', 'causal', 'random', 'p26energy', 'p26cred'])
    ap.add_argument('--draw', type=int, default=0, help='--schedule random: draw index')
    ap.add_argument('--n_rec', type=int, default=9)
    a = ap.parse_args()
    summary(a) if a.summary else run_sched(a) if a.schedule else run_net(a) if a.net else run(a)
