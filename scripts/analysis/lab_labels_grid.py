#!/usr/bin/env python
"""Lab-labels study, Phase 2: MEDIC repair with labels a lab could actually get.

Labels come only from recording sessions of known apps (scripts/analysis/lab_labels.py).
Everything else follows the shipped protocol: week-16 source (new multimodal backbone,
results/inference/cesnet_mm_repro_w16_vanilla), cold balanced LR head refit every week
on source (150/app cap) + accumulated recordings, FQ = weeks 41-52, whole = 17-52,
all-180 macro-F1 (jr.macro_f1_all).

Scopes
  all       : every app is recorded (skipped only if it has no flows); head = shipped
              all-apps head (rc.fit_eval_lr: balanced LR, no prior correction).
  degraded  : apps flagged by the LABEL-FREE detector R_rlls[u,c] > tau (NaN = region
              with too few PREDICTED flows = not flagged); fixed K per session; head =
              shipped degraded-apps head (balanced LR + BBSE current-week prior,
              tau0p22_K2_ablation_repro.medic_worker_bbseprior).
Splits (same nominal total T = n_apps x K x S; all: n_apps = 180, degraded: n_flagged)
  equal | bbse (prop. to the BBSE estimate of week u, label-free) | w16 (prop. to the
  week-16 true distribution, a source-side quantity).
gates='shipped' (degraded only) reproduces the OLD leaky decisions for comparison:
  flags = count-matched BBSE panel (Ntrue>=30 candidates, hindsight threshold); as in
  repair_core, the >=15-true-flow gate and shot size min(K, max(5, n_true-10)) apply only
  to lag-0 current-week shots, while bank shots for later weeks are min(K, n), ungated.
lag L: the head for week w uses recordings from weeks <= w-L. lag 0 holds the week-w
  recordings out of week-w evaluation (shipped convention); lag >= 1 evaluates on all
  rows of week w.

MODES
  --build_cache            write float32 .npy caches of emb/lab/pred per week (once)
  --plan  [--ntasks N]     enumerate the grid, run the (cheap) selection for every point,
                           estimate fit cost, assign points to N array tasks (LPT)
  --task i                 run the points assigned to task i (skip existing JSONs)
  --quick                  timing run on eval weeks 30,36,42,48 for a few configs
  --point ID               run one point (debug)

OUT: results/critics_repro/lab_labels/points/<id>.json  (one record per grid point x seed)
"""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts/analysis'))
sys.path.insert(0, str(ROOT / 'scripts/viz'))
os.environ.setdefault('REPAIR_INF_DIR', str(ROOT / 'results/inference/cesnet_mm_repro_w16_vanilla'))
os.environ.setdefault('JR_REF_WEEK', '16')
os.environ.setdefault('JR_PANEL', str(ROOT / 'figs_repro/isolation_scores_cache.npz'))
os.environ.setdefault('MEDIC_EST_CACHE', str(ROOT / 'figs_repro/estimator_variants_cache.npz'))
os.environ.setdefault('CESNET_NORM_STATS', 'normalization_stats_clipmask.npz')

import warnings                                     # noqa: E402
warnings.filterwarnings('ignore')
import numpy as np                                  # noqa: E402
from joblib import Parallel, delayed                # noqa: E402

import lab_labels as LL                             # noqa: E402

INF_DIR = Path(os.environ['REPAIR_INF_DIR'])
BASE = ROOT / 'results/critics_repro/lab_labels'
META_DIR = BASE / 'meta'
CACHE_DIR = BASE / 'emb_cache'
PT_DIR = BASE / 'points'
PLAN = BASE / 'plan.json'
DENSE_DIR = ROOT / 'results/inference/cesnet_mm_repro_w16_fullemb'   # all-row embeddings
META_FULL_DIR = BASE / 'meta_full'

N = 180
REF = 16
FQ_START = 41
ALL_WEEKS = list(range(17, 53))
FQ_WEEKS = list(range(41, 53))
QUICK_WEEKS = [30, 36, 42, 48]
HEAD_CAP = 150
MAXIT = 200
SRC_SEED = {'all': 1, 'degraded': 42}       # shipped source-cap seeds (FP / rc._source_rows)
STATIC_FQ, RETRAIN_FQ = 0.62462, 0.93495    # paper anchors (gap-closed)

DEFAULT = dict(scope='all', split='equal', K=5, S=1, interval=1, lag=1,
               limits='client+asn+day', tau=0.0094, stress='none', head='shipped',
               gates='none')
K_LIST = [1, 2, 3, 5, 10, 25, 50, 100, 250, 1000]
S_LIST = [1, 2, 4, 8]
I_LIST = [1, 2, 4, 8]
LAG_LIST = [0, 1, 2]
LIM_LIST = ['none', 'client', 'client+asn', 'client+asn+day']
TAU_LIST = [0.0094, 0.018, 0.05, 0.10, 0.15, 0.22]   # 0.0094 main = new-backbone self-null
                                                   # (lab_labels_tau.py); 0.018 = old-backbone null
STRESS_LIST = ['frozen_client', 'other_asn']
K_MAX = 1_000_000          # 'K = max': a session takes every flow its widest allowed cell holds
SPLITS = ['equal', 'bbse', 'w16']


# ----------------------------------------------------------------------------- grid
def point_id(cfg, seed):
    c = cfg
    s = (f"{c['scope']}_{c['split']}_K{c['K']}_S{c['S']}_I{c['interval']}_L{c['lag']}_"
         f"{c['limits'].replace('+', '-')}_{c['stress']}_{c['head']}_g{c['gates']}")
    if c['scope'] == 'degraded':
        s += f"_t{c['tau']}"
    if c.get('holdout'):                     # optional key: absent in every older point id
        s += '_ho'
    if c.get('maxit', MAXIT) != MAXIT:       # optional key: head iteration cap (default 200)
        s += f"_it{c['maxit']}"
    if c.get('multiprior'):                  # optional key: one fit, F1 under every head prior
        s += '_mp'
    if c.get('select', 'lab') != 'lab':      # optional keys (item 4): published selections
        s += f"_sel{c['select']}_B{c.get('budget', 900)}"
    if c.get('flags'):
        s += f"_fl{c['flags']}"
    if c.get('window'):                      # item 3 recipe ablations (optional keys)
        s += f"_win{c['window']}"
    if c.get('warm'):
        s += '_warm'
    if c.get('src_cap', HEAD_CAP) != HEAD_CAP:
        s += f"_cap{c['src_cap']}"
    if c.get('sched'):                       # optional key: named recording schedule (medic_target --schedule)
        s += f"_sch{c['sched']}"
    return f'{s}_s{seed}'


def build_grid():
    pts = {}

    def add(cfg, sweep, n_seeds=3):
        for seed in range(n_seeds):
            pid = point_id(cfg, seed)
            if pid not in pts:
                pts[pid] = dict(cfg=dict(cfg), seed=seed, sweeps=[])
            if sweep not in pts[pid]['sweeps']:
                pts[pid]['sweeps'].append(sweep)

    for scope in ('all', 'degraded'):
        for split in SPLITS:
            base = dict(DEFAULT, scope=scope, split=split)
            if scope == 'all':
                base.pop('tau')
                base['tau'] = None
            add(base, 'default', n_seeds=5)
            for K in K_LIST:
                add(dict(base, K=K), 'K')
            for S in S_LIST:
                add(dict(base, S=S), 'S')
            if scope == 'all':
                for I in I_LIST:
                    add(dict(base, interval=I), 'interval')
            for L in LAG_LIST:
                add(dict(base, lag=L), 'lag')
            for lim in LIM_LIST:
                add(dict(base, limits=lim), 'limits')
            if scope == 'degraded':
                for t in TAU_LIST:
                    add(dict(base, tau=t), 'tau')
            for st in STRESS_LIST:
                add(dict(base, stress=st), 'stress')
            for K in K_LIST:
                for S in S_LIST:
                    add(dict(base, K=K, S=S), 'KxS')
            if scope == 'all':
                for K in K_LIST:
                    for I in I_LIST:
                        add(dict(base, K=K, interval=I), 'KxI')
            # decomposition ladder: shipped-like selection (no cells, lag 0) -> lag 1 -> cells
            add(dict(base, lag=0, limits='none'), 'ladder')
            add(dict(base, lag=1, limits='none'), 'ladder')
            add(base, 'ladder')
    # degraded: OLD leaky gates, same lab protocol (what the leak was worth)
    gb = dict(DEFAULT, scope='degraded', split='equal', gates='shipped')
    for K in K_LIST:
        add(dict(gb, K=K), 'gated_K')
    add(dict(gb, lag=0, limits='none'), 'ladder')        # re-implementation of shipped
    add(dict(gb, lag=1, limits='none'), 'ladder')
    # diagnostic: all-apps with the degraded-apps head (BBSE prior), default point
    for split in SPLITS:
        add(dict(DEFAULT, split=split, tau=None, head='bbse_prior'), 'diag_head', n_seeds=5)
    # controls added after E1 (2026-10-23):
    #  holdout_ctrl: lag 1 but the week-w recordings are ALSO held out of week-w eval, so the
    #    eval set equals lag 0's (macro-F1 scores an app with no eval rows as 0) -> separates
    #    label timing from the eval-set change in the ladder.
    #  diag_K: K sweep for all-apps with the BBSE-prior head -> detector vs all-apps compared
    #    head-for-head.
    for scope in ('all', 'degraded'):
        for split in SPLITS:
            base = dict(DEFAULT, scope=scope, split=split, lag=1, limits='none', holdout=True)
            if scope == 'all':
                base['tau'] = None
            add(base, 'holdout_ctrl')
    add(dict(DEFAULT, scope='degraded', split='equal', gates='shipped', lag=1, limits='none',
             holdout=True), 'holdout_ctrl')
    for split in SPLITS:
        for K in K_LIST:
            add(dict(DEFAULT, split=split, tau=None, head='bbse_prior', K=K), 'diag_K')
    # convergence check (2026-10-23): GPU head at 200 iterations vs to convergence
    # (gtol 1e-4, max 2000), default sessions, equal split, 1 seed, dense pool.
    for scope in ('all', 'degraded'):
        base = dict(DEFAULT, scope=scope)
        if scope == 'all':
            base['tau'] = None
        for K in (25, 100, 250, 1000):
            for it in (MAXIT, 2000):
                cfg = dict(base, K=K)
                if it != MAXIT:
                    cfg['maxit'] = it
                add(cfg, 'convcheck', n_seeds=1)
    # amendments 4 (2026-10-23), dense pool + GPU head, multiprior evaluation (one fit, all priors):
    #  KxS_mp: label count (K) vs diversity (sessions), equal split (split decision), 3 seeds;
    #  prior_study: all-apps, split {equal, bbse}, K {5,25,100,1000}, S=1, 5 seeds.
    for scope in ('all', 'degraded'):
        b = dict(DEFAULT, scope=scope, split='equal', multiprior=True)
        if scope == 'all':
            b['tau'] = None
        for K in K_LIST:
            for S in S_LIST:
                add(dict(b, K=K, S=S), 'KxS_mp')
    for split in ('equal', 'bbse'):
        for K in (5, 25, 100, 1000):
            add(dict(DEFAULT, split=split, tau=None, K=K, multiprior=True), 'prior_study', n_seeds=5)
    # item 4 (2026-10-24): baselines with (a) their published label selection vs (b) lab sessions at
    # equal labels/week; realistic protocol (dense pool, lag 1, eval all rows) for both arms.
    a_all = dict(DEFAULT, tau=None, multiprior=True)
    add(dict(a_all, select='pred_class', budget=900), 'item4')        # (a) MEDIC all-apps as published
    add(dict(a_all, select='random_week', budget=900), 'item4')       # (a) uniform-random 900/wk (FT bank)
    add(dict(a_all, split='bbse', K=5), 'item4')                      # (b) sessions, prop. BBSE, 900/wk
    add(dict(a_all, split='equal', K=5), 'item4')                     # (b') sessions, equal, ~890/wk
    # Phase 3 (2026-10-24): refit vs network heads on lab labels; all-apps, equal split, dense pool
    for S in (1, 4):
        for K in (5, 25, 100, 1000, K_MAX):
            add(dict(DEFAULT, tau=None, split='equal', K=K, S=S, multiprior=True), 'phase3')
    # item 3 recipe ablations + interval sweep (2026-10-25): all-apps, equal split, dense pool, GPU head
    for K in (5, 100):
        b = dict(DEFAULT, tau=None, split='equal', K=K, multiprior=True)
        for W in (1, 5, 13):
            add(dict(b, window=W), 'recipe')
        add(dict(b, warm=True), 'recipe')
        for cap in (0, 50, 'all'):
            add(dict(b, src_cap=cap), 'recipe')
        for I in (2, 4, 8):
            add(dict(b, interval=I), 'interval_mp')
    # N40 bank-size ablation (2026-11-15): source rows per app in the bank at the two R1 budgets (K=5 S=1 -> ft_ep16;
    # K=1000 S=4 -> scratch); 150 = the existing phase3 points. 0/50/'all' = standard week-16 rows (as 'recipe');
    # 'd500'/'dall' = drawn from the DENSE week-16 rows (the standard rows hold <= 150 for 125 of 179 apps).
    for K, S in ((5, 1), (1000, 4)):
        b = dict(DEFAULT, tau=None, split='equal', K=K, S=S, multiprior=True)
        for cap in (0, 50, 'all', 'd500', 'dall'):
            add(dict(b, src_cap=cap), 'bank_size')
    for fl in ('bbse_thr', 'osr'):                                    # prototype (bbse_thr) / open-set (osr)
        t = dict(DEFAULT, scope='degraded', K=2, head='ncm', flags=fl)
        add(dict(t, limits='none'), 'item4')                          # (a) uniform true-app within flagged apps
        add(dict(t, limits='client+asn+day'), 'item4')                # (b) lab sessions, same flags
    for fl in ('lf_rlls', 'lf_osr'):                                  # Phase 2b P8: label-free flags, lab sessions
        add(dict(DEFAULT, scope='degraded', K=2, head='ncm', flags=fl, limits='client+asn+day'), 'p8')
    return pts


def weeks_for(entry):
    """Cold heads make every week's refit independent: refit only the weeks that are
    scored. Default points report whole-year (17-52) and FQ; every other point FQ only."""
    return ALL_WEEKS if 'default' in entry['sweeps'] else FQ_WEEKS


SUBSETS = {
    # E1 + tau sweep (approved 2026-10-23): default points with all 5 seeds; ladder,
    # diagnostic head, K and gated-K sweeps up to K=25, and the tau sweep with seed 0.
    'e1tau': lambda e: ('default' in e['sweeps']) or (e['seed'] == 0 and (
        bool(set(e['sweeps']) & {'ladder', 'diag_head', 'tau'}) or
        (bool(set(e['sweeps']) & {'K', 'gated_K'}) and e['cfg']['K'] <= 25))),
    'default': lambda e: 'default' in e['sweeps'],
    'convcheck': lambda e: 'convcheck' in e['sweeps'],
    # pool-vs-concentration control: shipped-like selection (no session limits), lag 1, seed 0
    'l1none': lambda e: (e['seed'] == 0 and 'ladder' in e['sweeps'] and e['cfg']['lag'] == 1
                         and e['cfg']['limits'] == 'none' and e['cfg']['gates'] == 'none'
                         and not e['cfg'].get('holdout')),
    'kxs': lambda e: 'KxS' in e['sweeps'],
    'kxs_mp': lambda e: 'KxS_mp' in e['sweeps'],
    'prior_study': lambda e: 'prior_study' in e['sweeps'],
    'kxs_prior': lambda e: bool({'KxS_mp', 'prior_study'} & set(e['sweeps'])),
    'item4': lambda e: 'item4' in e['sweeps'],
    'p8': lambda e: 'p8' in e['sweeps'],
    'phase3': lambda e: 'phase3' in e['sweeps'],
    'recipe': lambda e: 'recipe' in e['sweeps'],
    'interval_mp': lambda e: 'interval_mp' in e['sweeps'],
    'recipe_interval': lambda e: bool({'recipe', 'interval_mp'} & set(e['sweeps'])),
    # confound controls on E1 (seed 0, FQ only)
    'ctrl1': lambda e: e['seed'] == 0 and ('default' not in e['sweeps']) and (
        'holdout_ctrl' in e['sweeps'] or ('diag_K' in e['sweeps'] and e['cfg']['K'] <= 25)),
}


# ----------------------------------------------------------------------------- data
def build_cache():
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    for w in [REF] + ALL_WEEKS:
        fe = CACHE_DIR / f'emb_{w:02d}.npy'
        if fe.exists():
            continue
        z = np.load(INF_DIR / f'WEEK-2022-{w:02d}.npz')
        e = z['embedding_indices']
        np.save(CACHE_DIR / f'lab_{w:02d}.npy', z['true_labels'][e].astype(np.int64))
        np.save(CACHE_DIR / f'pred_{w:02d}.npy', z['pred_labels'][e].astype(np.int64))
        np.save(CACHE_DIR / f'tmp_{w:02d}.npy', z['embeddings'].astype(np.float32))
        os.replace(CACHE_DIR / f'tmp_{w:02d}.npy', fe)
        print(f'[cache] week {w}', flush=True)


_MM = {}


def emb(w):
    if w not in _MM:
        _MM[w] = np.load(CACHE_DIR / f'emb_{w:02d}.npy', mmap_mode='r')
    return _MM[w]


def lab(w):
    return np.load(CACHE_DIR / f'lab_{w:02d}.npy')


def pred(w):
    return np.load(CACHE_DIR / f'pred_{w:02d}.npy')


_DMM, _DNPZ = {}, {}


def emb_dense(w):
    if w not in _DMM:
        _DMM[w] = np.load(DENSE_DIR / f'emb_WEEK-2022-{w:02d}.npy', mmap_mode='r')
    return _DMM[w]


def _dense_npz(w):
    if w not in _DNPZ:
        z = np.load(DENSE_DIR / f'WEEK-2022-{w:02d}.npz')
        _DNPZ[w] = {k: z[k] for k in ('true_labels', 'pred_labels', 'embedding_indices')}
    return _DNPZ[w]


def lab_dense(w):
    return _dense_npz(w)['true_labels'].astype(np.int64)


def pred_dense(w):
    return _dense_npz(w)['pred_labels'].astype(np.int64)


def eidx_dense(w):
    return _dense_npz(w)['embedding_indices']


def out_dir_for(backend, pool):
    """Results of different heads / pools never share a directory."""
    return BASE / ('points' + ('_dense' if pool == 'dense' else '') +
                   ('_gpu' if backend == 'gpu' else ''))


class Ctx:
    """Everything label-selection needs, loaded once per process."""

    def __init__(self, need_gated=False, pool='standard'):
        """pool='standard': the shipped repair pool (embedding subsample, ~42.8k/wk).
        pool='dense': recordings are drawn from ALL rows of the 10% week sample
        (cesnet_mm_repro_w16_fullemb). Everything else -- evaluation rows, source bank,
        BBSE-val rows, BBSE allocation prior -- stays on the standard rows AND standard
        embeddings, so dense vs standard differs only in where recordings come from."""
        self.pool = pool
        wk = [REF] + ALL_WEEKS
        self.lab = {w: lab(w) for w in wk}
        self.pred = {w: pred(w) for w in wk}
        if pool == 'dense':
            for w in wk:                         # refuse a dense week that failed its checks
                chk = json.loads(str(np.load(DENSE_DIR / f'WEEK-2022-{w:02d}.npz')['check']))
                assert chk['true_labels_identical'], f'dense wk{w}: row order differs'
                assert chk['pred_agreement'] >= 0.999, f"dense wk{w}: pred agreement {chk['pred_agreement']}"
                # Weeks re-run on a different GPU type differ by <= ~0.10 abs (TF32 noise; mean rel
                # ~1e-3; a linear head agrees on 99.994%); a wrong checkpoint/normalization would
                # give O(1) diffs and far lower pred agreement.
                assert chk['emb_max_abs_diff_at_eidx'] <= 0.2, f'dense wk{w}: emb drift'
            self.eidx = {w: eidx_dense(w) for w in wk}
            full_lab = {w: lab_dense(w) for w in wk}
            for w in wk:
                assert np.array_equal(full_lab[w][self.eidx[w]], self.lab[w]), 'dense/std mismatch'
            self.meta = {w: LL.WeekMeta(META_FULL_DIR / f'WEEK-2022-{w:02d}.npz', full_lab[w])
                         for w in wk}
        else:
            self.meta = {w: LL.WeekMeta(META_DIR / f'WEEK-2022-{w:02d}.npz', self.lab[w])
                         for w in wk}
        import flat_bbse_repair as FB
        tr, pr = self.lab[REF], self.pred[REF]
        self.pi_bbse = {w: FB.bbse_prior(tr, pr, self.pred[w]) for w in ALL_WEEKS}
        p16 = np.bincount(tr, minlength=N).astype(float)
        self.pi_w16 = p16 / p16.sum()
        est = np.load(os.environ['MEDIC_EST_CACHE'])
        wn = est['week_nums'].astype(int)
        self.R_rlls = {int(w): est['R_rlls'][i] for i, w in enumerate(wn)}
        self.src_rows = {s: self._source_rows(seed) for s, seed in SRC_SEED.items()}
        rng = np.random.default_rng(7)                    # k5 scripts' BBSE-val rows
        vm = []
        for cc in np.unique(tr):
            ii = np.where(tr == cc)[0]
            vm.append(ii[rng.choice(len(ii), min(80, len(ii)), replace=False)])
        self.val_rows = np.sort(np.concatenate(vm))
        self.gated_flags = self._gated_flags() if need_gated else None
        self.pred_pool = self.pred               # frozen preds of the recording pool rows
        if pool == 'dense':                      # selection + recorded-label checks use the
            self.lab = full_lab                  # dense index; src/val rows stay standard
            self.pred_pool = {w: pred_dense(w) for w in wk}
        self._flag_sets = {}

    def _source_rows(self, seed):
        tr = self.lab[REF]
        rng = np.random.default_rng(seed)
        out = []
        for cc in np.unique(tr):
            ii = np.where(tr == cc)[0]
            out.append(ii[rng.choice(len(ii), min(HEAD_CAP, len(ii)), replace=False)])
        return np.concatenate(out)

    def _gated_flags(self):
        """Shipped K=5 panel: BBSE count-matched to RLLS@0.22 flags (uses Ntrue)."""
        import repair_core as rc
        import tau0p22_K2_ablation_repro as AB
        bbse = rc.load_panel()
        _, nrlls = AB.build_rlls_tau_panel(bbse, 0.22)
        bpanel, _, _ = AB.build_bbse_countmatched_panel(bbse, nrlls)
        fl = {w: set() for w in ALL_WEEKS}
        for cc, wks in bpanel['flagged_weeks'].items():
            for w in wks:
                if w in fl:
                    fl[w].add(int(cc))
        return {w: np.array(sorted(v), np.int64) for w, v in fl.items()}

    def source_rows_cap(self, cap, scope):
        """Item 3: week-16 source rows (standard index) capped at `cap` per app (0 -> none,
        'all' -> every week-16 row); same seeded draw as the default 150/app cap."""
        key = (cap, scope)
        if not hasattr(self, '_src_cap'):
            self._src_cap = {}
        if key not in self._src_cap:
            tr = lab(REF)
            if cap == 'all':
                r = np.arange(len(tr))
            elif cap == 0:
                r = np.empty(0, np.int64)
            else:
                rng = np.random.default_rng(SRC_SEED[scope])
                r = np.concatenate([ii[rng.choice(len(ii), min(cap, len(ii)), replace=False)]
                                    for ii in (np.where(tr == cc)[0] for cc in np.unique(tr))])
            self._src_cap[key] = r
        return self._src_cap[key]

    def source_rows_dense(self, cap):
        """N40: week-16 source rows drawn from the DENSE week-16 rows (all rows of the 10% week sample) capped at `cap`
        per app ('all' -> every row). Returns (dense ids, labels); seeded like the default cap (SRC_SEED['all'])."""
        assert self.pool == 'dense', 'dense source caps need pool=dense'
        if not hasattr(self, '_src_dense'):
            self._src_dense = {}
        if cap not in self._src_dense:
            tr = self.lab[REF]                       # dense labels (pool == 'dense')
            if cap == 'all':
                r = np.arange(len(tr))
            else:
                rng = np.random.default_rng(SRC_SEED['all'])
                r = np.sort(np.concatenate([ii[rng.choice(len(ii), min(int(cap), len(ii)), replace=False)]
                                            for ii in (np.where(tr == cc)[0] for cc in np.unique(tr))]))
            self._src_dense[cap] = (r, tr[r])
        return self._src_dense[cap]

    def published_flags(self, name):
        """Item 4: the flag panels of the published prototype / open-set baselines.
        bbse_thr = repair_core.load_panel() (BBSE residual at THR, Ntrue>=30);
        osr = max-logit open-set panel count-matched to bbse_thr's flag count
        (openset_triggered_maintenance.build_osr_panel, new-backbone checkpoint)."""
        if name in ('lf_rlls', 'lf_osr') and name not in self._flag_sets:
            self._flag_sets[name] = self._label_free_flags(name)
        if name not in self._flag_sets:
            import repair_core as rc
            bb = rc.load_panel()
            panel = bb
            if name == 'osr':
                import openset_triggered_maintenance as OT
                nb = sum(len(v) for v in bb['flagged_weeks'].values())
                panel, _, _ = OT.build_osr_panel(
                    str(INF_DIR), str(ROOT / 'exps/cesnet_mm_repro_w16_nw2/WEEK-2022-16/weights/best_model.pth'),
                    bb, nb)
            fl = {w: set() for w in ALL_WEEKS}
            for cc, wks in panel['flagged_weeks'].items():
                for w in wks:
                    if w in fl:
                        fl[w].add(int(cc))
            self._flag_sets[name] = {w: np.array(sorted(v), np.int64) for w, v in fl.items()}
        return self._flag_sets[name]

    def _label_free_flags(self, name):
        """Phase 2b P8: prototype / open-set flags with no true labels and no look-ahead.
        lf_rlls = the label-free detector (R_rlls > DEFAULT tau, predicted-count gated inside R_rlls).
        lf_osr  = the published open-set score (max-logit residual vs the week-16 reference; NaN when an app has too few
                  predicted rows) with ONE threshold fixed on weeks 17-20: the value that flags as many (week, app) pairs
                  in 17-20 as lf_rlls does there. Applied unchanged to every later week. No Ntrue gate."""
        rl = {w: self.flags(w, DEFAULT['tau']) for w in ALL_WEEKS}
        if name == 'lf_rlls':
            return rl
        import openset_triggered_maintenance as OT
        files = {int(p.stem.split('-')[-1]): p for p in Path(INF_DIR).glob('WEEK-2022-*.npz')}
        ckpt = str(ROOT / 'exps/cesnet_mm_repro_w16_nw2/WEEK-2022-16/weights/best_model.pth')
        rt, rp, rs, re_, rei = OT.osr_load_week(files[REF])
        nc, ed = rs.shape[1], re_.shape[1]
        ref = OT.build_reference(rt, rp, rs, re_, rei, nc)
        W, b = OT.load_classifier_head(ckpt, nc, ed)
        refstats = OT.OSR.build_osr_reference(ref, rp, rt, re_, rei, OT.logits_from_emb(re_, W, b), nc)
        R = {}
        for w in ALL_WEEKS:
            t, p, so, em, ei = OT.osr_load_week(files[w])
            R[w] = np.asarray(OT.OSR.osr_scores_per_class(p[ei], em, OT.logits_from_emb(em, W, b), nc, ref, refstats)['maxlogit'])
        cal = [w for w in ALL_WEEKS if w <= 20]
        n_cal = sum(len(rl[w]) for w in cal)
        vals = np.sort(np.concatenate([R[w][np.isfinite(R[w])] for w in cal]))[::-1]
        thr = float(vals[min(n_cal, len(vals)) - 1])
        self.lf_osr_threshold = dict(thr=thr, n_cal_flags=int(n_cal), cal_weeks=cal)
        print(f'[lf_osr] threshold {thr:.4f} (matches {n_cal} label-free detector flags in weeks 17-20)', flush=True)
        return {w: np.where(np.isfinite(R[w]) & (R[w] >= thr))[0].astype(np.int64) for w in ALL_WEEKS}

    def flags(self, w, tau):
        r = self.R_rlls.get(w)
        if r is None:
            return np.empty(0, np.int64)
        return np.where(np.isfinite(r) & (r > tau))[0]


# ----------------------------------------------------------------------------- selection
def select(ctx, cfg, seed, weeks_needed):
    """Run the recording protocol for every recording week. Returns
    rec[u] = (rows, labels) and a per-week log summary."""
    scope, split, K, S = cfg['scope'], cfg['split'], cfg['K'], cfg['S']
    last = max(weeks_needed)
    rec_weeks = [u for u in ALL_WEEKS if (u - 17) % cfg['interval'] == 0 and u <= last]
    if cfg.get('rec_weeks'):                     # optional key: explicit recording weeks (medic_target --schedule)
        rec_weeks = [u for u in sorted(cfg['rec_weeks']) if u <= last]
    frozen = {}
    if cfg['stress'] == 'frozen_client':
        for c in range(N):
            frozen[c] = LL.frozen_anchors_for(ctx.meta[REF], c, S,
                                              np.random.default_rng([seed, REF, c]))
    rec, wlog = {}, {}
    for u in rec_weeks:
        m = ctx.meta[u]
        if cfg.get('select', 'lab') != 'lab':    # item 4 (a): published, non-lab selections
            rng = np.random.default_rng([seed, u, 7001])
            B, lab_u = cfg.get('budget', 900), ctx.lab[u]
            if cfg['select'] == 'random_week':   # uniform random flows of the week
                r = np.sort(rng.choice(len(lab_u), min(B, len(lab_u)), replace=False))
            else:                                # 'pred_class': flows PREDICTED as c, prop. BBSE
                import flat_bbse_repair as FB    # (allocation masked by true presence, as published)
                n_c = FB._alloc(B, ctx.pi_bbse[u], np.bincount(lab_u, minlength=N) > 0)
                pr, picks = ctx.pred_pool[u], []
                for c in np.where(n_c > 0)[0]:
                    ci = np.where(pr == c)[0]
                    if len(ci):
                        picks.append(ci[rng.choice(len(ci), min(n_c[c], len(ci)), replace=False)])
                r = np.sort(np.concatenate(picks)) if picks else np.empty(0, np.int64)
            rec[u] = (r, lab_u[r])
            wlog[u] = dict(requested=B, obtained=int(len(r)), sessions=0, missing=0, short=0,
                           widened=0, widened_l1=0, widened_l2=0,
                           apps_recorded=int(len(np.unique(lab_u[r]))), apps_no_flows=0,
                           n_apps_targeted=N)
            continue
        if scope == 'all':
            apps, n_nominal = np.arange(N), N
        elif cfg.get('flags'):                   # item 4: published prototype / open-set flags
            apps = ctx.published_flags(cfg['flags'])[u]
            n_nominal = len(apps)
        elif cfg['gates'] == 'shipped':
            apps = ctx.gated_flags[u]
            n_nominal = len(apps)
        else:
            apps = ctx.flags(u, cfg['tau'])
            n_nominal = len(apps)
        T = n_nominal * K * S
        if split == 'equal':
            alloc = np.full(len(apps), K * S, np.int64)
        else:
            wts = ctx.pi_bbse[u] if split == 'bbse' else ctx.pi_w16
            alloc = LL.allocate(T, wts, apps)
        rows_u, lab_u = [], []
        sess = dict(requested=0, obtained=0, sessions=0, missing=0, short=0,
                    widened=0, widened_l1=0, widened_l2=0, apps_recorded=0,
                    apps_no_flows=0, n_apps_targeted=int(len(apps)))
        for c, n_c in zip(apps, alloc):
            n_c = int(n_c)
            if n_c <= 0:
                continue
            rng = np.random.default_rng([seed, u, int(c)])
            fa = LL.localize_anchors(frozen.get(int(c), []), m) if frozen else None
            rows, lg = LL.record_app(m, c, n_c, S, cfg['limits'], rng,
                                     stress=(None if cfg['stress'] == 'none' else cfg['stress']),
                                     frozen_anchors=fa)
            sess['apps_no_flows'] += int(lg['no_flows'])
            for s in lg['sessions']:
                sess['requested'] += s['requested']
                sess['obtained'] += s['obtained']
                sess['sessions'] += int(not s['missing'])
                sess['missing'] += int(s['missing'])
                sess['short'] += int(s['short'])
                sess['widened'] += int(s['level'] > 0)
                sess['widened_l1'] += int(s['level'] == 1)
                sess['widened_l2'] += int(s['level'] >= 2)
            if len(rows):
                sess['apps_recorded'] += 1
                rows_u.append(rows)
                lab_u.append(np.full(len(rows), int(c), np.int64))
        r = np.concatenate(rows_u) if rows_u else np.empty(0, np.int64)
        l = np.concatenate(lab_u) if lab_u else np.empty(0, np.int64)
        assert np.array_equal(ctx.lab[u][r], l), 'recorded label != true app'
        rec[u] = (r, l)
        wlog[u] = sess
    return rec, wlog


def _shipped_current_week_gate(ctx, cfg, w, r, l):
    """Shipped eval_split rule, applied ONLY to lag-0 current-week shots: an app gets
    current-week shots only if it has >= 15 true flows in the pool, and at most
    S * min(K, max(5, n_true - 10)) of them. Bank shots for later weeks are NOT gated
    (repair_core.prep_targeted draws min(K, n) from every flagged (week, app))."""
    keep = []
    for c in np.unique(l):
        rc_ = r[l == c]
        n_true = len(ctx.meta[w].by_class.get(int(c), []))
        if n_true >= 15:
            keep.append(rc_[:cfg['S'] * min(cfg['K'], max(5, n_true - 10))])
    r2 = np.concatenate(keep) if keep else np.empty(0, np.int64)
    return r2, ctx.lab[w][r2]


def bank_spec(ctx, cfg, rec, w):
    """[(week, rows, labels)] for the head of eval week w, and held rows of week w."""
    cap = cfg.get('src_cap', HEAD_CAP)
    if isinstance(cap, str) and cap.startswith('d'):  # N40: dense source rows, passed with labels (dense ids)
        rs, ls = ctx.source_rows_dense(cap[1:])
        spec = [(REF, rs, ls)] if len(rs) else []
    else:
        src = (ctx.src_rows[cfg['scope'] if cfg['scope'] in SRC_SEED else 'all'] if cap == HEAD_CAP
               else ctx.source_rows_cap(cap, cfg['scope']))
        spec = [(REF, src, None)] if len(src) else []
    held = np.empty(0, np.int64)
    win = cfg.get('window')                       # item 3: keep only the last `win` recording weeks
    for u, (r, l) in rec.items():
        if cfg['lag'] == 0 and u == w and cfg['gates'] == 'shipped' and len(r):
            r, l = _shipped_current_week_gate(ctx, cfg, w, r, l)
        if u <= w - cfg['lag'] and len(r) and (win is None or u > w - cfg['lag'] - win):
            spec.append((u, r, l))
        if (cfg['lag'] == 0 or cfg.get('holdout')) and u == w:
            held = r
    return spec, held


# ----------------------------------------------------------------------------- fitting
def fit_week(w, spec, held, head, val_rows, n_classes=N, backend='sklearn', pool='standard',
             max_iter=MAXIT, init=None, return_clf=False):
    import joint_repair_allflagged as jr
    import labelprior_repair as LP
    t0 = time.time()
    # recordings (l given) come from the pool's embeddings; the source bank (l None),
    # evaluation and BBSE-val rows always use the standard rows/embeddings.
    Er = emb if pool == 'standard' else emb_dense
    Xs, ys = [], []
    for u, r, l in spec:
        Xs.append(np.asarray(emb(u)[np.sort(r)] if l is None else Er(u)[r]))
        ys.append(lab(u)[np.sort(r)] if l is None else l)
    Xb = np.vstack(Xs).astype(np.float32 if backend == 'gpu' else np.float64)   # GPU head
    yb = np.concatenate(ys)                       # up-casts exactly (lab_labels_gpu_head)
    ye_all = lab(w)
    em = np.ones(len(ye_all), bool)
    if pool == 'standard':
        em[held] = False
    else:                                        # held are dense ids: drop the standard rows among them
        em[np.isin(eidx_dense(w), held)] = False
    ev = np.where(em)[0]
    E, L, P = emb, lab, pred
    Xe = np.asarray(E(w)[ev], dtype=np.float64)
    ye = L(w)[ev]
    if head == 'ncm':                           # item 4: published prototype / open-set head
        from prototype_fewshot_maintenance import ncm_predict_head
        f1 = float(jr.macro_f1_all(ye, ncm_predict_head(np.asarray(Xb, np.float64), yb, Xe),
                                   np.arange(n_classes)))
        f1_static = float(jr.macro_f1_all(ye, P(w)[ev], np.arange(n_classes)))
        return w, f1, f1_static, int(len(yb)), time.time() - t0, 0, None
    if backend == 'gpu':
        import lab_labels_gpu_head as GH
        clf = GH.fit_lr_gpu(Xb, yb, max_iter=max_iter, init=init)
    else:
        clf = LP.fit_lr(Xb, yb, balanced=True, max_iter=max_iter)
    n_iter = int(np.max(clf.n_iter_))
    f1_by_prior = None
    if head.startswith('multiprior'):
        f1_by_prior = _f1_all_priors(clf, Xe, ye, yb, E(REF)[val_rows], L(REF)[val_rows], n_classes)
        f1 = f1_by_prior['none' if head == 'multiprior_all' else 'bbse']
    elif head == 'shipped_all':
        f1 = float(jr.macro_f1_all(ye, clf.predict(Xe), np.arange(n_classes)))
    else:                                       # BBSE current-week prior (degraded head)
        Xv = np.asarray(E(REF)[val_rows], dtype=np.float64)
        yv = L(REF)[val_rows]
        pis = LP._prior_from_counts(np.bincount(yb, minlength=n_classes), eps=1e-6)
        pit = LP.bbse_target_prior(clf, Xv, yv, Xe, clf.classes_.astype(int))
        f1 = float(LP.eval_with_prior(clf, Xe, ye, pi_t=pit, pi_s=pis))
    f1_static = float(jr.macro_f1_all(ye, P(w)[ev], np.arange(n_classes)))
    if return_clf:
        return (w, f1, f1_static, int(len(yb)), time.time() - t0, n_iter, f1_by_prior,
                (clf.classes_.copy(), clf.coef_.copy(), clf.intercept_.copy()))
    return w, f1, f1_static, int(len(yb)), time.time() - t0, n_iter, f1_by_prior


def _f1_all_priors(clf, Xe, ye, yb, Xv, yv, n_classes):
    """Macro-F1 of ONE fitted head under every target-prior correction
    (logit + log pi_t - log pi_s), on the same eval rows. pi_s = bank label counts
    (shipped convention); 'bbse_uniform_s' uses a uniform pi_s (diagnostic: the head
    is trained with balanced class weights). 'oracle_true' uses the TRUE eval-week
    label distribution (diagnostic only, not deployable)."""
    import labelprior_repair as LP
    import medic_prior_estimators as PE
    Xv = np.asarray(Xv, dtype=np.float64)
    pis = LP._prior_from_counts(np.bincount(yb, minlength=n_classes), eps=1e-6)
    uni = np.full(n_classes, 1.0 / n_classes)
    cls = clf.classes_.astype(int)
    est = PE.estimate_priors(clf, Xv, yv, Xe)
    p16 = np.bincount(lab(REF), minlength=n_classes).astype(float)
    true_t = np.bincount(ye, minlength=n_classes).astype(float)
    bbse = LP.bbse_target_prior(clf, Xv, yv, Xe, cls)
    priors = {'none': (None, None),
              'bbse': (bbse, pis),
              'rlls': (est['rlls'], pis),
              'pred_marginal': (est['naive_qhat'], pis),
              'w16_frozen': (p16 / p16.sum(), pis),
              'oracle_true': (true_t / true_t.sum(), pis),
              'bbse_uniform_s': (bbse, uni)}
    return {k: float(LP.eval_with_prior(clf, Xe, ye, pi_t=pt, pi_s=ps))
            for k, (pt, ps) in priors.items()}


def head_of(cfg):
    if cfg['head'] == 'ncm':
        return 'ncm'
    if cfg.get('multiprior'):                    # native prior: none (all-apps), bbse (degraded)
        return 'multiprior_all' if cfg['scope'] == 'all' else 'multiprior_degraded'
    if cfg['scope'] == 'degraded' or cfg['head'] == 'bbse_prior':
        return 'bbse_prior'
    return 'shipped_all'


def run_point(ctx, pid, entry, weeks, n_jobs, out_dir, backend='sklearn'):
    cfg, seed = entry['cfg'], entry['seed']
    t0 = time.time()
    rec, wlog = select(ctx, cfg, seed, weeks)
    t_sel = time.time() - t0
    jobs = []
    for w in weeks:
        spec, held = bank_spec(ctx, cfg, rec, w)
        jobs.append((w, spec, held))
    if cfg.get('warm'):                           # item 3: warm-started refit = sequential chain
        assert backend == 'gpu', 'warm start implemented for the GPU head'
        res, prev = [], None
        for w in ALL_WEEKS:                       # chain through every week, keep scored ones
            spec, held = bank_spec(ctx, cfg, rec, w)
            r = fit_week(w, spec, held, head_of(cfg), ctx.val_rows, N, backend, ctx.pool,
                         cfg.get('maxit', MAXIT), init=prev, return_clf=True)
            prev = r[7]
            if w in weeks:
                res.append(r[:7])
    else:
        res = Parallel(n_jobs=n_jobs, backend='loky', pre_dispatch='n_jobs')(
            delayed(fit_week)(w, spec, held, head_of(cfg), ctx.val_rows, N, backend, ctx.pool,
                              cfg.get('maxit', MAXIT))
            for w, spec, held in jobs)
    curve = {r[0]: r[1] for r in res}
    stat = {r[0]: r[2] for r in res}
    fq_w = [w for w in weeks if w >= FQ_START]
    fq = float(np.mean([curve[w] for w in fq_w]))
    full = sorted(weeks) == ALL_WEEKS
    whole = float(np.mean([curve[w] for w in weeks])) if full else None
    tot = {k: sum(v[k] for v in wlog.values()) for k in next(iter(wlog.values()))} if wlog else {}
    n_rec = max(1, len(wlog))
    nsess = max(1, tot.get('sessions', 0) + tot.get('missing', 0))
    out = dict(
        id=pid, config=cfg, seed=seed, sweeps=entry.get('sweeps', []),
        weeks=weeks, fq=fq, whole=whole,
        gap_closed=(fq - STATIC_FQ) / (RETRAIN_FQ - STATIC_FQ),
        static_fq_same_rows=float(np.mean([stat[w] for w in fq_w])),
        static_whole_same_rows=(float(np.mean([stat[w] for w in weeks])) if full else None),
        per_week={str(w): curve[w] for w in weeks},
        labels_total=int(tot.get('obtained', 0)),
        labels_per_week=tot.get('obtained', 0) / len(ALL_WEEKS),
        labels_per_recording_week=tot.get('obtained', 0) / n_rec,
        labels_requested_per_recording_week=tot.get('requested', 0) / n_rec,
        sessions_per_week=tot.get('sessions', 0) / len(ALL_WEEKS),
        apps_recorded_per_week=tot.get('apps_recorded', 0) / len(ALL_WEEKS),
        apps_targeted_per_recording_week=tot.get('n_apps_targeted', 0) / n_rec,
        recording_weeks=len(wlog),
        pct_sessions_short=100 * tot.get('short', 0) / nsess,
        pct_sessions_widened=100 * tot.get('widened', 0) / nsess,
        pct_widened_day_to_week=100 * tot.get('widened_l1', 0) / nsess,
        pct_widened_drop_client=100 * tot.get('widened_l2', 0) / nsess,
        pct_sessions_missing=100 * tot.get('missing', 0) / nsess,
        per_recording_week_log={str(u): v for u, v in wlog.items()},
        fit_rows={str(r[0]): r[3] for r in res},
        fit_seconds={str(r[0]): round(r[4], 2) for r in res},
        fit_n_iter={str(r[0]): r[5] for r in res},
        fq_by_prior=({k: float(np.mean([r[6][k] for r in res if r[0] >= FQ_START]))
                      for k in res[0][6]} if res[0][6] else None),
        per_week_by_prior=({str(r[0]): r[6] for r in res} if res[0][6] else None),
        max_iter=cfg.get('maxit', MAXIT),
        head_impl=('GPU: scipy L-BFGS-B (sklearn 1.3.2 call) + torch fp64 loss/grad'
                   if backend == 'gpu' else 'CPU: sklearn 1.3.2 LogisticRegression lbfgs'),
        select_seconds=round(t_sel, 2), wall_seconds=round(time.time() - t0, 1),
        code_md5={f: hashlib.md5(open(ROOT / 'scripts/analysis' / f, 'rb').read()).hexdigest()
                  for f in ('lab_labels.py', 'lab_labels_grid.py', 'lab_labels_gpu_head.py')},
        backend=backend, pool=ctx.pool,
        protocol='W16 source, new MM backbone, cold balanced LR, FQ 41-52, all-180 macro-F1')
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp = out_dir / f'.{pid}.tmp'
    json.dump(out, open(tmp, 'w'), indent=1)
    os.replace(tmp, out_dir / f'{pid}.json')
    print(f'[{pid}] FQ={fq:.4f} whole={whole if whole is None else round(whole, 4)} '
          f'lab/wk={out["labels_per_week"]:.0f} '
          f'short={out["pct_sessions_short"]:.0f}% wid={out["pct_sessions_widened"]:.0f}% '
          f'({out["wall_seconds"]:.0f}s)', flush=True)
    return out


# ----------------------------------------------------------------------------- planning
def plan(ntasks, cost_a, cost_b, subset=None, plan_file=PLAN, pool='standard'):
    """Selection for every point (cheap) -> estimated fit CPU-seconds -> LPT tasks."""
    pts = build_grid()
    if subset:
        pts = {p: e for p, e in pts.items() if SUBSETS[subset](e)}
    ctx = Ctx(need_gated=True, pool=pool)
    rows = {}
    for i, (pid, e) in enumerate(sorted(pts.items())):
        rec, _ = select(ctx, e['cfg'], e['seed'], ALL_WEEKS)
        rows[pid] = [sum(len(r) for _, r, _ in bank_spec(ctx, e['cfg'], rec, w)[0])
                     for w in weeks_for(e)]
        if i % 50 == 0:
            print(f'[plan] {i}/{len(pts)}', flush=True)
    cost = {pid: sum(cost_a + cost_b * n for n in r) for pid, r in rows.items()}
    order = sorted(cost, key=lambda p: -cost[p])
    load = [0.0] * ntasks
    assign = {}
    for pid in order:
        t = int(np.argmin(load))
        assign[pid] = t
        load[t] += cost[pid]
    out = dict(ntasks=ntasks, subset=subset,
               cost_model=dict(a_sec_per_fit=cost_a, b_sec_per_row=cost_b),
               total_cpu_hours=sum(cost.values()) / 3600,
               max_task_cpu_hours=max(load) / 3600,
               n_points=len(pts), points=pts, fit_rows_total=rows,
               est_cpu_seconds=cost, task_of=assign)
    json.dump(out, open(plan_file, 'w'), indent=1)
    print(f'[plan] {len(pts)} points, est {out["total_cpu_hours"]:.0f} CPU-h, '
          f'max task {out["max_task_cpu_hours"]:.1f} CPU-h -> {plan_file}', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--build_cache', action='store_true')
    ap.add_argument('--plan', action='store_true')
    ap.add_argument('--ntasks', type=int, default=100)
    ap.add_argument('--cost_a', type=float, default=5.0, help='sec per fit (fixed)')
    ap.add_argument('--cost_b', type=float, default=1e-3, help='sec per training row')
    ap.add_argument('--cost_from_quick', action='store_true',
                    help='take cost_a/cost_b from the --quick timing fit')
    ap.add_argument('--task', type=int, default=None)
    ap.add_argument('--subset', default=None, choices=sorted(SUBSETS))
    ap.add_argument('--plan_file', default=str(PLAN))
    ap.add_argument('--backend', default='sklearn', choices=['sklearn', 'gpu'])
    ap.add_argument('--pool', default='standard', choices=['standard', 'dense'])
    ap.add_argument('--run_subset', default=None, choices=sorted(SUBSETS))
    ap.add_argument('--shard', type=int, default=0)
    ap.add_argument('--nshards', type=int, default=1)
    ap.add_argument('--quick', action='store_true')
    ap.add_argument('--point', default=None)
    ap.add_argument('--n_jobs', type=int, default=int(os.environ.get('SLURM_CPUS_PER_TASK', 4)))
    a = ap.parse_args()

    if a.build_cache:
        build_cache()
        return
    if a.plan:
        if a.cost_from_quick:
            fit = json.load(open(BASE / 'quick/timing.json'))['fit']
            a.cost_a, a.cost_b = max(fit['a'], 0.5), fit['b']
        plan(a.ntasks, a.cost_a, a.cost_b, a.subset, Path(a.plan_file), a.pool)
        return
    if a.quick:
        pts = build_grid()
        want = [point_id(dict(DEFAULT, tau=None), 0),
                point_id(dict(DEFAULT, scope='degraded'), 0),
                point_id(dict(DEFAULT, scope='degraded', gates='shipped'), 0),
                point_id(dict(DEFAULT, tau=None, K=25), 0),
                point_id(dict(DEFAULT, tau=None, K=100), 0)]
        ctx = Ctx(need_gated=True)
        timing = []
        for pid in want:
            o = run_point(ctx, pid, pts[pid], QUICK_WEEKS, a.n_jobs, BASE / 'quick')
            timing += [(o['fit_rows'][str(w)], o['fit_seconds'][str(w)]) for w in QUICK_WEEKS]
        x = np.array([t[0] for t in timing], float)
        y = np.array([t[1] for t in timing], float)
        b, a0 = np.polyfit(x, y, 1)
        json.dump(dict(points=want, timing=timing, fit=dict(a=a0, b=b)),
                  open(BASE / 'quick/timing.json', 'w'), indent=1)
        print(f'[quick] fit time ~ {a0:.2f}s + {b:.2e}s/row', flush=True)
        return
    pts = build_grid()
    if a.run_subset:
        sel = sorted([p for p, e in pts.items() if SUBSETS[a.run_subset](e)],
                     key=lambda p: (-pts[p]['cfg']['K'] * pts[p]['cfg']['S'], p))
        sel = sel[a.shard::a.nshards]
        od = out_dir_for(a.backend, a.pool)
        todo = [p for p in sel if not (od / f'{p}.json').exists()]
        print(f'[subset {a.run_subset} shard {a.shard}/{a.nshards}] {len(todo)}/{len(sel)} to run '
              f'-> {od} (backend {a.backend}, pool {a.pool})', flush=True)
        if todo:
            ctx = Ctx(need_gated=any(pts[p]['cfg']['gates'] == 'shipped' for p in todo), pool=a.pool)
            for p in todo:
                if not (od / f'{p}.json').exists():
                    run_point(ctx, p, pts[p], weeks_for(pts[p]), a.n_jobs, od, a.backend)
        return
    if a.point:
        ctx = Ctx(need_gated=pts[a.point]['cfg']['gates'] == 'shipped', pool=a.pool)
        run_point(ctx, a.point, pts[a.point], weeks_for(pts[a.point]), a.n_jobs,
                  out_dir_for(a.backend, a.pool), a.backend)
        return
    if a.task is not None:
        P = json.load(open(a.plan_file))
        prio = set(P.get('priority', []))          # optional: run these first (default: none)
        mine = sorted([p for p, t in P['task_of'].items() if t == a.task],
                      key=lambda p: (p not in prio, -P['est_cpu_seconds'][p]))
        od = out_dir_for(a.backend, a.pool)
        todo = [p for p in mine if not (od / f'{p}.json').exists()]
        print(f'[task {a.task}] {len(todo)}/{len(mine)} points to run', flush=True)
        if not todo:
            return
        ctx = Ctx(need_gated=any(P['points'][p]['cfg']['gates'] == 'shipped' for p in todo),
                  pool=a.pool)
        for p in todo:
            if (od / f'{p}.json').exists():
                continue
            run_point(ctx, p, P['points'][p], weeks_for(P['points'][p]), a.n_jobs, od, a.backend)


if __name__ == '__main__':
    main()
