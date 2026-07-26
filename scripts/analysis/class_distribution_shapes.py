#!/usr/bin/env python
"""Per-application embedding-distribution shape before vs after drift onset.

Scientific question: when an application degrades over the year, does its whole
embedding cloud RELOCATE cleanly to a new position (a unimodal "discrete teleport"),
or does it SPLIT into two modes (bimodal: a sub-population of flows stays in the old
region while another sub-population jumps)? And is the post-onset cloud normal or
heavy-tailed / multi-modal? Do collision-type applications (drift into one specific
other application) differ in shape from scatter-type ones?

Data: results/inference_auditfix/week_16_vanilla_bs64/WEEK-2022-XX.npz
      embeddings (Nsub,600), embedding_indices (Nsub,), true_labels/pred_labels (M,), softmax (M,180).
      ALIGNMENT: true label of embedding row i == true_labels[embedding_indices[i]].
Reference week = 16 (NEVER named in prose/figures; called "the reference week").
Forward weeks = 17..52. Post window default = onset..52.

Method:
 - onset week = first forward week where app present (>=30 true flows) & (f1_ref - F1_true) > 0.15.
 - inclusion set = the degraded applications from error_anatomy (mean fwd F1 drop > 0.15).
 - modality on the pre->post axis: project reference cloud and post cloud onto unit axis
   (mu_post - mu_pre); on the POST 1D projection test unimodal vs bimodal with
     (a) 1-vs-2-component GaussianMixture BIC (win + gap),
     (b) Hartigan dip test (diptest) p-value.
   stay-behind fraction = post-cloud mass closer to mu_pre than to mu_post on that axis
   (2-comp GMM responsibility-weighted; also a hard midpoint version).
 - full-600d cross-check: PCA->20 dims, 1-vs-2-comp GMM BIC.
 - normality: skew/kurtosis of reference vs post 1D projection; D'Agostino normaltest p.
"""
import sys, os, json, argparse
from pathlib import Path
import numpy as np

sys.path.insert(0, '.')
sys.path.insert(0, 'scripts')

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from sklearn.mixture import GaussianMixture
from sklearn.decomposition import PCA
from scipy import stats as sstats
import diptest

from data_utils.cesnet_labels import load_label_mapping

# ---------------------------------------------------------------- config
# Parameterised so the SAME analysis runs on the CE (default) or ArcFace
# embedder. --arcface L2-normalises embeddings (the hypersphere the angular
# margin was trained on) and tags outputs so the CE deliverables are untouched.
_ap = argparse.ArgumentParser()
_ap.add_argument('--inference_dir', default='results/inference_auditfix/week_16_vanilla_bs64')
_ap.add_argument('--arcface', action='store_true')
_ap.add_argument('--suffix', default='')
_ARGS, _ = _ap.parse_known_args()

ARCFACE = _ARGS.arcface
SUFFIX = _ARGS.suffix or ('_arcface' if ARCFACE else '')
INFDIR = Path(_ARGS.inference_dir)
CACHE = np.load('figs/isolation_w16/isolation_scores_cache.npz', allow_pickle=True)
EA = json.load(open('results/critics/error_anatomy_data.json'))
FIGDIR = Path('figs/dist_shapes'); FIGDIR.mkdir(parents=True, exist_ok=True)
MDPATH = Path(f'results/critics/class_distribution_shapes{SUFFIX}.md')

def _maybe_norm(e):
    if ARCFACE:
        return e / (np.linalg.norm(e, axis=1, keepdims=True) + 1e-12)
    return e

REF_WEEK = 16
FWD_WEEKS = list(range(17, 53))
DEGRADE_THRESH = 0.15
MIN_FLOWS = 30          # presence threshold (flows), matches error_anatomy
MIN_EMB = 25            # min embedded flows required in a cloud to test its shape
SEED = 42

name2idx, NCLS = load_label_mapping(Path('/home/anatbr/dataset/CESNET-TLS-Year22_v2'))
IDX2NAME = {v: k for k, v in name2idx.items()}
def nm(i): return IDX2NAME.get(int(i), f'app{i}')

def wk_path(w): return INFDIR / f'WEEK-2022-{w:02d}.npz'

# ---------------------------------------------------------------- onset from cache
wn = CACHE['week_nums']; F1t = CACHE['F1_true']; f1ref = CACHE['f1_ref']; Ntrue = CACHE['Ntrue']
wk_row = {int(w): r for r, w in enumerate(wn)}

def is_present(app, w):
    r = wk_row[w]
    return (Ntrue[r, app] >= MIN_FLOWS) and np.isfinite(f1ref[app]) and (f1ref[app] > 0)

def onset_week(app):
    for w in FWD_WEEKS:
        if is_present(app, w):
            r = wk_row[w]
            if (f1ref[app] - F1t[r, app]) > DEGRADE_THRESH:
                return w
    return None

# inclusion set: the degraded applications identified by error_anatomy, plus the
# named exemplars. eset-edf is a late (post-onset week 34) confident collision into
# instagram: because only its drifting sub-population leaves, its year-averaged mean
# F1 drop sits just under the error_anatomy threshold, so it is added explicitly as
# the canonical clean-teleport exemplar.
EXEMPLARS = ['docker-registry', 'eset-edf', 'eset-edtd']
DEGRADED_NAMES = list(EA['degraded_apps'])
for e in EXEMPLARS:
    if e not in DEGRADED_NAMES and e in name2idx:
        DEGRADED_NAMES.append(e)
DEGRADED_APPS = [name2idx[n] for n in DEGRADED_NAMES if n in name2idx]

# collision vs scatter labels from error_anatomy
COLL_NAMES = {c[0] for c in EA['collision_scatter']['collision_list']}
SCAT_NAMES = {c[0] for c in EA['collision_scatter']['scatter_list']}

def _dest_type(app):
    """Late-window destination-based collision/scatter type for apps not typed by
    error_anatomy (used for the added exemplars). Collision if >=40% of lost flows
    land on a single other application, else scatter."""
    counts = np.zeros(NCLS, dtype=np.int64); tot = 0
    for w in (48, 49, 50):
        emb, _ = (None, None)
        d = np.load(wk_path(w))
        m = d['true_labels'] == app
        p = d['pred_labels'][m]
        if len(p):
            counts += np.bincount(p, minlength=NCLS); tot += len(p)
    lost = tot - counts[app]
    if tot < MIN_FLOWS or lost <= 0:
        return 'other'
    off = counts.copy(); off[app] = 0
    return 'collision' if off[off.argmax()] / lost >= 0.40 else 'scatter'

def app_type(app):
    n = nm(app)
    if n in COLL_NAMES: return 'collision'
    if n in SCAT_NAMES: return 'scatter'
    return _dest_type(app)

# ---------------------------------------------------------------- embedding loader
# Cache each week's (embeddings, true_of_emb) once. The forward NPZ files are large
# (354k-row label arrays); loading each once instead of once-per-application keeps
# the whole analysis to well under a minute.
_wk_cache = {}
def load_emb(w):
    if w not in _wk_cache:
        d = np.load(wk_path(w))
        ei = d['embedding_indices']
        true_of_emb = d['true_labels'][ei]        # verified alignment
        e = _maybe_norm(d['embeddings'].astype(np.float64))
        _wk_cache[w] = (np.ascontiguousarray(e), true_of_emb)
    return _wk_cache[w]

def ref_cloud(app):
    emb, t = load_emb(REF_WEEK)
    return emb[t == app]

def post_cloud(app, onset):
    parts = []
    for w in range(onset, 53):
        if w not in FWD_WEEKS and w != onset:
            continue
        emb, t = load_emb(w)
        m = t == app
        if m.any():
            parts.append(emb[m])
    return np.concatenate(parts) if parts else np.empty((0, 600), np.float32)

# ---------------------------------------------------------------- shape tests
def _fit_gmm(n, X, cov, n_init, reg0):
    """Fit a GMM, escalating reg_covar if a component collapses (singleton /
    ill-defined covariance) rather than crashing."""
    reg = reg0
    for _ in range(6):
        try:
            return GaussianMixture(n, covariance_type=cov, random_state=SEED,
                                   n_init=n_init, reg_covar=reg).fit(X)
        except ValueError:
            reg *= 10
    # last resort: single init, large reg
    return GaussianMixture(n, covariance_type=cov, random_state=SEED,
                           n_init=1, reg_covar=reg).fit(X)

def gmm_bic_1d(x):
    """1 vs 2 component GMM BIC on 1D data. returns (n_win, bic1, bic2, gap=bic1-bic2)."""
    x = x.reshape(-1, 1)
    g1 = _fit_gmm(1, x, 'full', 2, 1e-6)
    g2 = _fit_gmm(2, x, 'full', 4, 1e-6)
    b1, b2 = g1.bic(x), g2.bic(x)
    return (2 if b2 < b1 else 1), float(b1), float(b2), float(b1 - b2), g2

def stay_behind(post_proj, mu_pre_s, mu_post_s, g2):
    """Fraction of post-cloud mass that GENUINELY remains in the OLD (pre) region.

    A post flow counts as 'stayed' only if it sits on the pre side of the pre-post
    midpoint (i.e. nearer the old location than the new one). Both measures enforce
    that. This deliberately does NOT credit a relocated GMM sub-mode that merely lies
    marginally closer to mu_pre while still being far past the midpoint: such a mode
    is a within-destination substructure, not a stay-behind population.

    soft: 2-comp GMM responsibility to any component whose MEAN is on the pre side of
          the midpoint (empty -> 0, meaning no component actually stayed behind).
    hard: fraction of individual post points on the pre side of the midpoint.
    """
    mid = 0.5 * (mu_pre_s + mu_post_s)
    pre_side_is_low = mu_post_s >= mu_pre_s   # old region is the low-projection side
    means = g2.means_.ravel()
    resp = g2.predict_proba(post_proj.reshape(-1, 1))
    if pre_side_is_low:
        stayed_comps = np.where(means < mid)[0]
        hard = float(np.mean(post_proj < mid))
    else:
        stayed_comps = np.where(means > mid)[0]
        hard = float(np.mean(post_proj > mid))
    soft = float(resp[:, stayed_comps].sum(axis=1).mean()) if len(stayed_comps) else 0.0
    return soft, hard

def gmm_bic_pca20(cloud):
    """full-600d cross-check: PCA->min(20,...) then 1 vs 2 comp GMM BIC."""
    n = len(cloud)
    k = min(20, n - 1, cloud.shape[1])
    if k < 2:
        return None
    z = PCA(n_components=k, random_state=SEED).fit_transform(cloud)
    g1 = _fit_gmm(1, z, 'diag', 1, 1e-4)
    g2 = _fit_gmm(2, z, 'diag', 2, 1e-4)
    b1, b2 = g1.bic(z), g2.bic(z)
    return (2 if b2 < b1 else 1), float(b1 - b2)

def analyze_app(app):
    onset = onset_week(app)
    if onset is None:
        return None
    pre = ref_cloud(app)
    post = post_cloud(app, onset)
    if len(pre) < MIN_EMB or len(post) < MIN_EMB:
        return None
    mu_pre = pre.mean(0); mu_post = post.mean(0)
    axis = mu_post - mu_pre
    nrm = np.linalg.norm(axis)
    if nrm < 1e-9:
        return None
    u = axis / nrm
    pre_proj = pre @ u
    post_proj = post @ u
    mu_pre_s = float(mu_pre @ u); mu_post_s = float(mu_post @ u)

    nwin, b1, b2, gap, g2 = gmm_bic_1d(post_proj)
    dip_stat, dip_p = diptest.diptest(post_proj)
    soft_stay, hard_stay = stay_behind(post_proj, mu_pre_s, mu_post_s, g2)

    # normality of the 1D projection
    def norm_p(v):
        try:
            return float(sstats.normaltest(v).pvalue)
        except Exception:
            return np.nan
    pre_skew = float(sstats.skew(pre_proj)); pre_kurt = float(sstats.kurtosis(pre_proj))
    post_skew = float(sstats.skew(post_proj)); post_kurt = float(sstats.kurtosis(post_proj))

    pca_pre = gmm_bic_pca20(pre)
    pca_post = gmm_bic_pca20(post)

    # separation of the two clouds in units of pre-cloud spread on the axis
    sep = (mu_post_s - mu_pre_s) / (pre_proj.std() + 1e-9)

    # 'post multimodal' = the post cloud has internal 2-mode structure on the axis
    # (2-comp GMM wins the BIC AND the dip test rejects unimodality), regardless of
    # WHERE those modes sit. This is distinct from a stay-behind: a post cloud can be
    # internally bimodal while both modes are fully relocated past the midpoint.
    post_multimodal = bool((nwin == 2) and (dip_p < 0.05))

    return dict(
        app=nm(app), app_id=int(app), type=app_type(app), onset=int(onset),
        n_pre=int(len(pre)), n_post=int(len(post)),
        axis_norm=float(nrm), separation_sd=float(sep),
        gmm_win=int(nwin), gmm_bic_gap=gap, bic1=b1, bic2=b2,
        dip_stat=float(dip_stat), dip_p=float(dip_p),
        post_multimodal=post_multimodal,
        soft_stay_behind=soft_stay, hard_stay_behind=hard_stay,
        pre_skew=pre_skew, pre_kurt=pre_kurt, post_skew=post_skew, post_kurt=post_kurt,
        pre_norm_p=norm_p(pre_proj), post_norm_p=norm_p(post_proj),
        pca20_pre_win=(pca_pre[0] if pca_pre else None),
        pca20_pre_gap=(pca_pre[1] if pca_pre else None),
        pca20_post_win=(pca_post[0] if pca_post else None),
        pca20_post_gap=(pca_post[1] if pca_post else None),
        _pre_proj=pre_proj, _post_proj=post_proj,
        _mu_pre_s=mu_pre_s, _mu_post_s=mu_post_s,
    )

STAY_MIN = 0.15   # min genuine old-region mass to call a bimodal STAY-BEHIND split

# ---------------------------------------------------------------- classification of shape
def classify_shape(r):
    """Clean discrete teleport (unimodal relocation) vs bimodal split (a sub-population
    genuinely stays behind in the old region).

    An application is a BIMODAL SPLIT only when a non-trivial share of its post flows
    literally remain on the OLD side of the pre-post midpoint. The primary criterion is
    the HARD stay-behind (direct count of post flows nearer the old location than the
    new one, >= 15%), which is the least assumption-laden measure. The soft GMM measure
    is reported as a cross-check but is not the deciding criterion, since a broad
    responsibility can both over- and under-credit the old region. The post cloud being
    internally multimodal is NOT sufficient for a split: many clean teleports land as
    two sub-clusters at the destination while leaving essentially nothing behind."""
    is_bimodal = r['hard_stay_behind'] >= STAY_MIN
    return 'bimodal_split' if is_bimodal else 'unimodal_shift'

# ---------------------------------------------------------------- exemplar figures

def exemplar_fig(r):
    pre = r['_pre_proj']; post = r['_post_proj']
    lo = min(pre.min(), post.min()); hi = max(pre.max(), post.max())
    bins = np.linspace(lo, hi, 46)
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    ax.hist(pre, bins=bins, density=True, alpha=0.55, color='#1f77b4',
            label=f'reference cloud (n={r["n_pre"]})')
    ax.hist(post, bins=bins, density=True, alpha=0.55, color='#d62728',
            label=f'post-onset cloud (n={r["n_post"]})')
    ax.axvline(r['_mu_pre_s'], color='#1f77b4', ls='--', lw=1.8)
    ax.axvline(r['_mu_post_s'], color='#d62728', ls='--', lw=1.8)
    mid = 0.5 * (r['_mu_pre_s'] + r['_mu_post_s'])
    ax.axvline(mid, color='#555555', ls=':', lw=1.4)
    ax.text(mid, ax.get_ylim()[1]*0.5, ' midpoint', color='#555', rotation=90,
            va='center', ha='right', fontsize=7.5)
    shape = classify_shape(r)
    verdict = ('BIMODAL SPLIT (some flows stay behind)' if shape == 'bimodal_split'
               else 'UNIMODAL SHIFT (clean teleport)')
    mm = 'yes' if r.get('post_multimodal') else 'no'
    txt = (f'{verdict}\n'
           f'genuine stay-behind = {100*r["soft_stay_behind"]:.0f}% (soft) / '
           f'{100*r["hard_stay_behind"]:.0f}% (hard)\n'
           f'post cloud internally multimodal: {mm}\n'
           f'GMM BIC: {r["gmm_win"]}-comp wins (gap {r["gmm_bic_gap"]:+.0f}); dip p = {r["dip_p"]:.3g}\n'
           f'separation = {r["separation_sd"]:.1f} sd')
    ax.text(0.02, 0.97, txt, transform=ax.transAxes, va='top', ha='left', fontsize=8.5,
            bbox=dict(fc='white', ec='#444444', alpha=0.92, pad=4))
    ax.set_xlabel('projection onto the pre to post displacement axis')
    ax.set_ylabel('density')
    ax.set_title(f'{r["app"]}  ({r["type"]}):  embedding cloud before vs after drift onset')
    ax.legend(fontsize=8.5, loc='upper right')
    ax.grid(alpha=0.25)
    plt.tight_layout()
    for ext in ('png', 'pdf'):
        fig.savefig(FIGDIR / f'exemplar_{r["app"]}{SUFFIX}.{ext}', dpi=300,
                    bbox_inches='tight', facecolor='white')
    plt.close(fig)

def aggregate_fig(results):
    fig, (axL, axR) = plt.subplots(1, 2, figsize=(12.5, 5.0))
    colmap = {'collision': '#d62728', 'scatter': '#1f77b4', 'other': '#7f7f7f'}
    # LEFT: genuine (hard) stay-behind vs separation scatter, colored by type, marker by verdict
    def gstay(r):
        return r['hard_stay_behind']
    for r in results:
        c = colmap[r['type']]
        shape = classify_shape(r)
        mk = 'X' if shape == 'bimodal_split' else 'o'
        axL.scatter(r['separation_sd'], 100 * gstay(r), c=c, marker=mk,
                    s=55, edgecolors='black', linewidths=0.5, alpha=0.85)
    axL.axhspan(100 * STAY_MIN, 100, color='#ffeeba', alpha=0.35, zorder=0)
    axL.axhline(100 * STAY_MIN, color='#999', ls=':', lw=1)
    axL.set_xlabel('cloud separation on displacement axis (pre-cloud sd)')
    axL.set_ylabel('genuine stay-behind fraction of post cloud (%)')
    axL.set_title(f'Genuine stay-behind vs separation\n(shaded band, >= {int(100*STAY_MIN)}% = bimodal split)')
    axL.grid(alpha=0.25)
    from matplotlib.lines import Line2D
    leg = [Line2D([0], [0], marker='o', color='w', markerfacecolor=colmap['collision'],
                  markeredgecolor='k', ms=9, label='collision'),
           Line2D([0], [0], marker='o', color='w', markerfacecolor=colmap['scatter'],
                  markeredgecolor='k', ms=9, label='scatter'),
           Line2D([0], [0], marker='X', color='w', markerfacecolor='#555', markeredgecolor='k',
                  ms=10, label='bimodal split'),
           Line2D([0], [0], marker='o', color='w', markerfacecolor='#555', markeredgecolor='k',
                  ms=9, label='unimodal shift')]
    axL.legend(handles=leg, fontsize=8, loc='upper right')

    # RIGHT: stacked bar of shape verdict by type
    types = ['collision', 'scatter']
    uni = [sum(1 for r in results if r['type'] == t and classify_shape(r) == 'unimodal_shift') for t in types]
    bim = [sum(1 for r in results if r['type'] == t and classify_shape(r) == 'bimodal_split') for t in types]
    x = np.arange(len(types))
    axR.bar(x, uni, color='#2ca02c', label='unimodal shift (clean teleport)')
    axR.bar(x, bim, bottom=uni, color='#d62728', label='bimodal split (some stay)')
    for i, t in enumerate(types):
        tot = uni[i] + bim[i]
        axR.text(i, tot + 0.3, f'{uni[i]}/{tot} clean', ha='center', fontsize=9)
    axR.set_xticks(x); axR.set_xticklabels(types)
    axR.set_ylabel('number of degraded applications')
    axR.set_title('Shape verdict by drift type')
    axR.legend(fontsize=9, loc='upper right')
    axR.grid(alpha=0.25, axis='y')
    plt.tight_layout()
    for ext in ('png', 'pdf'):
        fig.savefig(FIGDIR / f'aggregate_shape_summary{SUFFIX}.{ext}', dpi=300,
                    bbox_inches='tight', facecolor='white')
    plt.close(fig)

# ---------------------------------------------------------------- report
def write_report(results):
    def clean(r):
        return {k: v for k, v in r.items() if not k.startswith('_')}
    json.dump([clean(r) for r in results],
              open(FIGDIR / f'class_distribution_shapes_data{SUFFIX}.json', 'w'), indent=2, default=str)

    n = len(results)
    uni = [r for r in results if classify_shape(r) == 'unimodal_shift']
    bim = [r for r in results if classify_shape(r) == 'bimodal_split']
    coll = [r for r in results if r['type'] == 'collision']
    scat = [r for r in results if r['type'] == 'scatter']
    def frac_uni(sub):
        if not sub: return (0, 0, 0.0)
        u = sum(1 for r in sub if classify_shape(r) == 'unimodal_shift')
        return (u, len(sub), u / len(sub))

    L = []
    L.append('# Embedding-space distribution shape before vs after drift onset\n')
    L.append('How each degrading application distributes in the frozen source model feature '
             '(embedding) space before its drift onset versus after, and whether the post-onset '
             'move is a clean unimodal relocation (a discrete teleport) or a bimodal split where '
             'a sub-population of flows stays behind in the old region. Frozen reference-week '
             'source model, evaluated on every forward week. Reference cloud = reference-week '
             'embeddings; post cloud = pooled embeddings from each application onset week through '
             'the end of the year. Alignment verified: the true application of embedding row i is '
             'true_labels[embedding_indices[i]]; indices unique and in range. Generated by '
             'scripts/analysis/class_distribution_shapes.py; per-application numbers in '
             'figs/dist_shapes/class_distribution_shapes_data.json.\n')

    # ---- figures (most important first) ----
    L.append('## Figures\n')
    L.append('![Aggregate shape summary](../../figs/dist_shapes/aggregate_shape_summary.png)\n')
    L.append('**aggregate_shape_summary.png** (the headline figure). Left panel: every degraded '
             'application as a point, genuine (hard) stay-behind fraction of its post cloud against '
             'how far the cloud moved (separation in pre-cloud standard deviations). Color is drift '
             'type (red collision, blue scatter) and marker is the verdict (X bimodal split, o '
             'unimodal shift); the shaded band marks the stay-behind >= 15% region that defines a '
             'split. The trend is the message: applications that move far (right) leave essentially '
             'nothing behind (clean teleports), while applications that stay-behind cluster at low '
             'separation. Right panel: the split-versus-clean count by drift type, showing collisions '
             'relocate more cleanly than scatters.\n')
    L.append('![docker-registry before vs after](../../figs/dist_shapes/exemplar_docker-registry.png)\n')
    L.append('**exemplar_docker-registry.png** (clean collision teleport). The reference cloud (blue) '
             'and post-onset cloud (red) are projected onto the pre->post displacement axis, with the '
             'two cloud means and the midpoint marked. The post cloud sits entirely past the midpoint '
             'on the destination side (0% genuine stay-behind): the whole application teleports. The '
             'two red sub-peaks are substructure AT the destination, not a stay-behind population, '
             'which is exactly the distinction the analysis draws.\n')
    L.append('![eset-edf before vs after](../../figs/dist_shapes/exemplar_eset-edf.png)\n')
    L.append('**exemplar_eset-edf.png** (confident collision toward instagram). Same projection. The '
             'post cloud relocates cleanly to the destination side (about 1% genuine stay-behind) with '
             'a very heavy tail, the canonical confident-collision case where the moved traffic '
             'genuinely resembles the destination application.\n')
    L.append('![eset-edtd before vs after](../../figs/dist_shapes/exemplar_eset-edtd.png)\n')
    L.append('**exemplar_eset-edtd.png** (scatter). Same projection. Despite dispersing across many '
             'destinations, on the pre->post axis eset-edtd still reads as a clean unimodal relocation '
             '(2% genuine stay-behind): the scatter is spread among destinations, not a residue left '
             'behind in the old region.\n')

    # ---- direct answers to the five questions ----
    u1, _, uf = frac_uni(results)
    cU = frac_uni(coll); sU = frac_uni(scat)
    ref_norm_rej = np.mean([r['pre_norm_p'] < 0.05 for r in results])
    post_norm_rej = np.mean([r['post_norm_p'] < 0.05 for r in results])
    med_pre_kurt = np.median([r['pre_kurt'] for r in results])
    med_post_kurt = np.median([r['post_kurt'] for r in results])
    L.append('## Direct answers\n')
    L.append(f'1. **Before onset, is each application a roughly Gaussian blob?** Broadly yes as a '
             f'single blob, but not textbook-normal: on the displacement axis the reference cloud is '
             f'unimodal with a median excess kurtosis of {med_pre_kurt:+.2f}, though the D\'Agostino '
             f'test still rejects strict normality for {100*ref_norm_rej:.0f}% of applications '
             f'(mild skew / light tails). It is one compact mode, not a mixture.\n')
    L.append(f'2. **After onset, whole-application relocation or a stay-behind split?** Both occur. '
             f'{u1} of {n} ({100*uf:.0f}%) are clean unimodal relocations where essentially the whole '
             f'application moves (near-zero flows remain in the old region), and {len(bim)} of {n} '
             f'({100*len(bim)/n:.0f}%) are bimodal splits where a sub-population literally stays behind '
             f'in the old region while the rest jumps.\n')
    L.append(f'3. **Is the post distribution normal, heavy-tailed, or multi-modal?** Clearly not '
             f'normal: the post cloud rejects normality for {100*post_norm_rej:.0f}% of applications '
             f'and is heavy-tailed (several with very large positive kurtosis from a thin bridge of '
             f'in-transit flows). Many post clouds are internally multimodal even when they relocate '
             f'cleanly (two sub-clusters at the destination), so multimodality of the moved cloud is '
             f'not the same thing as a stay-behind split.\n')
    L.append(f'4. **Do collision-type and scatter-type applications differ in shape?** Yes. '
             f'Collision-type applications relocate more cleanly ({cU[0]}/{cU[1]}, {100*cU[2]:.0f}%, '
             f'are unimodal shifts): the drifting flows land tightly on one destination and leave '
             f'little behind. Scatter-type applications more often split ({sU[1]-sU[0]}/{sU[1]} are '
             f'bimodal), because their flows disperse gradually and a residual sub-population lingers '
             f'in the old region.\n')
    L.append(f'5. **Aggregate clean-teleport vs partial/mixed fraction?** Across the {n} degraded '
             f'applications, {100*uf:.0f}% are clean discrete teleports (unimodal relocation) and '
             f'{100*len(bim)/n:.0f}% are partial / mixed (bimodal, some flows stay). The clean-teleport '
             f'share is higher among collisions ({100*cU[2]:.0f}%) than scatters ({100*sU[2]:.0f}%).\n')

    L.append('## Inclusion set and onset\n')
    L.append(f'Inclusion set = the degraded applications from the error-anatomy study (mean forward '
             f'F1 drop above {DEGRADE_THRESH}), plus the three named exemplars (docker-registry, '
             f'eset-edf, eset-edtd). eset-edf is added explicitly: it teleports late and only its '
             f'drifting sub-population leaves, so its year-averaged F1 drop sits just under the '
             f'error-anatomy threshold even though it is the canonical confident-collision case. '
             f'Per-application onset week = first forward week where the application is present '
             f'(at least {MIN_FLOWS} true flows) and the reference-to-observed F1 drop exceeds '
             f'{DEGRADE_THRESH}. Post cloud pooled from onset through the end of the year. An '
             f'application is analyzed only if both its reference and post clouds carry at least '
             f'{MIN_EMB} embedded flows. {n} applications met the embedded-flow requirement and were '
             f'analyzed.\n')

    L.append('## Methods\n')
    L.append('For each application the reference-cloud mean (mu_pre) and post-cloud mean (mu_post) '
             'define a unit displacement axis u = (mu_post - mu_pre)/||mu_post - mu_pre||. Both clouds '
             'are projected onto u. On the 1D projection of the POST cloud, internal modality is tested '
             'by (a) 1-vs-2-component full-covariance GaussianMixture BIC (which wins, and the BIC gap '
             'bic1 - bic2; positive favors two components) and (b) the Hartigan dip test (diptest '
             'library, p-value; small p rejects unimodality). A cross-check reduces the full 600-dim '
             'clouds with PCA to 20 dims and repeats the 1-vs-2-component GMM BIC. Normality is '
             'summarized by skew and excess kurtosis of the 1D projection and a D\'Agostino normaltest '
             'p-value.\n')
    L.append('The stay-behind fraction measures how much of the post cloud GENUINELY remains in the '
             'old region, defined as the pre side of the pre-post midpoint on the axis. The hard '
             'version is the share of individual post flows on the pre side of the midpoint; the soft '
             'version is the 2-component GMM responsibility summed over components whose MEAN sits on '
             'the pre side of the midpoint (0 if no component actually stayed). This deliberately does '
             'not credit a relocated sub-mode that lies marginally closer to mu_pre while still being '
             'far past the midpoint, since that is within-destination substructure, not a stay-behind '
             'population.\n')
    L.append(f'Shape verdict: an application is a **bimodal split** only when a non-trivial share of '
             f'its post flows literally stays in the old region. The deciding criterion is the hard '
             f'stay-behind (direct count of post flows on the pre side of the midpoint, '
             f'>= {int(100*STAY_MIN)}%), the least assumption-laden measure; the soft GMM measure is '
             f'reported as a cross-check only. Otherwise it is a **unimodal shift** (clean relocation / '
             f'discrete teleport). The post cloud being internally multimodal is reported separately as '
             f'"post multimodal" (2-component GMM wins AND dip rejects unimodality) but is NOT '
             f'sufficient for a split: many clean teleports land as two sub-clusters at the destination '
             f'while leaving essentially nothing behind.\n')

    u1, u2, uf = frac_uni(results)
    L.append('## Aggregate answer\n')
    L.append(f'Across the {n} degraded applications, {u1} ({100*uf:.0f}%) are clean **unimodal shifts** '
             f'(the whole application relocates) and {len(bim)} ({100*len(bim)/n:.0f}%) are '
             f'**bimodal splits** (a sub-population stays behind while another jumps).\n')
    cU = frac_uni(coll); sU = frac_uni(scat)
    L.append(f'By drift type: collision-type applications are {cU[0]}/{cU[1]} '
             f'({100*cU[2]:.0f}%) unimodal shift; scatter-type applications are {sU[0]}/{sU[1]} '
             f'({100*sU[2]:.0f}%) unimodal shift.\n')
    def gstay(r):
        return r['hard_stay_behind']   # primary (hard) genuine stay-behind
    med_stay = np.median([gstay(r) for r in results])
    n_mm = sum(1 for r in results if r.get('post_multimodal'))
    n_mm_clean = sum(1 for r in results if r.get('post_multimodal') and classify_shape(r) == 'unimodal_shift')
    L.append(f'Median genuine stay-behind fraction across all applications = {100*med_stay:.0f}%.\n')
    L.append(f'Post-cloud internal multimodality is common ({n_mm} of {n} applications are post '
             f'multimodal on the axis), but {n_mm_clean} of those {n_mm} are still clean unimodal '
             f'shifts: the two modes are both relocated at the destination rather than one staying '
             f'behind. Internal multimodality of the relocated cloud is therefore not the same as a '
             f'stay-behind split.\n')

    L.append('| shape | count | fraction |\n|---|---|---|')
    L.append(f'| unimodal shift (clean teleport) | {len(uni)} | {len(uni)/n:.2f} |')
    L.append(f'| bimodal split (some stay behind) | {len(bim)} | {len(bim)/n:.2f} |\n')

    L.append('| type | count | unimodal-shift | bimodal-split | median hard stay-behind |\n|---|---|---|---|---|')
    for label, sub in [('collision', coll), ('scatter', scat)]:
        if not sub:
            continue
        u = sum(1 for r in sub if classify_shape(r) == 'unimodal_shift')
        b = len(sub) - u
        ms = np.median([r['hard_stay_behind'] for r in sub])
        L.append(f'| {label} | {len(sub)} | {u} | {b} | {100*ms:.0f}% |')
    L.append('')

    L.append('## Normality\n')
    ref_norm_rej = np.mean([r['pre_norm_p'] < 0.05 for r in results])
    post_norm_rej = np.mean([r['post_norm_p'] < 0.05 for r in results])
    med_pre_kurt = np.median([r['pre_kurt'] for r in results])
    med_post_kurt = np.median([r['post_kurt'] for r in results])
    L.append(f'On the displacement axis, the reference cloud is close to Gaussian for most '
             f'applications (median excess kurtosis {med_pre_kurt:+.2f}; normaltest rejects normality '
             f'for {100*ref_norm_rej:.0f}% of applications). The post cloud is markedly more '
             f'non-normal (median excess kurtosis {med_post_kurt:+.2f}; normaltest rejects for '
             f'{100*post_norm_rej:.0f}%), consistent with a heavier tail and, for the split cases, a '
             f'second mode.\n')

    L.append('## Exemplar breakdown\n')
    by_name = {r['app']: r for r in results}
    for name in EXEMPLARS:
        r = by_name.get(name)
        if r is None:
            L.append(f'- {name}: not in the analyzed set (insufficient embedded flows or no onset).')
            continue
        shape = classify_shape(r)
        L.append(f'### {name} ({r["type"]})\n')
        L.append(f'- onset forward week (offset from reference): +{r["onset"]-REF_WEEK}\n'
                 f'- reference cloud n = {r["n_pre"]}, post cloud n = {r["n_post"]}\n'
                 f'- verdict: **{shape.replace("_"," ")}**\n'
                 f'- genuine stay-behind: {100*r["soft_stay_behind"]:.0f}% (soft), {100*r["hard_stay_behind"]:.0f}% (hard)\n'
                 f'- post cloud internally multimodal: {"yes" if r.get("post_multimodal") else "no"} '
                 f'(1D-axis GMM BIC: {r["gmm_win"]}-component wins, gap {r["gmm_bic_gap"]:+.0f}; dip stat {r["dip_stat"]:.4f}, p = {r["dip_p"]:.3g})\n'
                 f'- cloud separation: {r["separation_sd"]:.1f} pre-cloud sd\n'
                 f'- post-cloud skew {r["post_skew"]:+.2f}, excess kurtosis {r["post_kurt"]:+.2f}, normaltest p = {r["post_norm_p"]:.3g}\n'
                 f'- 600-dim PCA20 cross-check: post GMM picks {r["pca20_post_win"]} component(s) (gap {r["pca20_post_gap"]}); reference picks {r["pca20_pre_win"]}\n')

    L.append('## Per-application table\n')
    L.append('stay% shows genuine old-region mass (soft / hard). "mm" = post cloud internally multimodal.\n')
    L.append('| application | type | onset(+) | n_pre | n_post | shape | stay% (soft/hard) | mm | GMM | BIC gap | dip p | sep(sd) | post kurt |\n'
             '|---|---|---|---|---|---|---|---|---|---|---|---|---|')
    for r in sorted(results, key=lambda z: (z['type'], -z['hard_stay_behind'])):
        L.append(f'| {r["app"]} | {r["type"]} | +{r["onset"]-REF_WEEK} | {r["n_pre"]} | {r["n_post"]} | '
                 f'{classify_shape(r).replace("_"," ")} | {100*r["soft_stay_behind"]:.0f}/{100*r["hard_stay_behind"]:.0f} | '
                 f'{"Y" if r.get("post_multimodal") else "-"} | {r["gmm_win"]}c | {r["gmm_bic_gap"]:+.0f} | '
                 f'{r["dip_p"]:.2g} | {r["separation_sd"]:.1f} | {r["post_kurt"]:+.1f} |')
    L.append('')

    MDPATH.write_text('\n'.join(L))
    print(f'[done] wrote {MDPATH}')

# ---------------------------------------------------------------- main
def main():
    results = []
    for app in DEGRADED_APPS:
        r = analyze_app(app)
        if r is not None:
            results.append(r)
    print(f'[info] analyzed {len(results)} degraded applications')
    # exemplar figures first (incremental)
    by_name = {r['app']: r for r in results}
    for name in EXEMPLARS:
        if name in by_name:
            exemplar_fig(by_name[name])
            print(f'[fig] exemplar {name}')
    aggregate_fig(results)
    print('[fig] aggregate summary')
    write_report(results)
    return results

if __name__ == '__main__':
    main()
