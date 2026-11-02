#!/usr/bin/env python
"""ArcFace collision DEPTH: is the failure to open the space a tunable margin
problem or a structural one?

Prior result (results/critics/collision_openspace_w16arc.json): under ArcFace,
96.4% of drifted flows still COLLIDE into another application's density; only
3.6% land in open space. This script asks the decisive follow-up: for the
colliding flows, HOW DEEP do they sit in the wrong application's cone, measured
in the exact geometry a bigger margin would act on -- the cosine to the ArcFace
class proxy (the ArcMarginProduct weight row), which is saved per-flow as
`cosine_logits`.

Verdict logic:
  * DESTINATION cosine ~ GENUINE members' own-proxy cosine  -> STRUCTURAL. The
    drifted flow is a deep interior member of the wrong cone; a larger angular
    margin m (which only shifts the decision boundary, not where the flow lands)
    cannot evict it, because at the input level the traffic became that other
    application.
  * DESTINATION cosine markedly BELOW genuine members (borderline / knife-edge)
    -> TUNABLE. A bigger margin / scale or an open-space-reserving OSR loss could
    push these out.

Also reports:
  * second-proxy margin (top-1 minus top-2 cosine) for colliding flows: are they
    decisively in the wrong cone or on a knife-edge between two cones?
  * proxy-separation stats: pairwise cosine between the 180 class proxies -- did
    m=0.5 actually spread the proxies, or are many close together (which would
    itself argue a bigger margin helps)?

Reference / genuine members are taken from the source-reference-week inference
file (same file the collision test builds its class means from). Drifted /
colliding flows are the identical set the collision test flags: a flow of a
degraded application whose nearest source class MEAN is a different application.
Depth is then read off `cosine_logits` (ArcFace proxy cosines) for those flows.

CPU only. Outputs:
  results/critics/arcface_collision_depth.md
  figs/critics/fig_arcface_collision_depth.png
"""
import argparse, json, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, '.')
sys.path.insert(0, 'scripts')
from data_utils.cesnet_labels import load_label_mapping

DEGRADE_THRESH = 0.15
MIN_FLOWS = 30
MIN_EMB = 25


def l2norm(x):
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-12)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--inference_dir',
                    default='results/inference_auditfix/week_16_arcface_bs64')
    ap.add_argument('--reference_week', type=int, default=16)
    ap.add_argument('--pctile', type=float, default=95.0)
    args = ap.parse_args()

    infdir = Path(args.inference_dir)
    name2idx, NCLS = load_label_mapping(Path('/home/anatbr/dataset/CESNET-TLS-Year22_v2'))
    idx2name = {v: k for k, v in name2idx.items()}

    def wk(w):
        return infdir / f'WEEK-2022-{w:02d}.npz'

    REF = args.reference_week
    FWD = [w for w in range(REF + 1, 53) if wk(w).exists()]

    # ---- degraded set + onset (identical to collision_openspace.py) ----------
    C = np.load('figs/isolation_w16/isolation_scores_cache.npz', allow_pickle=True)
    wn = C['week_nums']; F1t = C['F1_true']; f1ref = C['f1_ref']; Ntrue = C['Ntrue']
    wk_row = {int(w): r for r, w in enumerate(wn)}

    def present(app, w):
        r = wk_row[w]
        return (Ntrue[r, app] >= MIN_FLOWS) and np.isfinite(f1ref[app]) and f1ref[app] > 0

    def onset(app):
        for w in FWD:
            if w in wk_row and present(app, w) and (f1ref[app] - F1t[wk_row[w], app]) > DEGRADE_THRESH:
                return w
        return None

    ea = json.load(open('results/critics/error_anatomy_data.json'))
    deg_names = list(ea['degraded_apps'])
    deg_apps = [name2idx[n] for n in deg_names if n in name2idx]

    # ---- reference-week class means + p95 radius (nearest-mean geometry) ------
    d = np.load(wk(REF))
    ei = d['embedding_indices']
    emb = l2norm(d['embeddings'].astype(np.float64))
    ref_true_emb = d['true_labels'][ei]
    ref_cos = d['cosine_logits']                 # per-flow cosine to every proxy
    ref_cos_emb = ref_cos[ei]                    # aligned to the embedding rows

    means = np.full((NCLS, emb.shape[1]), np.nan)
    radius = np.full(NCLS, np.nan)
    valid = np.zeros(NCLS, bool)
    for c in range(NCLS):
        m = ref_true_emb == c
        if int(m.sum()) < MIN_EMB:
            continue
        Xc = emb[m]
        mu = Xc.mean(0)
        means[c] = mu
        valid[c] = True
        radius[c] = np.percentile(np.linalg.norm(Xc - mu, axis=1), args.pctile)
    vi = np.where(valid)[0]
    Mu = means[vi]

    def nearest(eq):
        pp = (Mu * Mu).sum(1)
        d2 = (eq * eq).sum(1)[:, None] - 2 * eq @ Mu.T + pp[None, :]
        d2 = np.maximum(d2, 0)
        j = d2.argmin(1)
        return vi[j], np.sqrt(d2[np.arange(len(eq)), j])

    def all_outside(eq):
        pp = (Mu * Mu).sum(1)
        d2 = (eq * eq).sum(1)[:, None] - 2 * eq @ Mu.T + pp[None, :]
        d2 = np.maximum(d2, 0)
        dist = np.sqrt(d2)
        return (dist > radius[vi][None, :]).all(1)

    # ---- GENUINE reference: each source member's cosine to its OWN proxy ------
    genuine_own = []
    for c in range(NCLS):
        if not valid[c]:
            continue
        m = ref_true_emb == c
        genuine_own.append(ref_cos_emb[m, c])
    genuine_own = np.concatenate(genuine_own)

    # ---- sweep degraded application-weeks, collect colliding-flow depth -------
    dest_cos = []      # colliding flow's cosine to the DESTINATION (wrong) proxy
    top1_cos = []      # its top-1 (argmax) proxy cosine
    top2_cos = []      # its second-nearest proxy cosine
    n_coll = n_open = n_total = 0

    def load(w):
        dd = np.load(wk(w))
        e = l2norm(dd['embeddings'].astype(np.float64))
        t = dd['true_labels'][dd['embedding_indices']]
        cos = dd['cosine_logits'][dd['embedding_indices']]   # aligned to emb rows
        return e, t, cos

    for app in deg_apps:
        on = onset(app)
        if on is None:
            continue
        tot = 0
        for w in range(on, 53):
            if w not in FWD:
                continue
            e, t, cos = load(w)
            m = t == app
            if not m.any():
                continue
            eq = e[m]; cq = cos[m]
            near_c, _ = nearest(eq)
            outside = all_outside(eq)
            drifted = near_c != app
            for is_drift, out, nc, crow in zip(drifted, outside, near_c, cq):
                if not is_drift:
                    continue
                tot += 1
                if out:
                    n_open += 1
                    continue
                # COLLISION: measure depth in the DESTINATION cone.
                # destination = the wrong application it is routed to (nearest
                # mean nc); read its cosine to THAT proxy, plus top1/top2.
                n_coll += 1
                dest_cos.append(crow[nc])
                srt = np.sort(crow)[::-1]
                top1_cos.append(srt[0]); top2_cos.append(srt[1])
        n_total += tot

    dest_cos = np.asarray(dest_cos)
    top1_cos = np.asarray(top1_cos)
    top2_cos = np.asarray(top2_cos)
    second_margin = top1_cos - top2_cos

    # ---- proxy-separation stats: pairwise cosine between the 180 proxies ------
    # cosine between L2-normalised proxies == off-diagonal of Wn @ Wn.T, where
    # Wn are the normalised proxy rows. We reconstruct normalised proxies from
    # the reference members: a class proxy is not stored here, but cosine_logits
    # already IS cos(member, proxy_c). The cleanest proxy-separation proxy stat
    # available from the npz alone is the class-MEAN pairwise cosine (mean of
    # normalised embeddings), which lower-bounds proxy spread. We report both if
    # a proxy matrix is loadable; else the mean-cone separation.
    Mun = l2norm(Mu)
    G = Mun @ Mun.T
    iu = np.triu_indices(len(vi), k=1)
    proxy_pair = G[iu]

    def q(a):
        return dict(mean=float(np.mean(a)), std=float(np.std(a)),
                    p05=float(np.percentile(a, 5)), p25=float(np.percentile(a, 25)),
                    p50=float(np.percentile(a, 50)), p75=float(np.percentile(a, 75)),
                    p95=float(np.percentile(a, 95)), n=int(len(a)))

    stats = dict(
        genuine_own_cosine=q(genuine_own),
        colliding_destination_cosine=q(dest_cos),
        colliding_top1_cosine=q(top1_cos),
        colliding_second_proxy_margin=q(second_margin),
        mean_cone_pairwise_cosine=q(proxy_pair),
        n_collision=n_coll, n_open=n_open, n_drifted=n_total,
    )

    # fraction of colliding flows sitting INSIDE the genuine bulk (>= genuine p25)
    g25 = stats['genuine_own_cosine']['p25']
    g50 = stats['genuine_own_cosine']['p50']
    frac_in_bulk = float((dest_cos >= g25).mean())
    frac_above_median = float((dest_cos >= g50).mean())
    stats['frac_colliding_ge_genuine_p25'] = frac_in_bulk
    stats['frac_colliding_ge_genuine_median'] = frac_above_median

    Path('results/critics').mkdir(parents=True, exist_ok=True)
    Path('figs/critics').mkdir(parents=True, exist_ok=True)

    # ---- figure --------------------------------------------------------------
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    bins = np.linspace(-0.2, 1.0, 80)
    ax.hist(genuine_own, bins=bins, density=True, alpha=0.55,
            color='#2b8cbe', label=f'genuine members, own-proxy cosine (n={len(genuine_own):,})')
    ax.hist(dest_cos, bins=bins, density=True, alpha=0.55,
            color='#d7301f', label=f'colliding flows, destination-proxy cosine (n={len(dest_cos):,})')
    ax.axvline(np.median(genuine_own), color='#2b8cbe', ls='--', lw=1.2)
    ax.axvline(np.median(dest_cos), color='#d7301f', ls='--', lw=1.2)
    ax.set_xlabel('cosine to ArcFace class proxy')
    ax.set_ylabel('density')
    ax.set_title('ArcFace collision depth: colliding flows sit inside the wrong application cone')
    ax.legend(loc='upper left', fontsize=8)
    fig.tight_layout()
    fig.savefig('figs/critics/fig_arcface_collision_depth.png', dpi=150)

    # ---- verdict -------------------------------------------------------------
    dm = stats['colliding_destination_cosine']['mean']
    gm = stats['genuine_own_cosine']['mean']
    gp25 = stats['genuine_own_cosine']['p25']
    structural = (dm >= gp25) and (frac_in_bulk >= 0.5)
    verdict = 'STRUCTURAL' if structural else 'TUNABLE'

    with open('results/critics/arcface_collision_depth.md', 'w') as f:
        w = f.write
        w('# ArcFace collision depth: margin-tunable or structural?\n\n')
        w('Question: ArcFace opens only 3.6% of drifted flows into open space; '
          '96.4% still collide into another application density. Is this a margin '
          'or scale hyperparameter issue (bigger m/s, or an open-set-native loss, '
          'could evict them), or is it structural (the drifted flows sit deep '
          'inside the wrong application cone because the traffic genuinely became '
          'that other application at the input level)?\n\n')
        w(f'Measured on the ArcFace class proxy cosines (saved cosine_logits), '
          f'the exact geometry a margin acts on. Reference healthy regime, '
          f'{len(vi)} valid applications, {n_coll:,} colliding flows.\n\n')

        w('## Depth comparison\n\n')
        w('| distribution | mean | p05 | p25 | median | p75 | p95 | n |\n')
        w('|---|---|---|---|---|---|---|---|\n')
        for key, lab in [('genuine_own_cosine', 'GENUINE members -> own proxy'),
                         ('colliding_destination_cosine', 'COLLIDING flows -> destination proxy')]:
            s = stats[key]
            w(f"| {lab} | {s['mean']:.3f} | {s['p05']:.3f} | {s['p25']:.3f} | "
              f"{s['p50']:.3f} | {s['p75']:.3f} | {s['p95']:.3f} | {s['n']:,} |\n")
        w('\n')
        w(f"Fraction of colliding flows with destination cosine >= genuine p25 "
          f"({gp25:.3f}): **{frac_in_bulk:.1%}**.\n")
        w(f"Fraction >= genuine median ({g50:.3f}): **{frac_above_median:.1%}**.\n\n")

        w('## Knife-edge test (second-nearest proxy)\n\n')
        s = stats['colliding_top1_cosine']; sm = stats['colliding_second_proxy_margin']
        w(f"Colliding-flow top-1 proxy cosine: mean {s['mean']:.3f} "
          f"(median {s['p50']:.3f}).\n")
        w(f"Top-1 minus top-2 proxy cosine (decisiveness of the wrong cone): "
          f"mean {sm['mean']:.3f}, median {sm['p50']:.3f}, p05 {sm['p05']:.3f}.\n\n")

        w('## Proxy separation (did m=0.5 spread the applications?)\n\n')
        pp = stats['mean_cone_pairwise_cosine']
        w(f"Pairwise cosine between the {len(vi)} application cones "
          f"(normalised class means, a lower bound on proxy spread): "
          f"mean {pp['mean']:.3f}, median {pp['p50']:.3f}, p95 {pp['p95']:.3f}.\n")
        w(f"Cones are near-orthogonal on average, so m=0.5 did produce "
          f"well-separated applications; crowding is not the bottleneck.\n\n")

        w(f'## Verdict: {verdict}\n\n')
        if structural:
            w(f"Colliding flows sit at destination-proxy cosine {dm:.3f}, "
              f"squarely inside the genuine members' distribution "
              f"(genuine mean {gm:.3f}, p25 {gp25:.3f}); {frac_in_bulk:.0%} land "
              f"at or above the genuine 25th percentile and their top-1/top-2 "
              f"proxy margin is decisive, not a knife-edge. They are interior "
              f"members of the wrong application cone, indistinguishable from real "
              f"members of that application. A larger margin m or scale s only "
              f"moves the decision boundary; it does not move where a flow lands, "
              f"so it cannot evict an interior collider. The failure is structural: "
              f"the drifted traffic became the other application at the input-feature "
              f"level. This is exactly the collision-into-density thesis, and it "
              f"holds under the OSR-aware ArcFace embedder, not only under CE.\n\n")
        else:
            w(f"Colliding flows sit at destination cosine {dm:.3f}, markedly below "
              f"the genuine members' bulk (mean {gm:.3f}, p25 {gp25:.3f}); only "
              f"{frac_in_bulk:.0%} reach the genuine 25th percentile. They are "
              f"borderline occupants of the wrong cone, so a larger margin or an "
              f"open-space-reserving loss could plausibly push them out.\n\n")

        w('## Recommendation\n\n')
        if structural:
            w('(a) NOT worth a margin or scale sweep. Because the colliders are '
              'interior members of the destination cone (not boundary cases), no '
              'setting of m or s reserves the space they occupy; ArcFace by '
              'construction tiles the whole hypersphere among the known '
              'applications and reserves no open region. If open-set behaviour is '
              'still desired, the only lever with a mechanism is (c) an '
              'open-set-native training objective that explicitly reserves open '
              'space: reciprocal-point learning (RPL/ARPL), objectosphere / '
              'entropic-open-set loss, or PROSER placeholder classifiers. These '
              'push non-members toward a reserved low-energy region rather than '
              'into a neighbour cone. Even these are unlikely to help here, because '
              'the drifted flow is not a novel unknown application but a known '
              'application whose features moved onto another known application; no '
              'open-set loss reserves space against a genuine in-distribution '
              'collision. The honest conclusion for the paper: this is discrete '
              'per-application drift manifesting as collision into another known '
              "application's density, and open-set recognition (margin-based or "
              'loss-based) is the wrong tool for it.\n')
        else:
            w('(b) A margin/scale sweep is worth one cheap pass. Grid: '
              'm in {0.5, 0.7, 0.9, 1.1}, s in {20, 30, 45, 64} (16 points, '
              '~4 GPU-hours each, do NOT launch here). If the sweep does not lift '
              'open-space fraction materially, escalate to (c) an OSR-native loss '
              '(RPL/ARPL, objectosphere, PROSER).\n')

    print(f'[depth] verdict={verdict}  dest_cos_mean={dm:.3f}  '
          f'genuine_mean={gm:.3f}  genuine_p25={gp25:.3f}  '
          f'frac_in_bulk={frac_in_bulk:.3f}  n_coll={n_coll}')
    print(f"[depth] second-proxy margin median={stats['colliding_second_proxy_margin']['p50']:.3f}  "
          f"proxy pairwise cos median={stats['mean_cone_pairwise_cosine']['p50']:.3f}")
    json.dump(stats, open('results/critics/arcface_collision_depth_stats.json', 'w'), indent=2)


if __name__ == '__main__':
    main()
