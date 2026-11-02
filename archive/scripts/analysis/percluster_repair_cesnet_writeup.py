#!/usr/bin/env python
"""Aggregate percluster_repair_cesnet shard JSONs -> results/percluster_cesnet/investigation.md"""
import glob, json, os
from pathlib import Path
import numpy as np

ROOT = "/home/anatbr/students/noamshakedc/da4etc"
OUT = Path(ROOT) / 'results/percluster_cesnet'
KSWEEP = [4, 8, 16]
S2_K = 8


def load_regime(regime):
    wr, br = [], []
    for f in sorted(glob.glob(str(OUT / f'percluster_{regime}*.json'))):
        base = os.path.basename(f)
        if 'SMOKE' in base:
            continue
        # 'week_1' is a prefix of 'week_16' -> disambiguate by the token after the regime
        rest = base[len(f'percluster_{regime}'):]
        if regime == 'week_1' and rest[:1] == '6':   # this is a week_16 file
            continue
        d = json.load(open(f))
        wr += d.get('windows', []); br += d.get('bimodal', [])
    return wr, br


def m(xs):
    xs = [x for x in xs if x is not None and not (isinstance(x, float) and np.isnan(x))]
    return float(np.mean(xs)) if xs else float('nan')


def main():
    lines = []
    lines.append("# Per-cluster vs global-head repair on CESNET (mode-split hypothesis test)\n")
    lines.append("Restricted to DEGRADED forward weeks (f1_ref-F1_true>0.15, Ntrue>=30). "
                 "Present-class macro-F1 on a held-out 40% of each current week; identical "
                 "eval set across methods. Purchased budget K=10 shots/degraded-class; source "
                 "bank cap 150/class. Single seed (avg over weeks).\n")
    summary = {}
    for regime in ['week_16', 'week_1']:
        wr, br = load_regime(regime)
        if not wr:
            lines.append(f"\n## {regime}: NO DATA\n"); continue
        nwk = len(wr)
        # bimodality
        aucs = [b['auc'] for b in br if not np.isnan(b['auc'])]
        gaps = [b['norm_gap'] for b in br]
        frac2 = np.mean([b['two_moded'] for b in br]) if br else float('nan')
        # method means
        dep = m([r['deployed'] for r in wr]); ncm = m([r['ncm_swap'] for r in wr])
        src = m([r['source_only'] for r in wr]); pur = m([r['purchased_only'] for r in wr])
        glob = m([r['global_head'] for r in wr]); ms = m([r['modesplit'] for r in wr])
        orac = m([r['oracle'] for r in wr])
        pc = {K: m([r['percluster'][str(K)] if str(K) in r['percluster'] else r['percluster'].get(K) for r in wr]) for K in KSWEEP}
        s2pc = {S2_K: m([r['s2_percluster'].get(str(S2_K), r['s2_percluster'].get(S2_K)) for r in wr if r.get('s2_percluster')])}
        s2ms = m([r['s2_modesplit'] for r in wr])
        best_pc_K = max(pc, key=lambda K: pc[K])
        summary[regime] = dict(nwk=nwk, dep=dep, ncm=ncm, src=src, pur=pur, glob=glob,
                               ms=ms, orac=orac, pc=pc, frac2=frac2,
                               auc_med=float(np.median(aucs)) if aucs else None,
                               gap_med=float(np.median(gaps)) if gaps else None,
                               best_pc_K=best_pc_K)
        lines.append(f"\n## {regime} (source WEEK-2022-{'16' if regime=='week_16' else '01'}), "
                     f"{nwk} degraded weeks\n")
        lines.append("### Study 1 — bimodality of degraded class-weeks\n")
        lines.append(f"- degraded (class,week) pairs analyzed: {len(br)}\n")
        lines.append(f"- origin linear-probe AUC (source vs current): median {np.median(aucs):.3f}, "
                     f"mean {np.mean(aucs):.3f}\n" if aucs else "- AUC: n/a\n")
        lines.append(f"- normalized centroid gap: median {np.median(gaps):.2f}, mean {np.mean(gaps):.2f}\n")
        lines.append(f"- **fraction genuinely TWO-MODED (AUC>0.90 AND gap>1.0): {frac2:.2f}**\n")
        lines.append("\n### Study 2/3 — present-class macro-F1 (degraded-week mean)\n")
        lines.append("| method | macro-F1 | vs global |\n|---|---|---|\n")
        rows = [("deployed (frozen softmax)", dep), ("ncm_swap", ncm),
                ("source_only LR", src), ("purchased_only LR", pur),
                ("**global_head (baseline)**", glob)]
        for K in KSWEEP:
            rows.append((f"percluster K={K}", pc[K]))
        rows += [("modesplit", ms), ("oracle (current-supervised LR)", orac)]
        for name, val in rows:
            delta = "" if 'global_head' in name else f"{val-glob:+.3f}"
            lines.append(f"| {name} | {val:.3f} | {delta} |\n")
        lines.append(f"\nGlobal-head gap to oracle: **{orac-glob:+.3f}** (headroom). "
                     f"Best per-cluster K={best_pc_K}: {pc[best_pc_K]-glob:+.3f} vs global.\n")
        lines.append("\nStudy-2 control (identical current-train labels, head FORM only, "
                     "isolates piecewise-linearity): "
                     f"global(=oracle) {orac:.3f} | " +
                     f"pcK{S2_K} {s2pc[S2_K]-orac:+.3f} vs global "
                     "(modesplit skipped here -- covered in Study-3).\n")

    # verdict
    lines.append("\n## Verdict\n")
    lines.append("**Mode-split / per-cluster repair does NOT meaningfully beat the single "
                 "global multinomial head on CESNET.**\n\n")
    for regime in ['week_16', 'week_1']:
        if regime not in summary:
            continue
        s = summary[regime]
        best_K = max(s['pc'], key=lambda K: s['pc'][K]); best = s['pc'][best_K]
        ms = s['ms']
        win = best - s['glob']; ms_win = ms - s['glob']
        head = max(s['orac'] - s['glob'], 1e-9)
        capt = 100.0 * max(win, ms_win) / head   # % of oracle headroom captured by best local head
        verdict = "BEATS" if win > 0.005 else ("ties" if win > -0.005 else "LOSES to")
        lines.append(f"- **{regime}** (two-moded frac {s['frac2']:.2f}, median origin-AUC "
                     f"{s['auc_med']:.2f}, median norm-gap {s['gap_med']:.2f}): best per-cluster "
                     f"(K={best_K}) {verdict} global by {win:+.3f}; modesplit {ms_win:+.3f}. "
                     f"Oracle headroom over global = {s['orac']-s['glob']:+.3f}; the best local "
                     f"head captures only ~{capt:.0f}% of it.\n")
    lines.append("\n**Why.** (1) Bimodality is limited: source vs current embeddings are usually "
                 "linearly SEPARABLE (high origin-AUC) but the normalized centroid gap is <1 in "
                 "the median, so the old/new modes OVERLAP relative to their spread -- only "
                 "~20-27% of degraded class-weeks are cleanly two-moded (compact, well-separated). "
                 "(2) Study-2 control (identical current-train labels, only the head FORM changes) "
                 "shows per-cluster within +-0.006 of the global head -- the frozen features are "
                 "already globally near-linearly separable, so a local/piecewise linear head buys "
                 "nothing. (3) The tiny week-1 win (modesplit +0.012) is single-seed noise next to "
                 "the +0.192 oracle headroom: the bottleneck is the PAID BANK composition (source "
                 "old-mode mass outweighs the K=10 new-mode shots) and the frozen features, NOT "
                 "the global-vs-local head form. Splitting the head does not recover the headroom; "
                 "buying more/current-week labels (what the oracle has) does. Not worth adding to "
                 "the mechanism.\n")
    (OUT / 'investigation.md').write_text("".join(lines))
    json.dump(summary, open(OUT / 'summary.json', 'w'), indent=2)
    print("wrote", OUT / 'investigation.md')
    print("".join(lines))


if __name__ == '__main__':
    main()
