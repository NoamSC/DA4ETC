"""Render the FS-Net MEDIC maintenance figure + markdown from the results JSON.

Reads results/critics/backbone_fsnet_maintenance.json (written by
scripts/analysis/fsnet_medic_maintenance.py) and produces:
  figs/critics/fig_backbone_fsnet_maintenance.png
  results/critics/backbone_fsnet.md
"""
import sys as _sys
from pathlib import Path as _Path
_root = _Path(__file__).resolve().parents[2]

import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

JSON = _root / 'results/critics/backbone_fsnet_maintenance.json'
FIG = _root / 'figs/critics/fig_backbone_fsnet_maintenance.png'
MD = _root / 'results/critics/backbone_fsnet.md'

STYLE = {
    'deployed':       ('Deployed (frozen FS-Net)', '#888888', '--', 'o'),
    'medic_narrow':   ('MEDIC-narrow (detect+targeted repair)', '#1f77b4', '-', 's'),
    'medic_wide':     ('MEDIC-wide (broad relabel)', '#2ca02c', '-.', '^'),
    'retrain_oracle': ('Weekly-retrain (oracle)', '#d62728', ':', 'D'),
}


def main():
    d = json.load(open(JSON))
    weeks = [int(w) for w in d['weeks']]
    curve = d['curve']

    FIG.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(9, 5))
    for arm, (label, color, ls, mk) in STYLE.items():
        y = [curve[arm][str(w)] for w in weeks]
        plt.plot(weeks, y, ls, color=color, marker=mk, ms=4, lw=1.8, label=label)
    plt.axvspan(d['fq_start'], weeks[-1], color='orange', alpha=0.08,
                label=f"final quarter ({d['fq_start']}..{weeks[-1]})")
    plt.xlabel('CESNET-TLS week (frozen source = WEEK-2022-16)')
    plt.ylabel('all-180 macro-F1')
    plt.title('MEDIC maintenance on FS-Net (Liu et al., INFOCOM 2019)\n'
              'model-agnostic drift recovery on a cited ETC architecture')
    plt.legend(fontsize=8, loc='best')
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(FIG, dpi=150)
    print(f"saved {FIG}")

    fq = d['fq']
    dep, narrow = fq['deployed'], fq['medic_narrow']
    wide, oracle = fq['medic_wide'], fq['retrain_oracle']
    gap = d['gap']; gc = d['gap_closed']
    b = d['budgets']

    lines = [
        "# MEDIC is model-agnostic: FS-Net backbone",
        "",
        "**Backbone.** FS-Net (Chang Liu, Longtao He, Gang Xiong, et al., "
        "\"FS-Net: A Flow Sequence Network for Encrypted Traffic Classification,\" "
        "*IEEE INFOCOM 2019*, doi:10.1109/infocom.2019.8737507) -- a bidirectional-GRU "
        "**encoder-decoder** over the packet-LENGTH sequence with a **reconstruction "
        "(autoencoder) auxiliary loss** and a **compound encoder+decoder classification "
        "feature**. Operates on packet lengths (with direction sign) only -- NO raw "
        "packet bytes / payload. A named, cited, out-of-the-box ETC architecture, "
        "distinct from our multimodal 1D-CNN.",
        "",
        f"**Protocol.** Frozen source = WEEK-2022-16, SEED 42, forward weeks "
        f"{weeks[0]}..{weeks[-1]}, all-180 macro-F1 (absent class -> 0), final quarter "
        f"= weeks {d['fq_start']}..{weeks[-1]}. Detector = label-shift (BBSE)-corrected "
        f"entropy residual (r_corr) computed on-the-fly from FS-Net's OWN softmax; "
        f"MEDIC-narrow buys K=10 targeted shots per flagged (class,week) into an "
        f"accumulating paid bank + cold LR head + current-week label-prior correction. "
        f"tau = {d['tau']:.4f} (source-null mean+2*std).",
        "",
        "## Final-quarter all-180 macro-F1",
        "",
        "| Arm | macro-F1 | labels/week |",
        "|---|---|---|",
        f"| Deployed (frozen FS-Net) | {dep:.4f} | 0 |",
        f"| **MEDIC-narrow (detect+targeted)** | **{narrow:.4f}** | {b.get('medic_narrow', 0):.0f} |",
        f"| MEDIC-wide (broad relabel) | {wide:.4f} | {b.get('medic_wide', 0):.0f} |",
        f"| Weekly-retrain (oracle) | {oracle:.4f} | {b.get('retrain_oracle', 0):.0f} |",
        "",
        f"**Headline.** Frozen->oracle gap = {gap:.4f}. MEDIC-narrow closes "
        f"**{gc*100:.1f}%** of it (deployed {dep:.4f} -> MEDIC {narrow:.4f}), at a "
        f"small targeted label budget vs the oracle's full weekly relabel. => The SAME "
        f"MEDIC detect+repair loop recovers a large fraction of drift-induced "
        f"degradation on FS-Net, exactly as on our multimodal CNN. **MEDIC is "
        f"model-agnostic on a cited ETC architecture.**",
        "",
        f"Artifacts: `{JSON.relative_to(_root)}`, `{FIG.relative_to(_root)}`.",
        "",
    ]
    MD.parent.mkdir(parents=True, exist_ok=True)
    MD.write_text("\n".join(lines))
    print(f"saved {MD}")
    print(f"\nHEADLINE: deployed {dep:.4f} -> MEDIC-narrow {narrow:.4f} "
          f"(oracle {oracle:.4f}); gap-closed {gc*100:.1f}%")


if __name__ == '__main__':
    main()
