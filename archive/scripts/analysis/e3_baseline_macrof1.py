"""E3-lite: per-week macro-F1 for adaptation baselines from cached inference npz.

Scores vanilla/bnstats/tent/cotta (auditfix runs) + DANN diagonal runs on
TLS W16, TLS W1, and QUIC W44 sources. Macro-F1 over the full class set
(180 TLS / 102 QUIC), paired per-week deltas vs the matching vanilla run.

Output: results/critics/e3_baseline_macroF1.json
"""
import json
import os
import re
import sys

import numpy as np
from sklearn.metrics import f1_score

REPO = "/home/anatbr/students/noamshakedc/da4etc"

# (dataset/source group, run name, directory, source week, n_classes)
GROUPS = {
    "TLS_W16": {"source_week": 16, "n_classes": 180, "runs": {}},
    "TLS_W1": {"source_week": 1, "n_classes": 180, "runs": {}},
    "QUIC_W44": {"source_week": 44, "n_classes": 102, "runs": {}},
}

AUDITFIX = os.path.join(REPO, "results/inference_auditfix")
INFER = os.path.join(REPO, "results/inference")

VARIANTS = ["vanilla_bs64", "bnstats_bs64", "tent_bs64", "tent_bs256",
            "cotta_bs64", "cotta_bs256"]

for v in VARIANTS:
    GROUPS["TLS_W16"]["runs"][v] = os.path.join(AUDITFIX, f"week_16_{v}")
    GROUPS["TLS_W1"]["runs"][v] = os.path.join(AUDITFIX, f"week_1_{v}")
    GROUPS["QUIC_W44"]["runs"][v] = os.path.join(AUDITFIX, f"WEEK-2022-44_{v}")

GROUPS["TLS_W16"]["runs"]["dann_fwd_diagonal"] = os.path.join(INFER, "dann_fwd_w16_diagonal")
GROUPS["TLS_W1"]["runs"]["dann_fwd_diagonal"] = os.path.join(INFER, "dann_fwd_w01_diagonal")
GROUPS["QUIC_W44"]["runs"]["dann_fwd_diagonal"] = os.path.join(INFER, "dann_fwd_quic44_diagonal")

WEEK_RE = re.compile(r"WEEK-2022-(\d+)\.npz$")


def score_run(run_dir, n_classes):
    """Return (weeks sorted, macroF1 list). Skips missing dirs."""
    if not os.path.isdir(run_dir):
        return None
    weeks, f1s = [], []
    fnames = sorted(os.listdir(run_dir))
    for fn in fnames:
        m = WEEK_RE.search(fn)
        if not m:
            continue
        wk = int(m.group(1))
        path = os.path.join(run_dir, fn)
        try:
            with np.load(path) as d:
                yt = d["true_labels"]
                yp = d["pred_labels"]
        except Exception as e:
            print(f"  WARN: failed to load {path}: {e}", flush=True)
            continue
        f1 = f1_score(yt, yp, labels=list(range(n_classes)),
                      average="macro", zero_division=0)
        weeks.append(wk)
        f1s.append(float(f1))
        print(f"  wk {wk:2d}: macroF1 {f1:.4f}  (n={len(yt)})", flush=True)
    order = np.argsort(weeks)
    return [weeks[i] for i in order], [f1s[i] for i in order]


def post_source(weeks, f1s, src):
    pairs = [(w, f) for w, f in zip(weeks, f1s) if w > src]
    return pairs


def final_quarter_mean(pairs):
    if not pairs:
        return None
    n = len(pairs)
    k = max(1, n // 4)
    return float(np.mean([f for _, f in pairs[-k:]]))


def main():
    out = {}
    for gname, g in GROUPS.items():
        src = g["source_week"]
        ncls = g["n_classes"]
        out[gname] = {}
        scored = {}
        for rname, rdir in g["runs"].items():
            print(f"[{gname}] {rname} <- {rdir}", flush=True)
            res = score_run(rdir, ncls)
            if res is None:
                print(f"  MISSING dir, skipping", flush=True)
                out[gname][rname] = {"missing": True, "dir": rdir}
                continue
            scored[rname] = res

        van = scored.get("vanilla_bs64")
        van_map = dict(zip(*van)) if van else {}

        for rname, (weeks, f1s) in scored.items():
            ps = post_source(weeks, f1s, src)
            entry = {
                "weeks": weeks,
                "macroF1": f1s,
                "n_weeks": len(weeks),
                "mean_post_source": float(np.mean([f for _, f in ps])) if ps else None,
                "final_quarter": final_quarter_mean(ps),
            }
            # Paired delta vs vanilla over shared post-source weeks
            if van and rname != "vanilla_bs64":
                shared = [(w, f, van_map[w]) for w, f in ps if w in van_map]
                if shared:
                    deltas = [f - vf for _, f, vf in shared]
                    entry["delta_vs_vanilla_mean"] = float(np.mean(deltas))
                    k = max(1, len(deltas) // 4)
                    entry["delta_vs_vanilla_fq"] = float(np.mean(deltas[-k:]))
                    entry["paired_weeks"] = [w for w, _, _ in shared]
                    entry["n_paired_weeks"] = len(shared)
                else:
                    entry["delta_vs_vanilla_mean"] = None
                    entry["delta_vs_vanilla_fq"] = None
                    entry["n_paired_weeks"] = 0
            out[gname][rname] = entry

    out_path = os.path.join(REPO, "results/critics/e3_baseline_macroF1.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"WROTE {out_path}", flush=True)

    # Sanity anchors
    v16 = out.get("TLS_W16", {}).get("vanilla_bs64", {})
    if v16 and not v16.get("missing"):
        wm = dict(zip(v16["weeks"], v16["macroF1"]))
        print(f"SANITY: W16 vanilla @src(16)={wm.get(16)}, late-mean(final_quarter)={v16['final_quarter']}", flush=True)


if __name__ == "__main__":
    main()
