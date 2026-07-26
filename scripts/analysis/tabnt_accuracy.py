"""Table II accuracy aggregates, mirroring e3_baseline_macrof1.py protocol exactly
but scoring accuracy = mean(pred==true) instead of macro-F1.

Same dirs, same source weeks, same post-source / final-quarter / paired-delta logic
as scripts/analysis/e3_baseline_macrof1.py, so weeks/protocol match the shipped table.

Uses TENT/CoTTA bs256 (shipped-table variant). Output: results/critics/tabnt_accuracy.json
"""
import json
import os
import re

import numpy as np

REPO = "/home/anatbr/students/noamshakedc/da4etc"
AUDITFIX = os.path.join(REPO, "results/inference_auditfix")
INFER = os.path.join(REPO, "results/inference")

# Shipped-table variant: bs256 for tent/cotta.
GROUPS = {
    "TLS_W16": {"source_week": 16, "prefix": "week_16"},
    "QUIC_W44": {"source_week": 44, "prefix": "WEEK-2022-44"},
}
DANN_DIR = {
    "TLS_W16": os.path.join(INFER, "dann_fwd_w16_diagonal"),
    "QUIC_W44": os.path.join(INFER, "dann_fwd_quic44_diagonal"),
}
# method label -> auditfix suffix (bs256 for tent/cotta)
METHODS = {
    "vanilla": "vanilla_bs64",
    "bnstats": "bnstats_bs64",
    "tent": "tent_bs256",
    "cotta": "cotta_bs256",
}

WEEK_RE = re.compile(r"WEEK-2022-(\d+)\.npz$")


def score_run(run_dir):
    if not os.path.isdir(run_dir):
        return None
    weeks, accs = [], []
    for fn in sorted(os.listdir(run_dir)):
        m = WEEK_RE.search(fn)
        if not m:
            continue
        wk = int(m.group(1))
        with np.load(os.path.join(run_dir, fn)) as d:
            yt = d["true_labels"]
            yp = d["pred_labels"]
        accs.append(float(np.mean(yp == yt)))
        weeks.append(wk)
    order = np.argsort(weeks)
    return [weeks[i] for i in order], [accs[i] for i in order]


def post_source(weeks, vals, src):
    return [(w, v) for w, v in zip(weeks, vals) if w > src]


def fq_mean(pairs):
    if not pairs:
        return None
    k = max(1, len(pairs) // 4)
    return float(np.mean([v for _, v in pairs[-k:]]))


def main():
    out = {}
    for gname, g in GROUPS.items():
        src = g["source_week"]
        out[gname] = {}
        scored = {}
        dirs = {}
        for meth, suffix in METHODS.items():
            dirs[meth] = os.path.join(AUDITFIX, f"{g['prefix']}_{suffix}")
        dirs["dann"] = DANN_DIR[gname]
        for meth, rdir in dirs.items():
            res = score_run(rdir)
            if res is None:
                out[gname][meth] = {"missing": True, "dir": rdir}
                continue
            scored[meth] = (res, rdir)

        van = scored.get("vanilla", (None,))[0]
        van_map = dict(zip(*van)) if van else {}

        for meth, ((weeks, accs), rdir) in scored.items():
            ps = post_source(weeks, accs, src)
            entry = {
                "dir": os.path.relpath(rdir, REPO),
                "weeks": weeks,
                "acc_by_week": accs,
                "n_weeks": len(weeks),
                "whole_span_acc": float(np.mean([v for _, v in ps])) if ps else None,
                "fq_acc": fq_mean(ps) if gname == "TLS_W16" else "N/A",
            }
            if van and meth != "vanilla":
                shared = [(w, v, van_map[w]) for w, v in ps if w in van_map]
                if shared:
                    deltas = [v - vv for _, v, vv in shared]
                    entry["delta_whole_span"] = float(np.mean(deltas))
                    if gname == "TLS_W16":
                        k = max(1, len(deltas) // 4)
                        entry["delta_fq"] = float(np.mean(deltas[-k:]))
                    else:
                        entry["delta_fq"] = "N/A"
                    entry["n_paired_weeks"] = len(shared)
            out[gname][meth] = entry

    out_path = os.path.join(REPO, "results/critics/tabnt_accuracy.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print("WROTE", out_path)
    for gname in out:
        for meth, e in out[gname].items():
            if e.get("missing"):
                print(gname, meth, "MISSING", e["dir"]); continue
            print(f"{gname:9s} {meth:8s} whole={e['whole_span_acc']:.4f} "
                  f"fq={e['fq_acc'] if isinstance(e['fq_acc'],str) else round(e['fq_acc'],4)} "
                  f"dWhole={e.get('delta_whole_span','-')} dFQ={e.get('delta_fq','-')} "
                  f"npair={e.get('n_paired_weeks','-')}")


if __name__ == "__main__":
    main()
