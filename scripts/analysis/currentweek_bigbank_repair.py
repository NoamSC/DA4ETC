#!/usr/bin/env python
"""CURRENT-WEEK-ONLY big-bank repair (fork directive).

Test: each time the detector fires on an application, buy a LARGE number of
labels (K~500) sampled from the CURRENT week ONLY -- nothing from the past. The
flagged application's slice of the bank is therefore built purely from this
week's fresh labels (its source-week rows are DROPPED = "nothing from the past").
Unflagged applications keep their source-week rows (they have not drifted and
would otherwise have zero data for the joint all-180 head). This is a memoryless
repair: no accumulation of prior weeks' fresh labels at all.

Tested on both heads/embedders the parent cares about:
  * ArcFace + Mahalanobis nearest-centroid  (the prototype direction)
  * CE + multinomial LR                      ("the CE" / MEDIC head)
  * CE + Mahalanobis                          (bonus, isolates head from embedder)
and a keep_source contrast (flagged apps keep source too) to isolate the effect
of dropping the past.

Reuses repair_core (rc) for the bank/eval/head machinery (eval_split, source
indexing, fit_eval_lr/fit_eval_maha, _finalize, build_context, PANEL flags, P2
metric). REPAIR_INF_DIR selects the embedder and is set from --embedder BEFORE
importing rc (jr.load_week binds the dir at import).

Protocol P2: all-180 macro-F1 (absent app -> 0), week-16 embedding subsample,
purchases (held shots) excluded from eval, weeks 17..52, FQ = 41..52, cold
per-week head refit. Anchors: flat 0.727, CE+MEDIC(LR accumulate) 0.670,
CE+Maha / ArcFace+Maha accumulate ~0.63-0.67.

NOTE on "500": the saved embeddings are the ~10% subsample, so most applications
have only tens of flows per week; eval_split caps shots at len-10, so K=500 means
"nearly ALL current-week flows" for most apps and a literal 500 only for the
highest-volume ones. The effective median labels/app is reported.
"""
import os
import sys
import json
import time
import argparse

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.abspath(os.path.join(_HERE, "..", ".."))
for _p in (_ROOT, os.path.join(_ROOT, "scripts"), os.path.join(_ROOT, "scripts/analysis")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

_EMBEDDER_DIR = {
    "ce": "results/inference_auditfix/week_16_vanilla_bs64",
    "arcface": "results/inference_auditfix/week_16_arcface_bs64",  # = best_model_SNAPSHOT.pth
}


def build_and_run(embedder, heads, variants, K, head_cap, sel_seed,
                  head_max_iter, n_jobs, out_json, quick=False):
    # --- point the embedder BEFORE importing rc (jr.load_week binds dir at import) ---
    os.environ["REPAIR_INF_DIR"] = os.path.join(_ROOT, _EMBEDDER_DIR[embedder])
    os.environ.setdefault("JR_REF_WEEK", "16")
    import repair_core as rc
    from joblib import Parallel, delayed

    print(f"[{embedder}] REPAIR_INF_DIR={os.environ['REPAIR_INF_DIR']}", flush=True)
    ctx = rc.build_context(quick=False)
    panel = ctx["panel"]
    src_by_class = ctx["src_by_class"]
    bank_f = ctx["bank_f"]
    weeks = list(range(17, 53))
    if quick:
        weeks = [w for w in weeks if w in (42, 48)]
    fq_start = 41

    def prep_currentweek(w, keep_source):
        """bank = current-week fresh (K, held from eval) for apps flagged THIS week
        + source for apps NOT flagged this week (or all, if keep_source)."""
        emb_e, lab_e, held, repairable, shots = rc.eval_split(panel, w, K, sel_seed)
        rng = np.random.default_rng(sel_seed + w)
        flagged_now = set(shots.keys())
        Xb, yb, labels_bought = [], [], []
        for cc, ii in src_by_class.items():
            if (cc in flagged_now) and (not keep_source):
                continue  # "nothing from the past" for the drifted application
            jj = ii[rng.choice(len(ii), min(head_cap, len(ii)), replace=False)]
            Xb.append(bank_f[jj]); yb.append(np.full(len(jj), cc))
        for c, sidx in shots.items():
            Xb.append(emb_e[sidx].astype(np.float32)); yb.append(np.full(len(sidx), c))
            labels_bought.append(len(sidx))
        payload = rc._finalize(w, Xb, yb, emb_e, lab_e, held, len(repairable))
        med_lab = int(np.median(labels_bought)) if labels_bought else 0
        return payload, med_lab

    results = {}
    for variant in variants:                       # 'strict' | 'keepsource'
        keep_source = (variant == "keepsource")
        for head in heads:                         # 'maha' | 'lr'
            tag = f"{embedder}_{head}_{variant}"
            t0 = time.time()
            prepped = [prep_currentweek(w, keep_source) for w in weeks]
            payloads = [p for p, _ in prepped]
            med_labels = int(np.median([m for _, m in prepped]))
            if head == "maha":
                res = Parallel(n_jobs=n_jobs, backend="loky")(
                    delayed(rc.fit_eval_maha)(p) for p in payloads)
            else:
                res = Parallel(n_jobs=n_jobs, backend="loky")(
                    delayed(rc.fit_eval_lr)(p, head_max_iter) for p in payloads)
            curve = {int(w): float(v) for w, v, _ in res}
            fq = float(np.mean([curve[w] for w in weeks if w >= fq_start]))
            whole = float(np.mean([curve[w] for w in weeks]))
            results[tag] = {"embedder": embedder, "head": head, "variant": variant,
                            "K": K, "median_labels_per_flagged_app": med_labels,
                            "fq_macro_f1": round(fq, 4), "whole_year": round(whole, 4),
                            "curve": curve}
            print(f"[{tag}] FQ={fq:.4f} whole={whole:.4f} medLabels={med_labels} "
                  f"({time.time()-t0:.0f}s)", flush=True)

    os.makedirs(os.path.dirname(out_json), exist_ok=True)
    prior = {}
    if os.path.exists(out_json):
        try:
            prior = json.load(open(out_json))
        except Exception:
            prior = {}
    prior.update(results)
    json.dump(prior, open(out_json, "w"), indent=2)
    print(f"[write] {out_json} ({len(prior)} configs)", flush=True)


def merge(json_paths, out_md, out_fig):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    merged = {}
    for p in json_paths:
        if os.path.exists(p):
            merged.update(json.load(open(p)))

    ANCHORS = {"flat (CE)": 0.727, "CE+MEDIC (LR accum)": 0.670,
               "CE+Maha (accum, FQ)": 0.631, "untouched": 0.573}

    order = sorted(merged.keys(), key=lambda k: merged[k]["fq_macro_f1"])
    lines = ["# Current-week-only big-bank repair (K~500, no past)\n",
             "Each flagged application's bank slice = current-week fresh labels ONLY "
             "(source dropped for it in `strict`); unflagged apps keep source. "
             "Memoryless: no accumulation. P2, FQ = weeks 41-52.\n",
             "| config | embedder | head | variant | median labels/flagged app | FQ macro-F1 | whole-year |",
             "|---|---|---|---|---|---|---|"]
    for k in order:
        r = merged[k]
        lines.append(f"| {k} | {r['embedder']} | {r['head']} | {r['variant']} | "
                     f"{r['median_labels_per_flagged_app']} | {r['fq_macro_f1']:.4f} | "
                     f"{r['whole_year']:.4f} |")
    lines += ["", "## Reference anchors (P2 FQ)", ""]
    for a, v in ANCHORS.items():
        lines.append(f"- {a}: {v}")
    best = max(merged.values(), key=lambda r: r["fq_macro_f1"]) if merged else None
    if best:
        lines += ["", "## Verdict", "",
                  f"Best current-week-only config: {best['embedder']}+{best['head']} "
                  f"({best['variant']}) FQ={best['fq_macro_f1']:.4f}. "
                  f"Flat anchor 0.727. "
                  + ("BEATS flat." if best["fq_macro_f1"] > 0.727 else
                     "Does NOT reach flat.")]
    os.makedirs(os.path.dirname(out_md), exist_ok=True)
    open(out_md, "w").write("\n".join(lines))

    # figure
    fig, ax = plt.subplots(figsize=(10, max(3, 0.5 * len(order) + 2)))
    y = np.arange(len(order))
    vals = [merged[k]["fq_macro_f1"] for k in order]
    cols = ["#c0562b" if merged[k]["embedder"] == "arcface" else "#2b6ca3" for k in order]
    ax.barh(y, vals, color=cols, edgecolor="black")
    for yi, v in zip(y, vals):
        ax.text(v + 0.003, yi, f"{v:.3f}", va="center", fontsize=9)
    ax.set_yticks(y); ax.set_yticklabels(order, fontsize=9)
    for a, v in ANCHORS.items():
        ax.axvline(v, ls="--", lw=1, alpha=0.7)
        ax.text(v, len(order) - 0.5, a, rotation=90, va="top", ha="right", fontsize=8)
    ax.set_xlabel("FQ (wk 41-52) all-180 macro-F1")
    ax.set_title("Current-week-only big-bank (K~500) repair vs anchors")
    ax.set_xlim(0.5, 0.78)
    fig.tight_layout()
    fig.savefig(out_fig, dpi=140)
    print(f"[write] {out_md}\n[write] {out_fig}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--embedder", choices=["ce", "arcface"])
    ap.add_argument("--heads", default="maha", help="comma list: maha,lr")
    ap.add_argument("--variants", default="strict", help="comma list: strict,keepsource")
    ap.add_argument("--K", type=int, default=500)
    ap.add_argument("--head_cap", type=int, default=150)
    ap.add_argument("--sel_seed", type=int, default=42)
    ap.add_argument("--head_max_iter", type=int, default=200)
    ap.add_argument("--n_jobs", type=int, default=12)
    ap.add_argument("--out_json", default="results/critics/currentweek_bigbank_repair.json")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--merge", action="store_true")
    ap.add_argument("--merge_jsons", default="")
    ap.add_argument("--out_md", default="results/critics/currentweek_bigbank_repair.md")
    ap.add_argument("--out_fig", default="figs/critics/fig_currentweek_bigbank_repair.png")
    args = ap.parse_args()

    if args.merge:
        paths = [p for p in args.merge_jsons.split(",") if p] or [args.out_json]
        merge(paths, args.out_md, args.out_fig)
        return

    build_and_run(args.embedder, args.heads.split(","), args.variants.split(","),
                  args.K, args.head_cap, args.sel_seed, args.head_max_iter,
                  args.n_jobs, args.out_json, quick=args.quick)


if __name__ == "__main__":
    main()
