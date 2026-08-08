#!/usr/bin/env python
"""Compact per-policy report for the REPRO flip backtest (results_matrix_repro.json).

For MEDIC-narrow and MEDIC-wide (the paper streams) prints, for a curated policy
set {always_static, always_MEDIC(=always_bg), oracle_commit_flip, best label-free
controller, hybrid}:
  area, FQ, regret_vs_oracle, flip_week, gain_vs_always_MEDIC, gain_vs_always_static
plus the true crossover week, and a verdict on whether the best label-free
controller captures the ~+0.01 headroom (rides static early, flips near crossover).
"""
import json
from pathlib import Path

OUT = Path("/home/anatbr/students/noamshakedc/da4etc/results/critics_repro/flip")
R = json.load(open(OUT / "results_matrix_repro.json"))

# label-free controller families (NOT budgeted, NOT oracle/reference)
LABELFREE_PREFIX = ("A_proxy_", "C_changepoint_", "D_arb_", "H_hybrid_")
REF = {"always_static", "always_bg", "oracle_commit_flip"}


def is_labelfree(c):
    # exclude budgeted probe hybrids + B (which spend labels) + references
    if c in REF or c.startswith("fixed_w"):
        return False
    if c.startswith("B_ab_") or c.startswith("H_hybrid_budget_"):
        return False
    return c.startswith(LABELFREE_PREFIX)


def best_labelfree(ctrls):
    cand = {c: v for c, v in ctrls.items() if is_labelfree(c)}
    # rank by lowest regret_vs_oracle, tie-break by higher gain_vs_always_static
    def key(kv):
        v = kv[1]
        reg = v["regret_vs_oracle"] if v["regret_vs_oracle"] is not None else 9.0
        gst = v["gain_vs_always_static"] if v["gain_vs_always_static"] is not None else -9.0
        return (reg, -gst)
    return min(cand.items(), key=key) if cand else (None, None)


def hybrid_cell(sk, ctrls, meta):
    rec = meta.get("hybrid_recommended_labelfree") or meta.get("hybrid_recommended")
    if rec and rec in ctrls:
        return rec, ctrls[rec]
    # fallback: best label-free hybrid
    hyb = {c: v for c, v in ctrls.items()
           if c.startswith("H_hybrid_h")}  # non-budget hybrids
    if not hyb:
        return None, None
    def key(kv):
        v = kv[1]
        return (v["regret_vs_oracle"] if v["regret_vs_oracle"] is not None else 9.0)
    return min(hyb.items(), key=key)


def gain_vs_medic(cell, abg_area):
    return None if cell["area"] is None else round(cell["area"] - abg_area, 6)


def row(name, cell, abg_area, ast_area):
    if cell is None:
        return f"  {name:34s}  (absent)"
    gm = gain_vs_medic(cell, abg_area)
    return (f"  {name:34s}  area={cell['area']}  FQ={cell['fq']}  "
            f"regret_oracle={cell['regret_vs_oracle']}  flip_wk={cell['flip_week']}  "
            f"gain_vs_MEDIC={gm}  gain_vs_static={cell['gain_vs_always_static']}")


report = {}
for sk, label in (("medic_narrow", "MEDIC-narrow"), ("medic_wide", "MEDIC-wide")):
    if sk not in R:
        print(f"[{label}] MISSING from matrix"); continue
    d = R[sk]; meta = d["_meta"]; ctrls = d["controllers"]
    abg_area = meta["always_bg_area"]     # == always-MEDIC
    ast_area = meta["always_static_area"]
    env_area = meta["oracle_env_area"]
    xover = meta["true_crossover"]
    oc_week = meta["oracle_commit_flip_week"]

    blf_name, blf = best_labelfree(ctrls)
    hyb_name, hyb = hybrid_cell(sk, ctrls, meta)

    print("=" * 96)
    print(f"[{label}]  true_crossover={xover}  oracle_commit_flip_week={oc_week}  "
          f"always_static_area={round(ast_area,4)}  always_MEDIC_area={round(abg_area,4)}  "
          f"oracle_env_area={round(env_area,4)}")
    print(row("always_static", ctrls["always_static"], abg_area, ast_area))
    print(row("always_MEDIC (always_bg)", ctrls["always_bg"], abg_area, ast_area))
    print(row("oracle_commit_flip", ctrls["oracle_commit_flip"], abg_area, ast_area))
    if blf is not None:
        print(row(f"BEST label-free [{blf_name}]", blf, abg_area, ast_area))
    if hyb is not None:
        print(row(f"HYBRID [{hyb_name}]", hyb, abg_area, ast_area))

    # verdict on label-free capturing the +0.01 headroom
    if blf is not None:
        gm = gain_vs_medic(blf, abg_area)
        fw = blf["flip_week"]
        captured = (gm is not None and gm > 0) and (fw is not None)
        near = (xover is not None and fw is not None and abs(fw - xover) <= 3)
        verdict = ("CAPTURES headroom" if (captured and gm >= 0.005)
                   else "PARTIAL" if captured else "does NOT beat always-MEDIC")
        print(f"  -> best label-free flip_wk={fw} vs crossover={xover} "
              f"(near={near}); gain_vs_MEDIC={gm} => {verdict}")

    report[sk] = dict(
        label=label, true_crossover=xover, oracle_commit_flip_week=oc_week,
        always_static_area=round(ast_area, 6), always_MEDIC_area=round(abg_area, 6),
        oracle_env_area=round(env_area, 6),
        rows={
            "always_static": ctrls["always_static"],
            "always_MEDIC": ctrls["always_bg"],
            "oracle_commit_flip": ctrls["oracle_commit_flip"],
            "best_labelfree": {"name": blf_name, **(blf or {})},
            "hybrid": {"name": hyb_name, **(hyb or {})},
        },
        best_labelfree_gain_vs_MEDIC=(gain_vs_medic(blf, abg_area) if blf else None),
        hybrid_gain_vs_MEDIC=(gain_vs_medic(hyb, abg_area) if hyb else None),
    )

json.dump(report, open(OUT / "flip_report_repro.json", "w"), indent=2)
print("\nwrote", OUT / "flip_report_repro.json")
