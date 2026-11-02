#!/usr/bin/env python
"""
BUY-ONCE-AT-ONSET repair runner (CESNET-TLS W16, real full year).

Tests whether a BUY-ONCE policy beats flat labeling, which the existing
re-buy-every-week MEDIC/oracle comparison may have hidden. CESNET drift = sparse
onsets (~8 apps JUMP/week) but the DEGRADED STATE accumulates to ~51/week because
jumps don't revert. MEDIC re-buys K=10 of every flagged app EVERY week it stays
flagged (re-buy factor ~20x -> 32,890 labels). This runner buys an app's
post-jump labels ONCE at its jump and keeps them in the bank forever.

Machinery = the detv5 multinomial paid-bank bank-refit head, copied VERBATIM from
scripts/scratch/oracle_repair_runner.py / scripts/baselines/flat_bankrefit_ctrl.py
(source cap 150/class + ALL prior paid shots + current-week shots held out of eval;
one warm-start LR head, 2 head seeds [1,2], global replace). PARENTS UNMODIFIED.
Eval = all-180 macro-F1 (absent->0) on the shared 10% embedding subsample of
results/inference_auditfix/week_16_vanilla_bs64, buyer's same-week purchases held
out of that week's eval, recomputed exactly as fig_maintenance_p2.p2 ==
jr.macro_f1_all. true_labels bit-identity asserted vs the vanilla cache subsample.

Arms:
  buy_once_oracle    ARM 1. per-app oracle onset (first fwd week present &
                     (f1_ref-F1_true>0.15)); buy K=10 of the app's CURRENT flows
                     ONCE at onset, add to bank permanently, NEVER re-buy.
  buy_once_confusers ARM 2. arm1 + at each app's onset also buy K=10 of the app's
                     top-2 reference confusers (week-16 confusion matrix) ONCE
                     each (deduped: each confuser bought at most once, at the
                     earliest onset that requests it).
  buy_once_detector  ARM 5. onset = MEDIC first-flag week per app
                     (flags_v5_week16.npz first True). Same buy-once, never re-buy.
  buy_per_episode    TRUE episode-based MEDIC-narrow: canonical panel flag schedule
                     (repair_core.is_flagged; NEW backbone panel is denser than the
                     old 1,970 pairs -- see build_buy_per_episode_plan_repro.py),
                     episodes = maximal consecutive flagged runs per app, K=10 buy at
                     EACH episode's FIRST week (plan from
                     build_buy_per_episode_plan_repro.py: episode_class/episode_week).
                     A class may be bought once per episode (re-buys across episodes,
                     unlike buy-once).
                     Output -> results/critics_repro/episode_policy_repro.json.
  flat               ARMs 3/4. flat random labels/week spending the SAME total as
                     the matched target arm (--flat_total), 2 sel seeds.

--plan is a prebuilt npz (scripts/scratch/build_buy_once_plans.py):
   buy_week:[180] int (onset week per app, -1 = never), for the arm's onset source
   confuser_of:[180,2] int (top-2 ref confusers per app, -1 pad) for arm2.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = "/home/anatbr/students/noamshakedc/da4etc"
# NEW-BACKBONE repro: default to the clip+mask wk16 vanilla cache. Everything is
# env-overridable so the harness matches the canonical new-backbone MEDIC run.
os.environ.setdefault("REPAIR_INF_DIR", "results/inference/cesnet_mm_repro_w16_vanilla")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts/analysis"))
import few_shot_repair_loop as F           # honors REPAIR_INF_DIR env
import joint_repair_allflagged as jr       # REF_WEEK=16, honors REPAIR_INF_DIR via F
from sklearn.linear_model import LogisticRegression

HEAD_CAP = 150
C_REG = 1.0
HEAD_SEEDS = jr.SEEDS[:2]          # [1, 2] -- the exact detv5 head seeds
REF_WEEK = jr.REF_WEEK             # 16
K_SHOT = 10
# VAN follows REPAIR_INF_DIR (resolved to an absolute path) so the F.INF_DIR
# identity assert below holds on the new backbone.
_inf = os.environ["REPAIR_INF_DIR"]
VAN = _inf if os.path.isabs(_inf) else os.path.join(ROOT, _inf)

_HEAD = None


def fit_head(Xb, yb):
    """flat_bankrefit_ctrl.fit_head verbatim (parent --fast path)."""
    global _HEAD
    if _HEAD is None:
        _HEAD = LogisticRegression(max_iter=200, C=C_REG, class_weight='balanced',
                                   solver='lbfgs', n_jobs=-1, warm_start=True)
    try:
        _HEAD.fit(Xb, yb)
    except Exception:
        _HEAD = LogisticRegression(max_iter=200, C=C_REG, class_weight='balanced',
                                   solver='lbfgs', n_jobs=-1, warm_start=True)
        _HEAD.fit(Xb, yb)
    _HEAD.max_iter = 30
    return _HEAD


def load_real(w):
    d = np.load(os.path.join(VAN, f"WEEK-2022-{w:02d}.npz"))
    idx = d["embedding_indices"]
    return (d["embeddings"].astype(np.float32),
            d["true_labels"][idx].astype(np.int64),
            d["pred_labels"][idx].astype(np.int64),
            idx)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True,
                    choices=["buy_once_oracle", "buy_once_confusers",
                             "buy_once_detector", "buy_per_episode", "flat"])
    ap.add_argument("--plan", default=None, help="build_buy_once_plans.py npz")
    ap.add_argument("--onset_src", default="oracle", choices=["oracle", "detector"],
                    help="which buy_week column of the plan to use for onsets")
    ap.add_argument("--flat_total", type=int, default=None,
                    help="flat arm: total labels to spend over the whole year")
    ap.add_argument("--sel_seed", type=int, default=42)
    ap.add_argument("--weeks", nargs=2, type=int, default=[17, 52])
    args = ap.parse_args()

    inf_dir = os.environ.get("REPAIR_INF_DIR", VAN)
    rp = lambda p: os.path.realpath(p if os.path.isabs(p) else os.path.join(ROOT, p))
    assert rp(F.INF_DIR) == rp(inf_dir) == rp(VAN), \
        f"REPAIR_INF_DIR must be the real vanilla dir: F.INF_DIR={F.INF_DIR}"

    if args.arm == "flat":
        assert args.flat_total is not None, "flat arm needs --flat_total"
        suffix = f"_sel{args.sel_seed}"
        tag = f"buy_once_flat{suffix}_T{args.flat_total}"
    else:
        onset_key = args.onset_src
        suffix = f"_{onset_key}" if args.arm == "buy_once_oracle" else ""
        tag = f"{args.arm}{suffix}"

    # NEW-BACKBONE repro: all outputs confined to results/critics_repro/.
    if args.arm == "buy_per_episode":
        out = os.path.join(ROOT, "results/critics_repro/episode_policy_repro.json")
    else:
        out = os.path.join(ROOT, f"results/critics_repro/{tag}_repro.json")
    npz_dir = os.path.join(ROOT, f"results/critics_repro/inference/{tag}")
    os.makedirs(npz_dir, exist_ok=True)

    names = sorted(json.load(open(F.LABEL_MAP)).keys())
    n_classes = len(names)
    all_classes = np.arange(n_classes)

    # ---- build the buy schedule: for each app, at its onset week, which classes to buy ----
    # buy_plan[w] = set of class ids to buy K=10 of ONCE this week (app + confusers)
    buy_plan = {w: [] for w in range(args.weeks[0], args.weeks[1] + 1)}
    already_bought = set()   # classes whose post-onset shots are permanently in bank
    total_onset_apps = 0
    if args.arm == "buy_per_episode":
        # plan from build_buy_per_episode_plan.py: one K=10 buy at EACH episode's
        # first week. A class CAN recur across episodes (that is the point);
        # within one week each (class, week) pair is unique by construction.
        plan = np.load(args.plan)
        for c, w in zip(plan["episode_class"], plan["episode_week"]):
            c, w = int(c), int(w)
            if args.weeks[0] <= w <= args.weeks[1]:
                buy_plan[w].append(c)
                already_bought.add(c)      # here: set of DISTINCT classes touched
                total_onset_apps += 1      # here: number of episodes in range
        print(f"arm=buy_per_episode: {total_onset_apps} episodes in weeks "
              f"{args.weeks[0]}..{args.weeks[1]}, {len(already_bought)} distinct "
              f"classes (<= {total_onset_apps*K_SHOT} labels)", flush=True)
    elif args.arm != "flat":
        plan = np.load(args.plan)
        col = {"oracle": "buy_week_oracle", "detector": "buy_week_detector"}[args.onset_src]
        buy_week = plan[col]
        conf_of = plan["confuser_of"] if args.arm == "buy_once_confusers" else None
        # deterministic order: by onset week then app id, so a confuser is attributed
        # to the EARLIEST onset requesting it.
        order = sorted([a for a in range(n_classes) if buy_week[a] >= args.weeks[0]
                        and buy_week[a] <= args.weeks[1]],
                       key=lambda a: (int(buy_week[a]), a))
        for a in order:
            w = int(buy_week[a])
            reqs = [a]
            if conf_of is not None:
                reqs += [int(c) for c in conf_of[a] if c >= 0]
            for c in reqs:
                if c in already_bought:
                    continue
                already_bought.add(c)
                buy_plan[w].append(c)
            total_onset_apps += 1
        print(f"arm={args.arm} onset_src={args.onset_src}: {total_onset_apps} onset apps, "
              f"{len(already_bought)} distinct classes to buy once "
              f"(<= {len(already_bought)*K_SHOT} labels)", flush=True)

    # source week 16 bank
    src_emb, src_lab, _, _ = load_real(REF_WEEK)
    src_X = src_emb.astype(np.float32)
    src_by_class = {int(cc): np.where(src_lab == cc)[0] for cc in np.unique(src_lab)}

    paid_X, paid_y = [], []
    per_week = {}
    cumulative = 0

    for w in range(args.weeks[0], args.weeks[1] + 1):
        t0 = time.time()
        emb_e, lab_e, pred_e, idx = load_real(w)
        vt = np.load(os.path.join(VAN, f"WEEK-2022-{w:02d}.npz"))["true_labels"][idx]
        assert np.array_equal(lab_e, vt), f"true_labels mismatch wk{w}"

        held = np.zeros(len(emb_e), bool)

        if args.arm == "flat":
            # spread flat_total uniformly over the weeks (round-robin the remainder)
            nweeks = args.weeks[1] - args.weeks[0] + 1
            base = args.flat_total // nweeks
            extra = args.flat_total % nweeks
            wi = w - args.weeks[0]
            n_this = base + (1 if wi < extra else 0)
            sel_rng = np.random.default_rng(args.sel_seed * 100000 + w)
            n_buy = min(n_this, len(emb_e))
            buy = sel_rng.choice(len(emb_e), n_buy, replace=False) if n_buy else np.array([], int)

        else:  # buy-once (oracle / confusers / detector)
            buy_idx = []
            for c in buy_plan[w]:
                ci = np.where(lab_e == c)[0]
                if len(ci) == 0:
                    continue   # class absent this week -> skip (can't buy its flows)
                kc = min(K_SHOT, len(ci))
                r2 = np.random.RandomState((c * 1000 + w) % (2**31))
                buy_idx.append(ci[r2.choice(len(ci), kc, replace=False)])
            buy = np.concatenate(buy_idx) if buy_idx else np.array([], int)

        held[buy] = True
        Xcur = emb_e[buy].astype(np.float32)
        ycur = lab_e[buy].astype(np.int64)
        cumulative += len(buy)

        preds = {}
        p2_after, p2_frozen = [], []
        em = ~held
        for seed in HEAD_SEEDS:
            rng = np.random.default_rng(seed)
            Xb, yb = [], []
            for cc, ii in src_by_class.items():
                jj = ii[rng.choice(len(ii), min(HEAD_CAP, len(ii)), replace=False)]
                Xb.append(src_X[jj]); yb.append(np.full(len(jj), cc))
            if paid_X:
                Xb.extend(paid_X); yb.extend(paid_y)
            if len(Xcur):
                Xb.append(Xcur); yb.append(ycur)
            Xb = np.vstack(Xb); yb = np.concatenate(yb)
            clf = fit_head(Xb, yb)
            pred = clf.predict(emb_e)
            preds[seed] = pred.astype(np.int64)
            p2_after.append(jr.macro_f1_all(lab_e[em], pred[em], all_classes))
            p2_frozen.append(jr.macro_f1_all(lab_e[em], pred_e[em], all_classes))

        if len(Xcur):
            paid_X.append(Xcur); paid_y.append(ycur)   # permanent -> never re-bought

        np.savez(os.path.join(npz_dir, f"WEEK-2022-{w:02d}.npz"),
                 true_labels=lab_e, pred_labels=preds[HEAD_SEEDS[0]],
                 pred_labels_s2=preds[HEAD_SEEDS[1]],
                 embedding_indices=idx, labeled_mask=held)

        pa, pf = float(np.mean(p2_after)), float(np.mean(p2_frozen))
        per_week[f"{w:02d}"] = {
            "labels_spent": int(len(buy)), "cumulative_labels": cumulative,
            "bank_rows": int(sum(len(x) for x in paid_X)),
            "p2_after": round(pa, 4), "p2_frozen": round(pf, 4),
            "p2_per_seed": [round(v, 4) for v in p2_after],
            "seconds": round(time.time() - t0, 1)}
        print(f"[wk {w:>2}] arm={args.arm} labels={len(buy)} cum={cumulative} | "
              f"globalF1 {pf:.4f} -> {pa:.4f} (d{pa - pf:+.4f})", flush=True)
        _dump(out, per_week, args, tag, total_onset_apps, len(already_bought))

    print(f"done; arm={args.arm} tag={tag} cumulative={cumulative} "
          f"(avg {cumulative/(args.weeks[1]-args.weeks[0]+1):.1f}/wk) -> {out}", flush=True)


def _dump(out, per_week, args, tag, n_onset, n_distinct):
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    wk = sorted(per_week)
    fq = [k for k in wk if int(k) >= 41]
    json.dump({
        "experiment": f"BUY-ONCE-AT-ONSET {args.arm}; bank-refit machinery verbatim "
                      "from oracle_repair_runner.py / flat_bankrefit_ctrl.py",
        "tag": tag, "arm": args.arm, "onset_src": args.onset_src, "plan": args.plan,
        "flat_total": args.flat_total, "sel_seed": args.sel_seed,
        "head_seeds": HEAD_SEEDS, "source_week": REF_WEEK,
        "n_onset_apps": n_onset, "n_distinct_classes_bought": n_distinct,
        "n_episodes": n_onset if args.arm == "buy_per_episode" else None,
        "labels_bought": int(per_week[wk[-1]]["cumulative_labels"]),
        "total_labels": int(per_week[wk[-1]]["cumulative_labels"]),
        "labels_per_week_avg": float(np.mean([per_week[k]["labels_spent"] for k in wk])),
        "labels_per_week_fq_avg": float(np.mean([per_week[k]["labels_spent"] for k in fq])) if fq else None,
        "p2_whole": float(np.mean([per_week[k]["p2_after"] for k in wk])),
        "p2_final_quarter": float(np.mean([per_week[k]["p2_after"] for k in fq])) if fq else None,
        "p2_frozen_whole": float(np.mean([per_week[k]["p2_frozen"] for k in wk])),
        "p2_frozen_final_quarter": float(np.mean([per_week[k]["p2_frozen"] for k in fq])) if fq else None,
        "weeks": per_week}, open(out, "w"), indent=2)


if __name__ == "__main__":
    main()
