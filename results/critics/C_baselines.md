# Critic C — Baseline Fairness Audit

_Paper: `paper/main.tex` (v12). Lens: does every baseline get a fair shot?_
_Date: 2026-07-03. Evidence: `UDA_BENCHMARK_STATUS.md`, `TTA_RERUN_HANDOFF.md`,
`MAINTENANCE_MECHANISM_V2.md`, `REPAIR_BAKEOFF_RESULTS.md`, `results/labeling_cost/*.json`,
`figs/isolation*/isolation_metrics_fwd.json`, `scripts/analysis/labeling_cost_per_year.py`,
`scripts/inference/run_inference.py` + two experiments I ran myself (Sec. E below)._

Overlap note: Critic B already covers in-sample threshold calibration, the v5
recall-tuned detector, deploy-if-helps `max()`, and budget undercounting — I do not
re-litigate those; my findings below are the *baseline-side* fairness gaps.

What is already fair (credit where due): the frozen-source protocol gives every method
identical samples (seeded loader, post-audit); TENT/CoTTA are reported at the fair bs256
point with the bs64 artifact exposed rather than hidden; episodic weekly reset (the
error-accumulation-safe config) is used; DANN got its own bug fixed *in its favor*
(BN combined-batch fix), the most favorable transductive per-target-week diagonal, and a
λ=0 retraining control; CORAL's λ was calibrated (1→100) when found too weak; the retrain
baselines in tab:labelcost are idealised UP (recover-to-peak); and the head has real
label-matched comparators (NCM at same budget, a user-forced fair SVM rematch, MLP/RFF).
The problems below are where that parity breaks.

---

## Finding 1 — tab:labelcost's Week-1 UDA row contradicts the paper's own Table II: DANN-diagonal gets 0.670 at ZERO labels, ≈ "Ours K=50" (0.668)
**SEVERITY: HIGH (internal inconsistency, in the baseline's disfavor, in the flagship table)**

- `tab:labelcost` (main.tex ~L1241-1243), Week-1 block: "UDA/TTA (DANN, TENT, CoTTA) — 0
  labels — ≤ 0.603", justified by footnote *a* which cites **only the Week-16** DANN delta
  (+0.006).
- The paper's own Table II (`tab:nt_merged`, L699) reports **DANN (diagonal) Week-1 = 0.670,
  Δ = +0.067** — the same 10%/seed-42 stream the cost table's frozen row (0.603 vs 0.608)
  comes from. `CRITIC_LOG.md` iteration 6 records exactly these numbers.
- So in the **degraded regime the zero-label baseline ties the paper's own headline row**
  (DANN ~0.670 vs Ours K=50 0.668, Ours lean 0.654). "Ours is the only sub-million-label
  strategy that helps rather than harms, **in both regimes**" (L1192-93) is false as
  written: DANN is a zero-label strategy that helps in the Week-1 regime.
- The paper has a good defense — the λ=0 control shows the W1 gain is alignment to a
  genuinely *global* (sensor) shift, it costs 52 adversarial GPU retrains/yr with
  transductive access to each week, and it does nothing in the clean per-class regime —
  but the table must *carry* that defense, not hide the number behind "≤".

**FIX (text/table only, no new runs):** split the UDA/TTA row: "TENT/CoTTA — 0 — ≤0.603"
and "DANN-diagonal — 0 (but 52 adversarial retrains/yr, transductive) — 0.670 (W1) /
0.802 (W16)". Add one sentence: its W1 gain is the global sensor event (λ=0 control),
so it is not a per-class maintenance strategy; in the clean regime it is below "do
nothing + our repair" at any budget. Also state the *compute* axis symmetrically once:
DANN-diagonal = 52 GPU retrains/yr; our head = 52 warm-started convex refits (~seconds
to ~100 s/wk measured in `results/head_round2/week_40.json` `fit_s`). Right now the
table prices labels only, which is the one axis on which DANN (W1) wins.

## Finding 2 — The "MFWDD ⇒ full retrain (millions of labels)" floor is contradicted by the paper's own repair mechanism; I ran the hybrid and it lands at ~33k labels/yr, not millions
**SEVERITY: HIGH (the cost table's central dichotomy; a reviewer can build this hybrid from the paper's own artifacts)**

Footnote *c* of tab:labelcost: "a global detector cannot name the broken class … so every
alarm forces a full retrain." But the paper *also* shows (i) per-class MFWDD scores exist
(the footnote itself quotes their per-class AUROC 0.72, recall cap 0.62), and (ii)
over-flagging is nearly free — "false alarms cost labels, not quality"
(`MAINTENANCE_MECHANISM_V2.md` round-2 verdict; the v5 detector is *built* on this). Those
two facts together license an MFWDD-flags + K-shot-repair hybrid — the paper denies MFWDD
access to the repair mechanism it grants itself.

**I ran it** (Sec. E, `mfwdd_hybrid.py`): same cached panel, ground truth, measured
post-repair F1 substitution and episode/FA label accounting as
`scripts/analysis/labeling_cost_per_year.py`; the only change is which score gates the
substitution (`S_mfwdd` at the table's own recall-matching procedure, vs `R_corr` at the
paper's threshold, vs flag-everything):

| gate (K=10) | W16 catalogue F1 (frozen 0.686) | W16 labels/yr | W1 catalogue F1 (frozen 0.467) | W1 labels/yr |
|---|---|---|---|---|
| ours (paper thr) | **0.712** | 4.6k | **0.537** | 5.2k |
| **MFWDD per-class + our repair** | 0.698 | 33k | 0.514 | 14k |
| flag-everything (no detector) | 0.712 | 43k | 0.537 | 19k |
| full retrain (paper's MFWDD row) | 0.785 idealised | **17-50M** | 0.537 idealised | 16.6M |

- MFWDD+repair captures **46% (W16) / 67% (W1) of ours' catalogue-F1 lift at ~0.2-0.4% of
  one retrain** — 3 orders of magnitude below the "millions" the table charges it.
- Worse for the framing: **flag-everything (no detector at all) matches ours' catalogue-mean
  F1 exactly** (it must — the "ours" F1 substitution is fed by the *all-flagged* repair run,
  `labeling_cost_per_year.py` L51-58) at ~43-88k labels/yr ≈ 0.5-1.1% of ONE retrain. So on
  the catalogue mean, the detector is a **label-efficiency device (9-19× fewer labels), not a
  quality device**, and *any* flagging policy + the K-shot repair is sub-million.

**FIX:** add the hybrid row (and ideally the flag-everything row) to tab:labelcost, and
reword: not "the only way to do better costs millions" but "a global detector can drive
the same repair only by over-labeling ~7× (and it still misses the 38% of degraded
class-weeks above its recall cap, costing about half the lift); the per-class monitor is
what makes the budget minimal." That is a true, defensible claim; the current dichotomy
is a strawman a reviewer can break with the paper's own artifacts. (If the head mechanism
paragraph stays, the same hybrid should be quoted there — `joint_repair_discriminative.py
--flags` accepts an MFWDD-derived flags matrix.)

## Finding 3 — The TTA negative-transfer leg tested only the 2021-22 canon at single default hyperparameters; the label-shift-robust TTA family the paper's own thesis predicts would do better is neither run nor cited
**SEVERITY: HIGH (the anti-TTA conclusion; the asymmetry of tuning effort is documented in the repo)**

- What was run: TENT and CoTTA at **one LR (1e-3), one step**, two batch sizes; CoTTA with
  Gaussian-noise-only augmentation (`noise_std=0.02`, `n_aug=32`) and `ap=0.9` — which the
  repo's own audit notes "fires on ~every 180-class sample" (`UDA_BENCHMARK_STATUS.md`
  finding 2), i.e. CoTTA runs permanently in its noisiest pseudo-label regime.
  `TTA_RERUN_HANDOFF.md` explicitly lists "adaptation LR … noise_std … revisit if CoTTA
  underperforms" as untested levers — never revisited.
- Effort parity: CORAL's λ was recalibrated 1→100 when found "~1000× too weak"; DANN got a
  BN bug-fix in its favor + the most-favorable transductive diagonal; ours went through a
  documented v1→v5 detector ladder and a ~28-config bank/head sweep
  (`results/bank_round2/`, `MAINTENANCE_MECHANISM_V2.md` ledger). TENT/CoTTA got bug fixes
  but **zero hyperparameter search**.
- The strongest KNOWN variants not run: **EATA** (ICML'22: reliability-filtered entropy +
  anti-forgetting Fisher regularizer), **SAR** (ICLR'23: sharpness-aware, reliable-sample
  entropy minimization, *explicitly built for online imbalanced label shift and small
  batches*), **NOTE** (NeurIPS'22: instance-aware BN for non-i.i.d. streams), **RoTTA**
  (CVPR'23), **LAME** (CVPR'22: output-only, no parameter update — cannot negative-transfer
  by construction). These target exactly the failure mode the paper reports (entropy
  minimization + BN stats collapsing under temporally correlated, label-shifted streams).
  None appears in main.tex or `paper/litrature/SUMMARIES.md`. The claim "the failure …
  points to the global *scope* of the update rather than to any one algorithm" (L627-629)
  is inferred from two members of the family whose documented failure modes these
  successors were designed to remove.
- **Probe I ran** (Sec. E): TENT bs256 at lr=1e-4 vs the shipped lr=1e-3, far weeks 49-52
  (where the paper says damage is largest), identical population. Result pending at write
  time — see Sec. E for the outcome and interpretation rule agreed in advance: if the
  lr=1e-4 deltas move to ≈0, the bs256 "mild but still negative" magnitude is an LR
  artifact and the text must scope the claim; if they stay negative, the paper gains a
  free robustness sentence.

**FIX (cheapest first):** (i) cite EATA/SAR/NOTE/RoTTA and scope the claim to "canonical
global TTA (TENT/CoTTA) at their standard configurations"; (ii) report the lr sensitivity
probe; (iii) if budget allows, run SAR — it is TENT-shaped (BN-affine-only, one line of
sample filtering + SAM step), reuses the existing harness, and is the single variant a
NOMS/CNSM reviewer is most likely to demand.

## Finding 4 — The "MFWDD-style" reimplementation is softmax-space; the favorability argument covers false alarms only, not detection power — yet the paper scores it on detection (AUROC 0.665/0.586)
**SEVERITY: MEDIUM (the 22×/6× headline multiplier is against a possibly weakened stand-in)**

- Footnote (L366-372): the softmax-space variant is "if anything the more favorable one,
  since a raw input-feature distance fires **at least as hard under a benign volume
  spike**." True — for the *false-alarm* side. It says nothing about the *hit* side, and
  the headline comparisons (Table `tab:auroc` AUROC 0.665, W16 replication 0.586,
  isolation "barely fires at all") are detection-power results.
- The original MFWDD, on this same dataset, **did** fire on the Week-10 event (L458-460
  cites it triggering two retrainings) — while the paper's softmax-space stand-in earns
  AUROC 0.665 on a task whose positives are dominated by that same event. A raw-feature /
  flowstats implementation with MFWDD's actual feature-weighting could plausibly catch the
  sensor break much better; the softmax bottleneck (180-dim, post-model) can only lose
  input-space information.
- The 22× (abstract) and 6× FAR multipliers are therefore against a reimplementation whose
  detection side may be handicapped, with the favorability argument pointing the wrong way.

**FIX:** either add the input-space variant (per-channel flowstats histograms + feature
importances — the Allot monitor script `scripts/analysis/allot_monitor_auroc.py` already
implements exactly this recipe, so it is a port, not new research), or state the
limitation symmetrically: "our stand-in may understate MFWDD's raw-feature detection
power; its false-alarm behavior, our comparison axis, is if anything favored." Keep the
claim anchored on FAR (where the argument holds), not on AUROC.

## Finding 5 — The deployed-frozen-softmax comparator is label-starved by construction; the one operator-natural label-matched control (fine-tune the deployed model on the same paid bank) is missing
**SEVERITY: MEDIUM (the +0.086/+0.208 head numbers are vs a 0-label comparator)**

- The head consumes ~16.5-20k labels/yr; "deployed" consumes none. The paper does have
  label-matched controls *within* the frozen-embedder family (NCM at same budget, SVM/MLP/
  RFF heads, `labelmatched_baseline.py` for the prototype repair) — good. What is missing
  is the baseline an operator would actually try first: **supervised fine-tuning of the
  deployed network (or last layer warm-started from deployed weights) on the identical
  paid bank**. The frozen-embedder thesis predicts it overfits/poaches at these label
  counts — but that is a prediction, not a measurement, and it is the natural reviewer
  ask ("your +0.208 might be reachable by ordinary few-shot fine-tuning").
- Mitigating: the QUIC-horizon caveat is honestly stated; the oracle-bank ceiling bounds
  what any same-label method could do.

**FIX:** one full-year run of `joint_repair_discriminative.py`-style eval where the
"head" is the deployed classifier's own final layer fine-tuned on the paid bank (and, if
cheap, a low-LR full-model fine-tune at 2-3 checkpoint weeks). If it loses, the
frozen-embedder claim gains its missing control; if it wins, better to know now.

## Finding 6 — MFWDD's isolation operating point is set at a ~5× stricter false-alarm budget than ours in the "barely fires" comparison
**SEVERITY: LOW-MEDIUM (one-line disclosure)**

`figs/isolation_w16/isolation_metrics_fwd.json` operating points: ours thr → natural
bleed 4.9%, recall 0.78; MFWDD thr → natural bleed **1.0%**, recall 0.013. All three
detectors were calibrated at the same clean-quantile *rule* (1% FPR on clean healthy
scores, `precision_isolation_ablation.py` L293-311) — symmetric in procedure — but
because ours' realized natural bleed is 4.9% vs MFWDD's 1.0%, the prose "the MFWDD-style
detector barely fires at all" (Sec. VI-C) compares detectors at unequal effective
false-alarm budgets. The matched-recall panel (fig D) is the fair one — good — but the
in-text sentence should cite the recall-matched number (bleed 0.79 at its 0.62 recall
cap, per `results/labeling_cost/*.json`), which is *more* damning and fair.

## Finding 7 — AdaBN, the paper's "≈neutral" control, is asserted from deltas the repo itself once flagged as within run-to-run noise; only the wk16/QUIC cells are 5-seed-confirmed
**SEVERITY: LOW (one scoping sentence)**

`UDA_BENCHMARK_STATUS.md` (audit finding 5): AdaBN's headline deltas are "smaller than
run-to-run noise → not reproducible, sign could flip." The post-fix deterministic loader
+ 5-seed confirmation resolved this for wk16 (−0.011) and QUIC (+0.020), but Week-1
(−0.009) is single-seed and the closed-world AdaBN row mixes bs64/bs256 provenance
(table caption admits it). Since AdaBN is the control that "pins the harm on global
parameter updates," say explicitly which cells carry seed error bars and that the
control's conclusion (|Δ| small vs gradient methods' large) is robust to the sign.

## Finding 8 — Hyperparameter-effort ledger (for the response letter, not the paper)
**SEVERITY: LOW (documentation)**

Approximate distinct evaluated configurations per method, from `exps/`, `results/`, and
the status docs: **ours** (detector v1-v5, thresholds, K∈{1,5,10,50}, ~28 bank/flag
variants, 6 head families, routing/eviction) ≈ **50-60**; **DANN** (λ searches on earlier
backbones, BN fix, diagonal, λ=0 control) ≈ 10; **CORAL/MMD** λ calibration ≈ 3-5 each;
**TENT/CoTTA** = **2 each** (bs64/bs256, one LR). A reviewer who asks "how much tuning did
each method get?" should receive this table with the honest gloss: the TTA methods were
run at their canonical published configs (defensible), but any sensitivity claim beyond
that is unsupported (Finding 3). Keep the ledger ready.

---

## E. Experiments run for this audit

### E1. MFWDD-flags + paper's own repair (hybrid), and flag-everything
Script: `/home/anatbr/students/noamshakedc/env/claude/config/jobs/5b35bc0b/tmp/mfwdd_hybrid.py`
(reuses `figs/isolation{,_w16}/isolation_scores_cache.npz`,
`results/repair/joint_repair_allflagged{,_w1}_v01/metrics.json`; identical ground truth,
substitution and label accounting as `labeling_cost_per_year.py`). Full output:

```
week16 (frozen 0.6855; 1847 degraded cw, 266 episodes)
ours(thr=paper)        F1 0.7123  recall 0.71  bleed 0.049  labels/yr 4.6k (28.5k per-cw)
MFWDD(recall-cap 0.62) F1 0.6979  recall 0.62  bleed 0.794  labels/yr 33.5k (66.4k per-cw)
flag-everything        F1 0.7123  recall 1.00  bleed 1.000  labels/yr 43.0k (87.9k per-cw)

week1 (frozen 0.4669; 6029 degraded cw, 336 episodes)
ours(thr=paper)        F1 0.5371  recall 0.80  bleed 0.157  labels/yr 5.2k (57.5k per-cw)
MFWDD(recall-cap 0.68) F1 0.5140  recall 0.68  bleed 0.740  labels/yr 14.0k (63.2k per-cw)
flag-everything        F1 0.5371  recall 1.00  bleed 1.000  labels/yr 19.2k (89.2k per-cw)
```
(K=10; "per-cw" = per flagged class-week upper bound, the unit the head mechanism pays.)

### E2. TENT LR-sensitivity probe (SLURM 637576, cpu-killable, no GPU)
TENT bs256, week-16 source, weeks 49-52 (far/drifted), identical 10%/seed-42 population;
task 0 = `--tent_lr 1e-4` (probe), task 1 = `--tent_lr 1e-3` (CPU device-control vs the
stored GPU run). Reference points (stored artifacts): vanilla 0.7456/0.7344/0.7245/0.7158,
TENT bs256 lr1e-3 (GPU) 0.726/0.718/0.700/0.706 → Δ −0.020/−0.016/−0.024/−0.010.
Outputs land in `/home/anatbr/students/noamshakedc/env/claude/config/jobs/5b35bc0b/tmp/tent_probe_w16_bs256_lr{1e-4,1e-3}/`.
**RESULT: [pending at write time — see addendum below when filled]**
Interpretation rule (pre-registered): Δ(1e-4) ≈ 0 ⇒ the residual bs256 negative transfer
is an LR artifact; Δ(1e-4) still < 0 ⇒ the paper's claim is LR-robust on far weeks and
can say so.

---

## Ranked summary
1. **[HIGH]** Fix the Week-1 UDA row of tab:labelcost — DANN-diagonal = 0.670 at 0 labels
   ties Ours K=50; footnote cites only the Week-16 number. (Text/table fix.)
2. **[HIGH]** Replace the "MFWDD ⇒ millions of labels" floor with the measured hybrid:
   MFWDD+our repair = 33k labels/yr for ~half the lift; flag-everything = ours' catalogue
   F1 at ~43-88k. The detector is a label-efficiency device — claim that, not the cliff.
3. **[HIGH]** Scope or shore up the anti-TTA leg: cite/run the label-shift-robust TTA
   family (SAR/EATA/NOTE/RoTTA/LAME); report the TENT-LR probe; acknowledge zero
   hyperparameter search on TENT/CoTTA vs calibrated CORAL/DANN.
4. **[MEDIUM]** MFWDD stand-in: favorability argument covers FAR only; add input-space
   variant (port from `allot_monitor_auroc.py`) or scope AUROC claims.
5. **[MEDIUM]** Add the label-matched "fine-tune deployed on the same paid bank" control
   for the head's +0.086/+0.208.
6. **[LOW-MED]** Quote MFWDD's recall-matched isolation numbers in prose, not the
   1%-FPR "barely fires" point.
7. **[LOW]** Scope AdaBN-neutrality to the 5-seed-confirmed cells.
8. **[LOW]** Keep the tuning-effort ledger for the rebuttal.
