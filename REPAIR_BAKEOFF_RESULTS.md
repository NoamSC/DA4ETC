# Repair improvement bake-off — results & honest conclusion

Goal: find a **better few-shot repair** for degraded classes (retraining off the table).
We ran a diagnostic, a shared plug-in bake-off of 8 retraining-free repair variants,
joint-repair validation of the winners, and an independent validity critic.

## TL;DR
The easy wins (normalization, multi-prototype) look huge on a **per-class** recall metric
but **do not survive joint validation** — their recall gains are *poaching* artifacts
(stolen from neighbour classes). **Plain NCM is a stronger baseline than it looked; no cheap
variant meaningfully beats it.** The principled direction (a *discriminative, anti-poaching*
boundary, per the diagnostic) is the only promising untested lever — `logreg` is the one
clean-but-modest signal — and a proper discriminative joint repair is the concrete next
experiment.

## 1. Diagnostic — why NCM fails the worst classes
(`scripts/analysis/repair_variants/` diagnostic; mirrored repair, Week-16)
Of the lost recall on the worst-degraded classes:
- **(b) confuser overlap — DOMINANT (~51–62%)**: the teleported class lands on top of one
  specific other class; a generative nearest-mean can't carve the boundary (and *poaches*
  the confuser).
- (c) multimodality — strong second (~25–38%): bimodal teleportations a single mean blends.
- (a) too-few-shots — minor (~10%); support size is uncorrelated with success (r=0.035).
→ the data says: **discriminative one-vs-confuser** (LR / shared-cov Mahalanobis / pairwise),
with **multi-prototype/transductive** for the multimodal tail. (Caveat: "worst-20 by frozen
F1" includes clean teleportations that repair trivially — it oversells the worst case.)

## 2. Per-class bake-off — mean repaired recall over flagged-degraded class-weeks
Shared harness (`scripts/analysis/repair_variants/harness.py`), K=10, seeds {1,42}; every
variant measured identically; `hybrid_compare.py --repair` for the full metrics.

| variant | Wk-16 recall (Δ vs NCM) | Wk-1 recall (Δ) |
|---|---|---|
| **SimpleShot** (L2-norm + center, NCM) | 0.809 (**+0.179**) | 0.846 (**+0.186**) |
| **multiproto** (k=2) | 0.786 (+0.156) | 0.827 (+0.166) |
| **logreg** (one-vs-background) | 0.704 (+0.075) | 0.740 (+0.080) |
| NCM (baseline) | 0.630 | 0.661 |
| mahalanobis (whitened) | 0.627 (−0.003) | 0.655 (−0.006) |
| cosine | 0.625 (−0.004) | 0.618 (−0.043) |
| transductive | 0.615 (−0.015) | 0.619 (−0.041) |
| logreg_confuser | 0.615 (−0.015) | 0.653 (−0.007) |

Full metric (Week-16, via hybrid_compare) exposes a **precision cost** in the recall winners:

| variant | acc | deg-recall | top-20 | year-F1 | classes-kept |
|---|---|---|---|---|---|
| NCM | 0.816 | 0.573 | 0.359 | 0.647 | 139 |
| **logreg** | 0.819 | 0.604 | 0.382 | **0.649** | **139** |
| multiproto | 0.827 | 0.644 | 0.399 | 0.639 | 137 |
| SimpleShot | 0.832 | 0.656 | 0.403 | **0.623** | **135** |

logreg is the only one that lifts recall **without** dropping year-F1/classes-kept (no
precision cost) — the discriminative signature the diagnostic predicted.

## 3. The catch — JOINT validation (the decisive test)
The per-class harness repairs one class at a time, so it is **blind to poaching** (the
critic's BLOCKER, independently confirmed). Re-running the winners inside the *full* joint
repair (`joint_repair_allflagged`, all flagged classes compete, global macro-F1 over 180
classes — this *sees* collateral):

| joint repair | global macro-F1 before → after | Δ | stable Δ |
|---|---|---|---|
| **NCM (baseline)** | 0.5603 → **0.6008** | +0.0405 | +0.0112 |
| SimpleShot (`joint_repair_simpleshot.py`) | 0.5589 → 0.5979 | +0.0390 | +0.0119 |
| multiproto k-NN (`joint_repair_knnall.py`) | 0.5603 → 0.6022 | +0.0419 | +0.0046 |

**SimpleShot's +0.18 per-class recall → −0.003 global F1 in joint** (marginally worse than
NCM). multiproto is +0.0014 (negligible) and poaches stable classes more (stable Δ 0.0046 vs
NCM 0.0112). The per-class recall gains are **collateral, not real improvement.**

## 4. Critic verdict
The per-class harness over-credits recall-greedy methods (a "say-yes" classifier raises
recall and tanks precision); trustworthy only for the recall objective, and **joint
validation is mandatory** — which we then did, and it overturned the headline. The critic
also flagged the worst-20-includes-easy-teleportations caveat (handled).

## 5. Honest conclusion & next step
- **No cheap retraining-free variant tested here beats NCM's joint repair** (+0.0405 global
  macro-F1). Normalization/structure tricks trade precision for recall and net to ~0.
- The **discriminative anti-poaching** direction is the right one (diagnostic + critic
  agree; `logreg` shows a clean per-class gain with no precision cost) but was **not yet
  realized in the joint decision** — my `logreg_confuser` was too conservative (AND-gate
  killed recall), and a proper version needs LR/Mahalanobis boundaries vs the identified
  confuser, calibrated against the stable prototypes, integrated into the global arg-min.
- **Concrete next experiment:** a discriminative joint repair (per-flagged-class one-vs-
  confuser boundary in the joint decision), validated by global *and stable* macro-F1 — the
  only configuration that can show a real, non-poaching gain.

## 6. FOLLOW-UP — discriminative joint repair BEATS NCM (updates §5)
The §5 conclusion ("nothing cheap beats NCM") held for *generative* variants. Building the
**discriminative** direction properly — as a **precision gate**, joint-validated — flips it.
`scripts/analysis/joint_repair_discriminative.py`: NCM keeps the recall (swapped prototype),
and each flagged class's discriminative boundary (LR on its K shots vs background) *demotes*
the confuser samples NCM poached (anti-poaching by construction). With **cluster-as-class**
(k clusters per flagged class, each a boundary vs background+siblings):

| joint repair (global macro-F1) | after | Δ vs NCM | Δ stable |
|---|---|---|---|
| NCM baseline | 0.6008 | — | +0.0112 |
| **discriminative gate** (lr, raw, k=3) | **0.6114** | **+0.0106** | +0.0004 |
| discriminative gate (lr, raw, k=2) | 0.6109 | +0.0101 | +0.0014 |

Consistent across regimes: **Week-1 +0.0137 over NCM** (Δ+0.1459 vs NCM +0.1322). Two firm
negatives: **recall-promotion poaches** (reclaiming true-c from the confuser sends global &
stable negative) — the gate must stay precision-only; and **SVM/Platt is too slow** (timed
out) — LR is the practical classifier. Open blemish under active work: the gate's Δstable is
~0 (it false-rejects some true-c, which land on stable classes) — testing **pairwise
c-vs-confuser** boundaries (sharper, per the diagnostic) to recover it. Raw features beat the
prototype-distance map here. Best config so far: **LR + raw + cluster-as-class + precision
gate**, the discriminative anti-poaching repair the diagnostic predicted.

## 7. Is the ceiling the EMBEDDER or the CLASSIFIER? — the embedder is fine
For the 20 worst teleported classes, we asked: are the teleported class and its confuser
separable in the FROZEN latent space, or has the embedder conflated them? Oracle test:
train a 2-class classifier on the FULL current-week labels of (c, its confuser) and measure
CV AUC. Result (8 qualifying worst pairs, frozen recall ~0.01):
  **oracle-linear AUC 0.996, oracle-RBF 0.997; 8/8 separable (AUC>=0.9), 0/8 conflated.**
So it is a **separation challenge, not a representation ceiling.** The teleported class and
its confuser are near-perfectly (and LINEARLY) separable in the frozen embedding; the model
gets ~0.01 recall on them only because it fits that easy boundary from **K=10 shots + stale
source negatives** while the oracle uses full current-week data. This reconciles the
diagnostic: the classes overlap in their MEANS (generative NCM dies -- "confuser overlap")
but a BOUNDARY separates them cleanly. Implication: the +0.01 gain is a **label-efficiency**
limit with large headroom (oracle ~0.996 AUC), and the right lever is **transductive / self-
training on the abundant unlabeled current-week data** the monitor localizes -- NOT a fancier
classifier (the boundary is already linear). `$JOBTMP/separability.py`. Transductive repair
(`--transductive` in joint_repair_discriminative.py) under test.

## 8. Label-efficiency curve & final verdict
Does more labels access the oracle's recall headroom? Sweep K with the precision GATE vs
boundary-driven ASSIGNMENT (promotion):
- **Gate (precision): more labels help monotonically, safely.** K=50 -> 0.6114 (+0.0106,
  stable +0.0004); **K=300 -> 0.6138 (+0.0129 over NCM, stable +0.0042)** -- both axes >=0.
  This is the best repair found.
- **Promotion (assignment): more labels make it WORSE.** K=50 +0.0277g/-0.0162s -> K=300
  -0.0025g/-0.0412s. Assignment poaches, and more c-data just widens c's claimed region
  against stale/background negatives -- it moves AWAY from the oracle boundary.

**VERDICT.** The recall headroom (oracle 0.996 AUC) is real but **inaccessible to few-shot
assignment**: the oracle uses *balanced, current-week c-vs-confuser* labels, whereas the
repair has stale earlier-week shots and background negatives. The **deployable win** is the
discriminative **precision gate** (LR, raw feats, cluster-as-class, K shots vs background;
demote NCM's poached confuser samples): **+0.0106 (K=50) to +0.0129 (K=300) global macro-F1
over NCM's joint repair, both regimes** (Week-1 +0.0174 at K=50), keeping stable >=0.
The path to the large headroom is not a better classifier (boundary is already linear) nor a
better embedder (0.996 separable) -- it is **current-week, confuser-specific labels** (i.e.
label a few of the *confuser's* current flows too, not just c's), which would let a balanced
boundary approach the oracle. That is the concrete next experiment if the headroom is worth
the extra labels.

## 9. Closing the gap to the oracle: current positives + CLEAN historical negatives
Given the oracle-separability finding (§7), we redesigned the repair's DATA (not the
classifier): (a) label K **current-eval-week** samples of the class (held out from eval,
no leakage) instead of stale earlier-week shots; (b) negatives from a **clean historical
bank** — the confuser (a stable class) sampled from **all weeks before eval** — instead of
source-week background or unlabeled (PU) current traffic. Fair (held-out) eval, Week-16:

| repair (fair held-out eval, K=50) | Δ global | Δ stable |
|---|---|---|
| **current positives + clean historical negatives + gate** | **+0.0202** | +0.0015 |
| stale positives + background + gate (prior best) | +0.0168 | +0.0025 |
| current positives + PU-unlabeled negatives + gate | +0.0136 | -0.0040 |
| stale positives + clean historical negatives | +0.0164 | +0.0008 |

**Both ingredients are needed together** (+0.0034 over the prior best): current positives
alone (PU negatives) LOSE; clean negatives alone (stale positives) don't help. Current +
clean is the winning combo -- exactly the two data fixes the separability analysis implied.

**But the recall headroom stays out of reach: PROMOTION poaches even with clean negatives.**
Why: the oracle's 0.996 is a **pairwise** property (c vs its one confuser). The precision
GATE exploits it because it's a LOCAL decision (demote within c's NCM region, where the
confuser is the competitor -- pairwise). PROMOTION is a GLOBAL assignment: it needs c
separated from ALL ~178 classes, which a boundary trained against the confuser (or even
all-prior) does not guarantee from few labels. So **the gate is the right architecture**,
clean current-vs-historical data is the right data, and the label-free ceiling is a modest
but real improvement; the large pairwise headroom is only reachable by a per-class local
decision, not global recall reassignment. (Note: current-shots inherently only repairs
classes with >=K current samples -- it excludes the tiniest degraded classes, which stale
pooling covers; a deployed system would use current+clean where possible, stale otherwise.)

## Reusable artifacts (committed)
`scripts/analysis/repair_variants/{harness,util,leaderboard}.py` + 9 `variant_*.py`;
`scripts/analysis/hybrid_compare.py --repair`; `scripts/analysis/joint_repair_{simpleshot,knnall}.py`;
SLURM: `slurm_files/run_repair_variants*.slurm`. Outputs under `results/repair/var_*`,
`results/repair/joint_repair_{simpleshot,knnall}_v01`.
