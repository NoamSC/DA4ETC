# Why the closed-world repair fails — what the oracle isolated, and the real core

*2026-07-04. The question: our few-shot repair does nothing on the closed-world degraded
regime (−0.03). Is that because the REPAIR mechanism is broken (fixable), or because the
frozen EMBEDDER's latent space can't support recovery (deeper)? We used an oracle to
separate these two.*

---

## 1. The two candidate "cores", and how the oracle tells them apart

The repair = a linear head on the frozen embeddings. It can fail for two independent reasons:

- **(A) Embedder core:** the frozen features simply aren't linearly separable on the
  drifted classes — so *no* linear head, however trained, can recover. Deep problem.
- **(B) Repair core:** the features *are* separable, but our *mechanism* wastes that —
  too few shots (K=10), a stale-sample-polluted bank, under-converged fits. Fixable.

**The oracle isolates (A) from (B).** We train a linear head on each degraded window's
OWN labels — thousands of them, a disjoint 60/40 transductive split, converged. This
deliberately removes every repair-side excuse (label scarcity, bank pollution, few-shot
noise, warm-start caps). So the oracle probe = **the best any linear head could possibly
do on the frozen features.** Whatever it *still* can't do is (A), the embedder's fault;
the gap between the oracle and our real repair is (B), the mechanism's fault.

## 2. What the oracle measured (degraded-window means)

| | our real K=10 repair | **ORACLE linear head** | deployed (broken) | retrain (updates embedder) |
|---|---|---|---|---|
| quarter | −0.03 vs dep | **0.616** | 0.564 | 0.669 |
| early | −0.04 vs dep | **0.631** | 0.578 | 0.672 |

Decompose the total recoverable gap (retrain − deployed ≈ **+0.10**):

- **Embedder ceiling (A):** oracle − deployed = **+0.05** (quarter), **+0.05** (early).
  Even with unlimited labels, a linear head on the frozen features recovers only **~half**
  the gap, and stays **−0.05 short of retrain**.
- **Repair-side waste (B):** oracle − our-real-repair ≈ **+0.08** (our repair sits at
  −0.03, the oracle at +0.05). Our mechanism throws away everything the frozen features
  *could* give.

## 3. THE REAL CORE — the embedder, and here's the proof

Fixing (B) is worth at most +0.05 (the oracle ceiling). But the ceiling itself is the
story. The decisive test: **how much headroom does a linear head have over the deployed
head, and does the frozen embedder keep the classes separable over time?** Transductive
oracle probe per window, closed-world vs CESNET:

| dataset | oracle-probe (near→far source) | **oracle-probe − deployed** |
|---|---|---|
| **CESNET W16** | 0.836 → 0.799 (holds all year) | **+0.13** |
| **CESNET W1** | 0.796 → 0.759 (holds) | **+0.30** |
| closed-world early | 0.683 → 0.644 | **+0.01** |
| closed-world quarter | 0.719 → 0.639 | **+0.03** |

**This is the core, in one line:** on CESNET the frozen embedder keeps the classes
**linearly separable at ~0.80 across the whole year, far above the decaying deployed head
(+0.13 to +0.30 of headroom)** — so a refit linear head recovers the drift and the repair
works. On the closed-world set the frozen embedder's oracle separability is only
**~0.66–0.72, barely above (or even below) its own deployed head (+0.01 to +0.03)** — so
there is **almost nothing for any linear head to recover.**

The closed-world **latent space is the bottleneck.** It is not that our repair is
clumsy (though it is, separately, by ~+0.08) — it is that *even a perfect linear head on
these frozen features can only reach +0.05, because the features barely separate the
drifted classes better than the already-broken deployed head does.* On CESNET that same
oracle head has +0.13–0.30 to work with; that difference is the whole story.

## 4. Why is the closed-world embedder's latent space so weak? — the root-cause lead

Same architecture, but the training data differs starkly:

- **CESNET embedder: 7 DAYS of traffic, 100 epochs** (a full week's `train.parquet`).
- **Closed-world embedder: 7 HOURS of ONE day, 30 epochs** (7 hourly chunks, Sept 14 2024).

Not a sample-*count* gap (~17k labeled samples/class either way) — a **temporal-diversity
and training-budget** gap. The closed-world embedder saw a single-day snapshot, so it
learned narrow, day-specific features that don't separate the classes robustly (oracle
probe only ~0.68) and don't generalize through 5–6 months of drift. CESNET saw a full
week and 3× the epochs, learning a representation that stays linearly separable at ~0.80
all year.

## 5. The open question (test running) — is the core FIXABLE?

If the weak latent space is caused by narrow training data, retraining the embedder on
diverse data should lift its oracle separability toward CESNET-like levels.

**Diversity test (639646 train → 639943 probe, running).** Retrain the closed-world
embedder on Sept-2024 source data spread over more days, then oracle-probe the degraded
windows. AUDITED (results/critics_allot/diversity_audit.md) — findings applied:
- ✅ NO drift leakage (all 52 train chunks are domain_1 / Sept 14–17 2024, verified).
- ✅ same architecture, same 113-class label mapping, sane convergence (val ~79%).
- ⚠️ QUANTITY: diverse trains on ~5.04M rows vs original ~6.93M (**27% FEWER**, not
  "same"). Direction is favorable (diverse is handicapped), so a WIN still proves the
  point; a TIE would be ambiguous (rerun with matched quantity if so).
- ⚠️ SPREAD: ~2.2 days (Sept 14–16), not "~5 days" — still ~7× the original's 7 hours.
- 🐛 FIXED — PROBE FAIRNESS: the original probe ran at data_sample_frac 0.1 (10×) vs the
  frozen 0.616 baseline's 1% → a sampling-artifact confound. Fix: (a) diverse probe
  rerun at frac 0.01 (639943); (b) frozen baseline recomputed through the IDENTICAL
  fresh-forward pipeline at frac 0.01 (639944) — so the comparison is diverse-probe vs
  **frozen-samepipe**, both computed the same way (the stored-1% 0.616 is NOT the
  comparison baseline).

- **oracle-probe jumps toward ~0.80 (headroom over deployed grows)** → the core is a
  **fixable data/training problem**: the deployed embedder was under-trained on temporal
  diversity; a properly-trained embedder + our monitor + few-shot repair should then work
  on this dataset like CESNET.
- **oracle-probe stays ~0.68** → the Sept→Feb/Mar shift is a genuine **domain gap** that
  source-domain data cannot span; the embedder must be updated on target-domain data
  (i.e., retrain is unavoidable), and the honest paper story stands: detect label-free,
  retrain when the drift is feature-level.

---

### One-paragraph summary
Using an oracle linear head (unlimited in-window labels) we isolated the frozen embedder
from the repair mechanism. The oracle shows the **core is the embedder, not the repair**:
on the closed-world set the frozen features are barely more separable than the broken
deployed head (+0.01–0.03 headroom), so no linear head can recover much — whereas on
CESNET the same frozen features stay separable at ~0.80 (+0.13–0.30 headroom), which is
why the identical mechanism works there. The likely root cause is training data: the
closed-world embedder saw 7 hours of one day vs CESNET's 7 days; a diversity-retraining
test is running to confirm whether that's fixable or a true domain gap.
