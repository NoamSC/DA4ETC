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

## 3. THE REAL CORE — the embedder (clean, within-dataset finding)

Fixing (B) is worth at most +0.05 (the oracle ceiling). The ceiling itself is the story:
on the closed-world degraded windows the oracle linear head has almost **no headroom over
the deployed head** — probe − deployed = **+0.01 (early) / +0.03 (quarter)**. So *even a
perfect linear head on these frozen features can only reach +0.05*; the features barely
separate the drifted classes better than the already-broken deployed head does. The
**closed-world latent space is the bottleneck, not our repair mechanism.** This is a
clean within-dataset result (same embedder, same data, oracle vs deployed).

## 4. Why is the latent space weak? — hypothesis: temporal diversity (NOT yet proven)

Candidate cause: the closed-world embedder was trained on **7 HOURS of ONE day** (7 hourly
chunks, Sept 14 2024, ~17k labeled samples/class — plenty of count, tiny time span), and
must generalize to Feb/Mar 2025.

⚠️ **The CESNET contrast is MOTIVATION, not proof — it does NOT isolate variables.** For
reference, a CESNET frozen embedder keeps oracle separability at ~0.80 (+0.13/+0.30 over
deployed) across its year, vs the closed-world ~0.68 (+0.01/+0.03). BUT the two embedders
differ in almost everything, so this cannot be attributed to data diversity:

| | CESNET | closed-world |
|---|---|---|
| training time span | 7 days | 7 hours (1 day) |
| epochs | 100 | 30 |
| batch size | 64 | 256 |
| architecture | real flowstats (44-d) | flowstats *derived* from PPI (diff. dim) |
| classes | 180 | 113 |
| dataset | TLS | closed-world traffic |

Epochs, batch, architecture, class count and the datasets themselves are all confounded
with time-span, and the two traffic types may simply be inherently more/less separable.
So "0.80 vs 0.68" only *motivates* the diversity hypothesis; it does not prove it.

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
