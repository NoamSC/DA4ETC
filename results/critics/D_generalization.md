# Critic D — Generalization & External Validity

Paper: `paper/main.tex` (v12 skeleton, "The Illusion of Continuous Drift").
Lens: how far do the claims travel beyond the exact experimental setting?
Date: 2026-07-03. All line numbers refer to the current `paper/main.tex`.

Two original computations were run for this review (code inline below, reproducible):

- **(C1) Sampling-artifact check against `stats-week.json`.** For every teleporting
  class named in the paper (eset-edtd wk17, docker-registry wk27, skype wk28,
  eset-edf wk34), the per-week saved-flow count and proportion from
  `/home/anatbr/dataset/CESNET-TLS-Year22_v2/WEEK-2022-*/stats-week.json` show **no
  step at the cliff week** (week-over-week proportion ratios at the cliffs: 0.89,
  1.34, 1.01, 0.95 — all inside normal volatility). The teleportations are not
  volume/sampling-count artifacts at the level a reviewer can check. Caveat: saved
  counts are *post*-sampling; CESNET's per-service rates are re-tuned every 5 min and
  unpublished, so a rate step that the sampler absorbs is invisible in this check —
  but a flow-random rate change moves P(y), not P(x|y), so it cannot manufacture the
  latent-space jumps by itself.
- **(C2) Sub-weekly granularity check.** Day-level median `BYTES_REV` for eset-edtd
  from the raw parquet (weeks 15–19, train+test): stable at ~4919–4959 through
  2022-04-28, drops to 2811 on 2022-04-29 and 2705 through week 18 — the transition
  completes **within one day**, mid-week-17. A *secondary* shift then appears
  ~2022-05-10 (median rebounds to ~3913–3984). So "abrupt" survives daily
  resolution for the flagship class, but the "single jump, holds new position"
  narrative is a weekly-aggregation simplification: the day-level dynamics are
  multi-step.

---

## Findings (ranked)

### 1. [HIGH] The paper's *primary* contribution is validated on exactly one dataset

The monitor (mirror ρ, viral-spike AUROC/FAR, isolation, estimator sweep — all of
Sec. V/VI, Tables `tab:auroc`/`tab:statrigor`, Figs. mirror/auroc/auroc_w16/oodsweep/
sweep) and the repair economics (Tables `tab:whereitmatters`/`tab:labelcost`, the
weekly-refit head) run **only on CESNET-TLS-Year22**. CESNET-QUIC22 and the
proprietary set appear solely in the negative-transfer table (`tab:nt_merged`,
L669–702). The one QUIC sentence about the head is negative ("on the short
CESNET-QUIC22 horizon it does not yet pay", L1298–1299). So contributions 3 and 4 of
the four listed at L288–310 — the ones the title's "Per-Class Monitoring Succeeds"
rests on — are single-network, single-year results, while the abstract states them
unscoped ("cutting the false-alarm rate to 2.8%...", "under 0.01% of a full
retrain's labeling budget per degradation event").

**FIX:** Run the cheap subset of the monitor on QUIC W44→45–47: the mirror
correlation and the viral-spike injection reuse existing inference `.npz` outputs
(`results/inference/quic_w44_*`) and need no new training. 3 forward weeks is thin
for AUROC, but even a "residual tracks hidden F1 on QUIC, ρ = X" sentence converts
the monitor from single-dataset to two-dataset. If not run, scope the abstract and
conclusion claims explicitly to TLS-Year22.

### 2. [HIGH] "Not specific to a single trace" (L282–286) rests on correlated or unverifiable evidence

The three corroborating corpora are: (a) a second source week of the *same* dataset;
(b) CESNET-QUIC22 — same organization, same national backbone, same ipfixprobe
exporter, same adaptive-sampling collection stack as the primary dataset; and (c) a
proprietary dataset that is entirely unverifiable: its table column ("Closed-world
(anon.)") carries no class count, duration, window count, protocol, or network type
anywhere in the paper; its teleportation evidence is one clause ("about a fifth of
classes show recall cliffs", L664–665) and a t-SNE figure that is *commented out*
pending disclosure (L1485–1500). The only evidence independent of CESNET's
collection infrastructure is the one a reviewer cannot see. This matters doubly
because the paper's own Modality-1 shows that CESNET's shared collection stack
injects feature shifts (finding 3).

**FIX:** (i) Disclose minimal anonymized metadata for the proprietary set (N
classes, N windows, span, closed-world protocol mix) in the table caption — this
does not deanonymize. (ii) Resolve the t-SNE disclosure before submission or delete
the intro claim that teleportation "reproduces" there. (iii) Add one honest sentence
that TLS-Year22 and QUIC22 share a collection pipeline, so cross-dataset agreement
between them does not rule out collection-side common causes.

### 3. [HIGH] Vendor-vs-collection attribution of the teleportations is open, but Sec. III states "vendor-driven" as fact

L461–463 asserts Modality 2 is "genuine, vendor-driven, per-class step changes",
yet the case study (L568–575) concedes both flagship teleportations (eset-edtd,
docker-registry) have **no documented external cause**. The only *causally
explained* discrete event in the dataset is an infrastructure change (the wk10
exporter upgrade), and the eset-edtd cliff signature — reduced server-to-client
bytes (BYTES_REV 5578→3551, App. A) — is qualitatively the kind of change an
exporter/collection modification also produces. An unlogged collection change
affecting one service's route would masquerade as a per-class teleportation.
Computation (C1) partially defends the paper: no sampling/volume step coincides
with any cliff week — this should be *reported*, since it is the artifact check a
skeptical reviewer will ask for. But count stability cannot exclude collection-side
feature steps.

**FIX:** (i) Soften L461–463 to match the case study's honesty ("consistent with
vendor-driven change"). (ii) Add the C1 check as a sentence/footnote (per-week
saved-count proportions from the dataset's own stats show no step at any cliff
week). (iii) One further cheap check with on-disk data: `DST_ASN` and `TLS_JA3`
stability for eset-edtd/docker-registry across their cliffs — endpoint/fingerprint
stability across the jump is strong evidence against a routing/collection cause and
strengthens the paper.

### 4. [MEDIUM] "Abrupt" is claimed beyond the demonstrated resolution — but a one-day check *supports* the paper and is missing from it

Everything in the paper is weekly-aggregated; the text hedges once ("abrupt at the
dataset's weekly resolution", L254–255) while the abstract ("abrupt, per-class
jumps") and title do not. A staged vendor rollout ramping over 1–2 weeks would be
indistinguishable from a step at weekly resolution — and the paper's own proposed
mechanism (monthly browser releases, staged rollouts, L580–591) predicts exactly
such ramps. Computation (C2) shows the flagship cliff is in fact abrupt at *day*
resolution (median BYTES_REV 4919→2811 across midnight 2022-04-28/29), which
directly refutes the "weekly aggregation manufactures discreteness" objection for
this class — but also reveals a secondary shift ~May 10 (2705→3913) that the weekly
"single teleport, then holds" narrative smooths away.

**FIX:** Add the day-level transition to Sec. III-C (one sentence + optionally one
small figure): it upgrades "abrupt at weekly resolution" to "completes within one
day", closing the granularity hole. Acknowledge the multi-step fine structure
(discrete ≠ single-jump) rather than letting a reviewer find it.

### 5. [MEDIUM] The QUIC "globality" reading is circular; QUIC currently supports only the TTA-harm claim

L643–647 explains DANN's QUIC gain (+0.053) as "global alignment helps a genuinely
global shift, exactly as the discrete-drift account predicts" — but no independent
evidence that QUIC's 3-week drift *is* global is given (no label/feature
decomposition, no per-class cliff analysis on QUIC anywhere). The DANN gain is the
only evidence of globality, and globality is the only explanation of the gain. On
Week-1 TLS the same inference is anchored by the documented wk10 event; on QUIC it
is free-floating. Meanwhile QUIC contributes nothing *for* discreteness, the
monitor, or the repair (finding 1), and the head result on QUIC is explicitly
negative. Net: QUIC is evidence that TENT/CoTTA harm replicates on a second
protocol — nothing more.

**FIX:** Run the existing decomposition script and per-class recall-cliff grid on
QUIC W44→45–47 (inference outputs already on disk). If the shift decomposes as
predominantly global feature shift, the DANN sentence becomes evidence; if not,
weaken to "consistent with a more global shift, though we did not verify its
structure". Either way, drop "exactly as the discrete-drift account predicts" for
QUIC specifically.

### 6. [MEDIUM] The ECH argument cuts both ways: our method also consumes SNI-derived labels, and the paper never says where post-ECH labels come from

Table `tab:labelcost` footnote d (L1270–1271) uses ECH to penalize retraining
("erodes the server-name side-channel that supplies such labels"), but ours spends
2.5k–26k labels/yr from the *same* eroding source, and the "label-free" monitor
itself requires a labeled reference week (the per-class entropy table
h_ref(c), L800–809, and BBSE's confusion matrix both need labeled reference data) —
which post-ECH is exactly as hard to obtain per label. The ~3-orders-of-magnitude
count asymmetry (25k vs 17–99M) genuinely survives — ECH raises the *per-label*
price for everyone, so the ratio is preserved and the argument is salvageable — but
as written it reads as if ECH hurts only the competitor. Two aggravating details:
(i) L1144–1147 ("under ECH ... the model leans harder on exactly the per-class
signatures that teleport, the breaks keep arriving") is uncited speculation; (ii)
the paper itself concedes ECH postdates the data (L592–594), so all ECH-era claims
are extrapolation from a pre-ECH year. The dataset's own ground truth is SNI-derived,
which a reviewer can note undermines the deployment story of *every* label-consuming
step, including our reference-week calibration and K-shot repair.

**FIX:** One honest paragraph in Sec. VII: ECH raises per-label cost uniformly; our
advantage is label *count*, not label independence; sketch realistic post-ECH label
sources for the K-shot budget (active probing / endpoint agents / the residual
non-ECH fraction), and soften L1144–1147 to a conjecture or cite something.

### 7. [MEDIUM] n = 1 year, n = 1 global event: several sentences claim "the" nature of drift from a single year

The characterization of drift comes from one calendar year (2022), one country, one
academic backbone, a curated closed world of 180 hand-picked services. The positive
branch of contribution 2 — "a global correction helps only when the drift is itself
global" (abstract, L190) — rests on **one** global event (the wk10 sensor step) plus
the unverified QUIC case (finding 5). Overreaching sentences: abstract "We show it
is neither slow nor global"; L190 "the smooth year-long decay ... is the
accumulation of abrupt, per-class jumps" (true of this dataset-year); conclusion
L1308–1310 "the smooth accuracy decay of an encrypted-traffic classifier is an
illusion" (generic subject, no scope). A commercial/mobile network with app churn,
or a year containing a TLS-library ecosystem migration (or ECH rollout itself),
could plausibly show synchronized, genuinely global drift.

**FIX:** Scope the load-bearing generics ("on the year-long backbone traces we
study, drift is discrete and per-class"), and state the n=1-global-event caveat in
one sentence where the DANN-helps-global claim is made. This costs nothing — the
per-class monitoring contribution does not require drift to be discrete everywhere,
only that it *can* be, which one dataset proves.

### 8. [MEDIUM] The monitor/head mechanism carries unstated deployment assumptions that break outside this setting

(i) **Closed world**: the residual sums "over the classes present in the reference
week" (L809–810). A *novel* application arriving mid-year produces exactly the
signature the detector treats as a feature break (diffuse high-entropy softmax,
BBSE mass misattribution) — in open-world deployment, new-app arrival is a
structural false-alarm mode the paper never tests, despite adopting the open-set
*lens* (Sec. II-D distinguishes the two cases in prose only). (ii) **Reference-week
availability**: a labeled, healthy, all-classes-present reference week must exist
(179/180 classes in wk16); deployments without a curated labeled week cannot
calibrate h_ref or the BBSE confusion matrix. (iii) **Estimator fragility at scale**:
the 180-class confusion matrix must be (pseudo-)invertible; soft-BBSE is already
singular at 180 classes and SLD-EM/MLLS+BCTS are reported "unstable at 180 classes"
(L939–940) — at 1000+ classes (realistic catalogs) the plain-BBSE inversion is
untested. (iv) **Per-window sample mass**: 8k-flow windows over 180 classes average
~44 flows/class; tail-class flags rest on tiny counts (the paper already needs a
latching flag rule because the deepest breaks yield an *undefined* residual,
L1286–1290). (v) The weekly-refit head additionally assumes a stable class
inventory and an accumulating label bank keyed to fixed class IDs.

**FIX:** Add an explicit "deployment assumptions" paragraph (closed world, labeled
reference week, invertible confusion, window size vs. class count). Cheap experiment
that would materially strengthen the paper: hold one class out of training, inject
its flows at test time, and report the residual/flag behavior — quantifying the
novel-class false-alarm mode and honestly delimiting the open-set boundary.

---

## Summary judgment

The discrete-drift observation is better defended than it looks (checks C1 and C2
both came out in the paper's favor and should be *added* to it), but the paper's
generalization surface is inverted relative to its evidence: the monitor and repair
— the headline contributions — are single-dataset, while the multi-dataset evidence
covers only the negative-transfer side, and two of the three corroborating corpora
share one collection pipeline while the third is unverifiable. The highest-leverage
fixes are cheap: QUIC monitor mirror + decomposition from existing inference
outputs, proprietary-dataset metadata disclosure, the day-level abruptness
sentence, and scoping the generic claims.
