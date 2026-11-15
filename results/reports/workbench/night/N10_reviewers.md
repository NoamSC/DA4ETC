# N10: simulated IMC '27 reviews and a validation plan (night run, 15 Nov)

Read: abstract (paper/main.tex), Secs 1-5 (paper/sections/{B,C,03,04,05}*.tex), drafts 06-11, figures in figs/anatomy/paper/,
docs/NUMBERS.md, and results/anatomy/paper/p17_alt_causes.json (exploratory, TLS only; QUIC part not written yet). No experiments were run.
Each cost below is an estimate based on similar jobs in NUMBERS (for example, QUIC with 8 UDA methods took 22.5 GPU-h, the TLS DANN lambda-0 run is about 70 GPU-h,
and the D-schedules took 9 GPU-h).

---------------------------------------------------------------------------------------------------------------------------------

## Reviewer A: measurement expert (score: weak accept → borderline)

**Summary.** The paper follows a static mm-CESNET-v2 model over a year of CESNET-TLS-Year22 and about 8 months of CESNET-QUICEXT-25. It
reports that per-application F1 falls in single steps (56% / 85% of degraded apps) at different weeks, and that together these steps
look like a gradual decline. It attributes the lost F1 to cause classes using TLS fingerprint and destination ASN. It dates a
Google QUIC server-flight change to one hour on 17 Feb 2025, and it presents per-application case studies. A DA comparison and a
lab-label maintenance method (MEDIC) complete the paper.

**Strengths.**
- The data is real, labeled per application and covers a year. Using two protocols collected two years apart is a strong design.
- The 17 Feb 2025 analysis is model-free and exemplary. It dates the change to the hour, includes controls (resumed handshakes,
  Cloudflare, client bytes, and the MAWI regional check), and the within-app hostname split for google-ads amounts to a natural experiment.
- The authors handle measurement artifacts carefully (week-10 exporter, 22 June histogram export) instead of hiding them.
- The paper reports controls throughout: a shuffled-week null, a cluster bootstrap, a cutoff sweep, FS-Net, and a second training week.

**Weaknesses.**
1. **The cause taxonomy works against the paper's own narrative.** Sec. 5's header says "Most Steps Occur Without a Client or Server
   Change". The two showcase cases contradict it: docker-registry's *server* first reply shrinks from 1,450 to 100 B, and Google's
   *server* certificate flight shrinks. "Same clients and servers" is a residual class (same JA3 and same ASN). It is not evidence that
   the application changed. The exploratory p17 split of this class (TLS, 25 apps) places 11 apps in "server-shape change",
   6 in "new /24 prefix inside the same ASN", and only 2 in client-shape change. Server-shape inputs fire in 50% of step apps,
   against 15-17% in the placebos.
2. **The headline share depends on the attribution rule.** The A2 classes are winner-take-all (a factor needs at least 0.6 of the loss).
   Under p17's continuous split of each app's loss, the precision (collateral) part is the largest at 40%. Same-key "within"
   recall loss follows at 29%, with client 9%, prefix 9.5% and endpoint 6%. So "the largest share falls on unchanged clients and servers"
   (Sec. 5, Conclusion) holds under one rule and not under another.
3. **"Most" is not supported at the 95% level on TLS.** The TLS step share without the artifact is 56% with a cluster CI of [39, 67]. The QUIC
   CI is [47, 96], and that dataset has one event holding 18 of 28 steps.
4. **The null is weak.** Shuffling weeks removes all temporal structure, so any smooth decline "beats" it. Notes in A1 give the more relevant null:
   a ramp with permuted residuals produces false steps 14.5% (TLS) and 8.6% (QUIC) of the time under the BIC-only rule. The paper does not report this. Weekly F1 from as
   few as 30 true flows is noisy, and "degraded" uses the *minimum* week, which is noise-sensitive.
5. **The vantage is a single research-and-education network** (CESNET, described as a "national backbone"). Its user base is academic, with
   Czech-specific apps and a semester calendar. The TLS step map is densest in late June to July, at the start of the summer break. A change in the
   user population, such as students leaving and different devices or OS versions appearing, could produce steps. Only the case studies check
   for this, using clients seen in both windows.
6. **Undocumented collection changes.** The 13 May export change is inside the TLS window, and MAWI shows routing steps. A
   peering or link change moves an app's traffic to a different path, and the model sees that as a "jump". Apart from 22 June, the paper does not scan
   each step week for collection signatures.
7. **No external confirmation of any cause** (Sec. 8 says so). For IMC, one externally confirmed case would carry a lot of weight.

**Questions.**
- How many steps revert, and does F1 return within the year? The intro says jumps are "non-reverting... and stays there", but docker-registry
  climbs back toward 0.15. This is untested.
- Do the steps hold on flows from client IPs present both before and after (a fixed client panel)?
- Can the authors run the A2 rules with a continuous attribution and report it next to the classes?

**Decisive concerns.** (W1/W2) The cause claims and the section header disagree with the case studies, and the headline share
depends on the rule. (W5/W6) Population or collection changes are not ruled out at scale.

## Reviewer B: ML-for-networking expert (score: weak reject → borderline)

**Summary.** The paper argues that ETC decay consists of per-app jumps, that unsupervised DA does not follow them, and that weekly
supervised retraining on lab recordings (MEDIC) closes up to 88% of the gap to weekly retraining with every flow labeled.

**Strengths.**
- The paper evaluates 8 UDA/TTA methods over a full year on two datasets, and it uses a strict validity rule (matched controls, no target labels for
  checkpoints). That rule is rarer in this literature than it should be.
- The paper scores every model on the same fixed rows. It reports seeds, and it is honest about the TLS methods it could not match (UniAlign and DANN from
  scratch, Proteus).
- The paper corrects the application mix and puts BBSE against the training-week prior on held-out rows.

**Weaknesses.**
1. **MEDIC is supervised retraining with fresh in-distribution labels.** The "lab" is emulated from the test network's own users. The recordings
   are sessions of real client IPs, and the same clients' flows are scored the following week. That 88% recovery is much more than
   unsupervised methods achieve is expected and not a finding. The contribution claim "the first method that keeps an ETC
   model accurate without SNI labels" (Intro, contribution 3) is contradicted by the emulation, whose labels *are* SNI labels.
2. **Evaluation overlaps the recording clients.** The same SRC_IP sessions appear in the week-(t-1) recordings and the week-t eval rows.
   The realism checks (frozen lab device, other network) bound part of this, but the paper never reports a client-disjoint evaluation.
3. **The static baseline is trained on one week.** In practice, models are trained on months. A narrow source week may make the jumps larger
   and more frequent, and a multi-week source may smooth them. The anatomy is never tested with a multi-week training window.
4. **The DA comparison is incomplete for an ML audience.**
   (a) TLS DANN has no lambda-0 control (Sec. 6 says so).
   (b) The method set lacks class-conditional or source-free DA (SHOT, CDAN), output-only TTA (LAME), and robust TTA (SAR,
   EATA, RoTTA). LAME and SAR are designed not to harm unchanged classes, which is exactly the failure Sec. 6 reports.
   (c) There is no oracle-tuned upper bound, with hyperparameters chosen on target labels, to show that even the best-case DA fails.
5. **Mechanism overclaim.** "These methods assume a smooth drift shared by all applications" (Intro) is asserted and never tested. The paper
   *has* the contrast that would test it: on the week-10 exporter change, a synchronous change affecting every app, DANN's alignment gives
   +0.058 (A5d, week-1 model). Yet this sits in a footnote-like clause of S6-3.
6. **The QUIC anchors are circular.** QUIC's "all flows labeled" line (0.847) is MEDIC's own fine-tune at K=max (R4). QUIC weekly
   retraining on all training flows scores below it (0.654 raw / 0.770 with prior). This points to training-recipe problems: the QUIC source
   was under-trained twice, and from-scratch training runs at lr 1e-3 with GeM exponent NaNs.
7. **MEDIC's definition does not match its own results.** S7-3 says "from scratch" on both datasets, but at about 900 labels a week from-scratch training is barely above
   static (0.645 vs 0.625), and fine-tuning wins below about 20k labels. The 88% uses about 196k labels a week (4 sessions × 180 apps, about 1,100
   flows per app per week), and the bank accumulates about 5M recorded flows by the scored quarter. Fig. 7's "a few flows each" is wrong
   for the headline configuration.

**Questions.**
- What is the macro-F1 when eval flows from clients used in any recording are excluded?
- How do lab labels per week translate to lab effort (app-sessions per week, device-hours)?
- What is the cumulative label count behind the 88%?

**Decisive concerns.** (W1/W2) The headline is retraining on test-distribution labels with client overlap. (W3) The
static baseline is a single-week model. (W4) The DA comparison is incomplete for the claim "DA brings little or no benefit".

## Reviewer C: skeptical security reviewer (score: weak reject)

**Summary.** The paper argues that ECH removes SNI labels, that ETC models decay through per-app jumps, and that operators should record apps in a lab to
keep the models accurate.

**Strengths.**
- The paper identifies concrete, low-dimensional causes of decay (one partial-datagram size for Google), which says something about what ETC
  models actually learn.
- It is careful about measurement artifacts and adds a regional check through MAWI.

**Weaknesses.**
1. **No ethics discussion and a dual-use framing.** The paper treats ECH, a privacy mechanism, as an obstacle, and MEDIC as a way to keep
   classifying apps after ECH. IMC requires an ethics appendix, and reviewers will want the authors' stance spelled out: what MEDIC enables, why
   it does not reduce ECH's guarantees beyond existing ETC, and how the data was handled (public, anonymized).
2. **The premise that no oracle exists after ECH is overstated.** Operators can weakly label flows from destination IP or prefix maps, from DNS (when not DoH), from
   endpoint agents, or from the non-ECH share of traffic. The paper never tests a cheap IP/prefix→app labeling baseline. That baseline would be the
   first thing an operator tries, and its failure on server-move steps would *support* the paper.
3. **The model may be a server-configuration fingerprinter.** On QUIC Google traffic, the model separates apps largely by
   `flight length mod 1200`, the size of the last partial datagram of the certificate chain (A3c). Recall drops when that value moves by 144 B.
   The "anatomy of app decay" may then be an anatomy of server-configuration churn seen through shortcut features of this
   architecture. The FS-Net check is TLS only and still uses packet sizes. A model on different feature groups (flow statistics only,
   or IPT only) is never checked.
4. **Brittleness is not quantified.** If a 144-B change removes 79-90% of the lost recall when undone, trivial padding (TLS record
   padding, QUIC PADDING frames, ECH's own padding) would break the model on purpose. The paper should report this because it bears on what
   "decay" means.
5. **Label validity.** SNI-derived labels are the ground truth. A hostname re-purposed or moved behind a shared CDN front changes what an
   "app" is. The paper does not separate a change in the label's meaning from a change in traffic. (The p17 "hostname" factor covers new SNIs, not
   semantic changes of an existing one.)

**Questions.**
- How does recall change under random padding of server packets by 16, 64 and 144 B on the source week?
- How accurate are destination-prefix labels in later weeks, and how well does a model maintained with them perform?

**Decisive concerns.** (W1) There is no ethics treatment of a method aimed at classification under ECH. (W2) A simple
label-free alternative is missing. (W3) The findings may be specific to the model's shortcut features.

---------------------------------------------------------------------------------------------------------------------------------

## Synthesis (priority order within each block; V = value, C = cost)

### (a) Under-supported claims → concrete validation

| # | Claim (location) | Experiment / analysis | Data, model, script to adapt | Cost | Confirms if / refutes if | V |
|---|---|---|---|---|---|---|
| a1 | "Most steps occur without a client or server change"; "largest share... same clients and servers" (Sec. 5 H1, S10-1, abstract, Intro contribution 1) | Rename the class "same client fingerprint and server network" and report what moves *within* it with p17. TLS: server shape 11 apps, /24 prefix 6, client shape 2; server-shape AUC fires 50% vs 15-17% placebo; within-app SNI control, server-shifted SNIs lose ≥0.10 more recall in 37.5% vs 7-10% placebo. Also report the continuous split: precision 40%, within 29%. Finish the QUIC half of p17. | TLS done: results/anatomy/paper/p17_alt_causes.json. QUIC: `p17_alt_causes.py --build quic` then `--analyze` | 0 for TLS; about 5 CPU-h for QUIC | Confirms "server-side changes behind unchanged identifiers" if QUIC repeats the TLS pattern. If the within class is mostly "no input shift", the server-side reading weakens. | **high** |
| a2 | Steps are app changes, not population churn (Sec. 4, 5) | **Fixed-client panel.** For each TLS step app, recompute weekly F1 on flows from SRC_IPs seen both in the 3 weeks before and after the step. Rerun the step rule. Report the step share on panel flows and its correlation with the summer and semester weeks. | TLS stored predictions (cesnet_mm_repro_w16) + SRC_IP from test.parquet; adapt `p1_side_by_side.py` / `anat_common` with a row filter (A2 windows already in the p17 cache) | about 3-6 CPU-h, cpu-killable | Confirms if the panel step share is about 56% and the panel F1 drops the same. Refutes if panel apps hold their F1, meaning the steps come from the client mix. | **high** |
| a3 | Steps are not undocumented collection changes (App. A) | **Label-free collection scan per step week.** Extend the a4/a11 scans (PPI_LEN=30 share, histogram exact-match share, bytes per packet, flows per ASN, IPv6 share) to all 53 TLS weeks. Flag weeks with a global break. Count the steps that fall in flagged weeks (13 May = week 19 is already a candidate). | `a4_week25_cluster.py`, `a11_link_artifact.py` (aggregates exist for weeks 1-52) | about 2-4 CPU-h | Confirms if no other week shows a global signature and steps outside 22 June hold. Refutes if steps cluster on flagged weeks. | high |
| a4 | "Each application's features... move to a new region... and stay there" (Intro P2) | (i) **Reversion rate.** Share of step apps whose F1 returns within 0.05 of the pre-step level by year end (weekly series already in p1). (ii) **Embedding displacement.** Per app and week, the centroid distance in the penultimate layer to the source centroid, as a ratio of the nearest other-class distance. Report whether it steps with F1. | p1 / p4 JSON; embedding dumps used by lab_labels (dense 10% pool) | (i) minutes; (ii) about 1-2 CPU-h | Confirms if the reversion rate is low and the displacement steps. Otherwise drop "stays there" and "new region". | medium |
| a5 | Causal role of the server change in docker-registry, firefox-settings and the other same-key steps (Sec. 5 cases) | **Generalize the p18 donor-swap.** For every TLS step app in the same-key class, replace one input group at a time (server sizes, client sizes, directions, IPT, flow stats) in post flows with matched pre flows (same SNI + JA3), and measure recall restored. This gives attribution at scale, not one case. In fig_cases, docker's two "profiles" almost never coexist (W27 only, n=36), so the split is confounded with time. The swap is the clean test. | `p18_google_input.py` (structure), p17 TLS cache (keys, windows) | about 6 CPU-h extraction + about 2 GPU-h inference | Confirms if server-size swaps restore most recall in most apps. If client groups dominate, revise the server-side framing. | **high** |
| a6 | Jumps are not an artifact of a single-week source (Sec. 4) | **Multi-week source.** Train mm-CESNET-v2 on TLS weeks 13-16 pooled, after the week-10 change, and QUIC on 2024-W38..W41. Run p1 (step share, shuffled null, cluster CI) and p11 (decomposition). | `b1_train_source.py` (QUIC), the TLS training recipe of cesnet_mm_repro_w16; `p9_robustness.py` panel | about 10-15 GPU-h train + about 4 GPU-h inference, killable | Confirms if the step share stays at 50% or more. If steps fall well below 50%, the anatomy is a property of narrow training. | **high** |
| a7 | Steps beat ramps (Sec. 3, 4) | Report the **ramp null** in the paper rule (fitted ramp + block-permuted residuals, AR(1)) and a **heteroscedastic fit** (weights from the binomial variance of weekly F1 given Ntrue). Add an alternative of two steps or piecewise-linear. | `e4_step_vs_ramp_sweep.py`, `anat_common` | about 1 CPU-h | Confirms if the false-step rate under the ramp null is well below 56%. | high |
| a8 | DA fails *because* drift is per-app (Intro P3, S6-5) | Promote the week-10 contrast: on the week-1 model, DANN's alignment helps on the synchronous exporter change (+0.058) but not after it. Optionally run AdaBN, TENT and DANN with a fixed source on a 6-week window around week 10 vs a 6-week window around a dense asynchronous step period. | results in A5d; `b6_dann_quic.py`-style for TLS week 1 | 0 (text) / about 6 GPU-h (window runs) | Confirms if the methods gain on the global change and not on asynchronous steps. | medium |
| a9 | The ECH premise that no oracle exists after ECH (Background P4, S7-1, S9-4) | Quantify **destination-prefix labeling**: train-week /24 (TLS) or DST_IP_SUBNET (QUIC) → app map for unambiguous prefixes. Measure coverage and precision in later weeks against SNI labels. See b1 for maintenance with these labels. | p17 caches (prefix keys), TLS/QUIC test parquet | about 2 CPU-h | If prefix labels decay at server moves and shared CDNs (expected), the premise is supported with data. If they stay accurate, the case for MEDIC weakens. | **high** |
| a10 | "Close to the upper bound we report" (QUIC, S7-6) | Replace the circular QUIC bound with **weekly retraining under MEDIC's own recipe** on all pool flows (the same recipe as K=max but week-t labels). Explain why weekly retraining on all training flows (0.654) underperforms. | `b1_anchor.py`, `b1_repair.py` | about 4-6 GPU-h | Gives a non-circular anchor. | medium |

### (b) Missing comparisons and baselines

| # | Missing | Why reviewers ask | How (repo) | Cost | V |
|---|---|---|---|---|---|
| b1 | **Client-disjoint MEDIC evaluation** (eval rows whose SRC_IP or session never appears in any recording), TLS | The emulated lab clients are the scored users, which is the main optimism | Filter the eval rows in `lab_labels_nettrain.py` / `medic_target.py` scoring by recorded SRC_IPs (stored with the sessions); rescore the existing checkpoints | about 1-3 GPU-h (rescoring only) | **high** |
| b2 | **IP/prefix weak-label maintenance** as a label-free baseline (follows a9) | It is the operator's obvious alternative after ECH | Label pool flows by the prefix map; run MEDIC's pipeline with these labels (`medic_target.py` label source, `b1_repair.py --refit`) | about 5 GPU-h + 2 CPU-h | **high** |
| b3 | **SHOT** (source-free) and **LAME** (output-only, cannot hurt the features), plus **SAR** or **EATA** (robust TTA), on QUIC | LAME and SAR target the "harms unchanged classes" failure that Sec. 6 reports | `b5_tta_quic.py` / `b7_uda_quic.py` (same rows, source_final, controls = static) | about 3 GPU-h each, so about 10 GPU-h | medium |
| b4 | **Oracle-tuned DA upper bound**: AdaBN momentum, TENT and DANN lr/lambda chosen on target labels (QUIC) | Shows that even best-case DA does not follow the jumps | Sweep grid in `b5_tta_quic.py` / `b6_dann_quic.py` | about 8-12 GPU-h | medium |
| b5 | **TLS DANN lambda-0 control** (week 16) | It is the only unmatched gain above static | `b6`-style for TLS (A5d estimate) | about 70 GPU-h | low (the gain is +0.02; state the flag instead) |
| b6 | **Anatomy with a second model family on QUIC**, and a model on other features (for example a gradient-boosted tree on flow statistics plus the first 30 packet sizes, *anatomy only*, no UDA) | Answers C-W3, that the steps might reflect shortcut features. The user rejected XGBoost *for UDA*. For anatomy it needs no UDA. | Train on the source week, infer weekly, `p1_side_by_side.py` | about 6-10 CPU-h (tree) or about 10 GPU-h (FS-Net on QUIC) | high |
| b7 | **Padding robustness** of the static model (server packet sizes +16/64/144 B, random) on the source-week test | Ties decay to brittleness and evasion, which is what reviewer C asks | p18 intervention code with synthetic donors | about 1 GPU-h | medium |
| b8 | **Detector baselines**: energy score, per-class KS on inputs (MFWDD-style), CADE / Transcend-style conformal | The confidence drop is MSP, the weakest OOD baseline | `scripts/analysis/ood_baseline_detector.py`, `osr_methods.py`; evaluate as `p16_detector.py` ops | about 3 CPU-h | low-medium |
| b9 | **Lab cost model**: labels per week → app-sessions per week, device-hours, cumulative bank size behind 88% | Without it, readers cannot judge "MEDIC is practical" | From R1 session counts (sessions per app × 180; flows per session) | minutes | **high** |

### (c) Presentation problems

| # | Location | Problem | Fix | V / C |
|---|---|---|---|---|
| c1 | Fig. 1 `fig_jumps.png` (QUIC panel) + caption | **openx is not a step app on source_final** (A7b: drop 0.089, BIC step 0.049). The figure shows it at 0.87→0.82 while the caption says "Each application loses F1 in a single step". A4's table (openx 0.68→0.37) is from the stale model. | Replace openx with a non-Google QUIC step app from QS2 A1. Rerun `p4_fig_jumps.py`. Update A4. | high / minutes |
| c2 | Sec. 5 header S5.H1, S10-1, Intro contribution 1, abstract "Unexpectedly..." | The "without a client or server change" wording contradicts the server-side case studies (see a1) | Header along the lines of "Most Steps Keep Their Client Fingerprint and Server Network", and say what then changes (server-side inputs) | high / 0 |
| c3 | Intro contribution 3, S7-1, Conclusion | "The first method that keeps an ETC model accurate without SNI labels" is an overclaim: the evaluation emulates the lab from SNI-labeled user flows, and lab-labeled ETC is standard | Position MEDIC as a *measured maintenance protocol and cost curve*, without "first". State "in emulation" in the claim itself. | high / 0 |
| c4 | S7-3 vs Fig. `fig_repair` vs S7-12 | One "MEDIC" is defined as from scratch, but from scratch loses to fine-tuning below about 20k labels a week. 88% needs about 196k labels a week. Fig. `fig_medic` says "a few flows each". | Define MEDIC as budget-dependent (fine-tune small, scratch large) or report the curve as the result. Fix the fig_medic text. | high / 0 |
| c5 | Abstract, Sec. 4 "Most..." | TLS 56% has CI [39, 67]. The QUIC 85% rests on one event. | Write "more than half on average (56%, CI 39-67)" or use counts. On QUIC, give "18 of 28 in one week" next to the share. | medium / 0 |
| c6 | Terminology | "frozen model" (fig_jumps y-axis) vs "static model"; "no update" (figs) vs "static"; "macro-F1" vs "macro-$F_1$"; App. "Estimating the Class Mix" vs "application mix"; "trained on week 16" in figure titles (the internal-shorthand rule); "all labels" (fig_maintenance) vs "every flow labeled" (text); "w/o artifact" (fig_causes) | Use one term each. Redraw the titles with "static model". | medium / about 1 h |
| c7 | `fig_repair` QUIC | The "all flows labeled" line is the orange K=max point (circular), and the TLS "all flows labeled" is a different protocol (same-week, 6.1M) plotted on a lab-labels axis | Label the lines "weekly retraining, every flow labeled (not lab)" and "fine-tune, every pool flow". Or use a10. | medium / minutes |
| c8 | `fig_maintenance` | The TLS reference only covers weeks 41-52 and QUIC has none. DroidEvolver++ is clipped. | Note the clipping in the caption; add the QUIC MEDIC/upper line or remove both | low |
| c9 | Intro P2 | "Most degraded applications that do not share a provider make this jump at least once" has no analysis behind it | Cut the provider clause | medium / 0 |
| c10 | Paper balance | Sec. 7 (MEDIC + detector + realism + ablations) is the longest section of a measurement paper. The detector result rests on one QUIC event (4 firing weeks). | Move the detector and realism to an appendix, or shorten them. Keep the measurement core in Secs. 4-5. | medium / 0 |
| c11 | Related / novelty | Jančička et al. (NOMS'24) and cesnetdrift2025 already report heterogeneous, app-concentrated drift on the same dataset, so the "first per-application anatomy" claim invites a fight | State the delta explicitly (step vs ramp, timing, causes, second protocol) and drop "first" | medium / 0 |
| c12 | Title | main.tex has "Understanding Model Degradation...", while CLAUDE.md's working title is "Apps Don't Drift, They Jump". | Author decision (the registered title can be changed on HotCRP before the deadline) | low / 0 |

### (d) Threats to validity not addressed (or only partly)

| # | Threat | Status in the paper | Proposed handling | V / C |
|---|---|---|---|---|
| d1 | **Ethics / dual use**: maintaining app classification under ECH | Absent. IMC requires an ethics appendix. | Ethics appendix: public anonymized data, no payloads, no user-level inference. Stance: ETC under ECH already exists, and MEDIC adds a measurement of cost, not a new attack. Add a sentence in the Intro. | **high** / 0 |
| d2 | **Population churn** (academic calendar, summer) | Only per-case paired-client checks | a2 (fixed-client panel) | high / low |
| d3 | **Client overlap between recordings and evaluation** | Called "optimistic" in S7-11 and S8-1 but not measured | b1 | high / low |
| d4 | **Undocumented collection or path changes** (13 May export; peering changes) | 22 June and week 10 handled, 13 May mentioned | a3 | high / low |
| d5 | **Shortcut features** (certificate-chain length mod MTU) mean the findings may be model-specific | FS-Net (TLS) only | b6 + b7; one sentence in Limitations | medium-high / medium |
| d6 | **Label semantics** (SNI re-purposed, CDN fronting) | Not discussed | Report the p17 "hostname" factor, and the share of step apps whose dominant SNI set changes. One limitation sentence. | medium / 0-low |
| d7 | **Representativeness**: one R&E network, Czech app set, 50-180 apps | One sentence in S8-2 | Say "research-and-education backbone" rather than "national backbone". Note that ISP and mobile vantages may differ. | medium / 0 |
| d8 | **QUIC training instability** (under-trained source twice; scratch NaNs; lr deviation) | S8-3 and S8-4 | Keep, and also check that the QUIC anatomy is stable across the three QUIC models (it is: 74-85%) | low |
| d9 | **Selection on min-week drop** (noise-driven degraded set) | Cutoff sweep only | Define degraded on a robust drop (for example, the mean of the 3 worst weeks, or a fitted level) as a sensitivity row in tab_robustness | medium / minutes |
| d10 | **Multiple testing and post-hoc rules** (taxonomy thresholds, gate 0.10 added on 3 Nov after seeing data) | A2 pre-registered; the gate is post-hoc | Disclose the gate's date. Report the BIC-only rule next to it (already in A1). | low-medium / 0 |

### Top items by value / cost

1. **a1 + c2**: rename the "same clients and servers" class and report p17's within-class split and its continuous decomposition. This removes the contradiction with the case studies and costs 0 for TLS.
2. **c1**: fig_jumps shows openx, which is not degraded on source_final, under a caption claiming each app steps. Swap the app in minutes.
3. **d1 + c3**: write the ethics appendix and position MEDIC as an emulated protocol and cost curve, not a "first method" (0 cost).
4. **b1**: client-disjoint MEDIC evaluation (about 1-3 GPU-h). This directly measures the emulation's optimism.
5. **a2**: fixed-client-panel anatomy on TLS (about 3-6 CPU-h). This rules out population churn.
6. **a9 + b2**: destination-prefix weak-label baseline (about 2 CPU-h, plus about 5 GPU-h for maintenance). This tests the premise that no oracle exists after ECH.

Next tier: a6 (multi-week source, about 15 GPU-h), a5 (donor-swap attribution at scale, about 2 GPU-h + 6 CPU-h), a3 (collection scan),
a7 (ramp null), b9 (lab cost model), b6 (QUIC second model).

Needs the author's decision: c3/c4 (what MEDIC is and how it is claimed), c12 (title), whether the p17 continuous split
(collateral 40% > within 29%) changes the abstract's cause sentence, and whether to promote the week-10 DANN contrast (a8).
