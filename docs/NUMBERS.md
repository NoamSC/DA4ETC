# NUMBERS — every paper number with its source (single numbers file)

Every number here is copied from a file written by the named script or from the evidence doc named next to it (docs/results/,
docs/audits/); nothing is typed by hand. Edit in place; changes get a dated line in docs/STATUS.md "Log".
Sections: A = anatomy (A0 = abstract check), R = repair case study.

## Protocol (applies to every number unless a row says otherwise)
- Backbone: Multimodal_CESNET, new clip+mask backbone (TLS source model exps/cesnet_mm_repro_w16_nw2). FS-Net = appendix only. Never
  mix numbers from the old backbone.
- TLS (CESNET-TLS-Year22): source week 16 (main), week 1 secondary; week 10 is a sensor artifact; 22 June 2022 (weeks 25-26) is a
  network-wide packet-size shift, numbers given with and without its apps.
- QUIC (CESNET-QUICEXT-25): source 2024-W41; 30 forward weeks; excluded 2024-W22/W23 (ramp-up), 2024-W44, 2024-W50, 2025-W11
  (outages); 27-28 Mar 2025 flagged (0 changepoints there); 17 Feb 2025 (2025-W08) cluster given with and without.
- Step vs ramp (scripts/analysis/e4_step_vs_ramp_sweep.py via anat_common): drop = F1 at the source week minus min over present forward
  weeks (Ntrue >= 30); degraded = drop > 0.15; step (piecewise constant, k=3) vs OLS ramp (k=2) by BIC; width from a 4-parameter
  logistic (not used for the decision).
- FQ = macro-F1 over all apps on the final-quarter weeks (TLS 41-52; QUIC last 12 used weeks) on the eval rows. TLS anchors on the
  eval rows: static 0.6246, corrected weekly retrain 0.9161; gap closed = (x - static) / (retrain - static). QUIC: absolute macro-F1
  and gain over static (its large-K repairs beat both anchors).
- Labels: chosen by TRUE app only (lab session = client x DST_ASN x day, widened day -> week -> no client limit), from the dense pool,
  recorded in week t-1 for week t, accumulated. One head per comparison, named in every table. Headline prior: frozen week-16 (BBSE =
  sensitivity).

# Part A — anatomy
Every number below is quoted from a file written by the named script; nothing is typed by hand.
Backbone: Multimodal_CESNET (main). TLS = CESNET-TLS-Year22, week-16 source, weeks 17-52, 180 apps.
QUIC = CESNET-QUICEXT-25, source 2024-W41, 30 forward weeks (2024-W42..2025-W22; excluded 2024-W22/W23
ramp-up, 2024-W44/W50 and 2025-W11 outages), 50 apps. Degraded = drop > 0.15 (drop = F1 at the source week
minus the min over present forward weeks, Ntrue >= 30). Step vs ramp by BIC (step k=3, ramp k=2).
Tables/figures: figs/anatomy/paper/. Last updated 2026-11-02.

## A0. Abstract numbers, checked against the raw outputs (2026-11-02; user's abstract of 2026-11-02)

| abstract claim | value in the outputs | source | verdict |
|---|---|---|---|
| steps carry 76% of lost F1 (TLS) | 0.7625 [0.691, 0.835] (100 of 137 degraded apps step) | p1_side_by_side.json `TLS` | OK |
| steps carry 89% of lost F1 (QUIC) | 0.8916 [0.741, 1.000] (21 of 23); 0.882-0.892 over THR 0.10-0.20, 0.858 at 0.25 | p1_side_by_side.json `QUIC`; b1_quic_anatomy.json sweep | OK |
| 12 of 15 co-timed QUIC jumps are Google services, handshake shrank on 17 Feb 2025 | 12 of the 15 W08 jumpers are on AS15169 (Google); their full-handshake server flight shrank by 464-1,337 B in 11; the 12th (google-usercontent) sits at the 8,400 B ceiling of the 10-packet window, so its change is not measurable there. Of the 12, 9 are "same client and endpoint" and 3 collateral (firebase-crashlytics, google-gstatic, google-www: their own flights shrank too, but their loss is precision-driven) | p3_feb17.json; p2_taxonomy.json | OK. Precise form: "12 of the 15 are Google services, served by front ends whose full-handshake reply shrank on 17 Feb 2025" |
| up to 84% of the gap at ~100k labels/week | retrain from scratch, frozen prior, K=1000 S=1 (94,314 labels/wk): 0.8692 (seeds 0.8680 / 0.8712 / 0.8684) -> 83.9% vs exact anchors 0.6246 / 0.91612 | points_net/scratch__all_equal_K1000_S1_..._s{0,1,2}.json; corrected_anchor.json | OK ("84%"). Fine-tune at the same budget 0.8572 (79.8%). BBSE version 85%; ~200k/wk 88% (8-epoch fine-tune there) |
| about half the gap at ~900 labels/week | refit 0.7703 (49.99%), fine-tune 0.7824 (54.1%) | points_dense_gpu / points_net K=5 S=1 | OK |

QUIC step share with and without the 17 Feb cluster (requested 2026-11-02): with it 89% [74, 100] (21 of 23 degraded apps step);
without the 15 W08 apps 73% [36, 100] (6 of the remaining 8 degraded apps step; small n, quote as counts).

TLS same-ASN co-jump (requested 2026-11-02): step apps whose dominant DST_ASN (>= 50% of their flows, weeks 16-20; 96 of 100 step
apps) is shared jump in the same week 1.9x as often as chance (co-jump rate 0.102 vs permutation null 0.055; p = 0.004) and 2.6x
without the 22 June apps (0.122 vs 0.046; p = 0.0003). Within +-1 week: 1.6x (p = 0.002) and 2.0x (p = 0.0004). Test: one-sided
permutation test, changepoint weeks permuted across the step apps with ASN labels fixed, 10,000 permutations; p = share of
permutations with a same-ASN co-jump rate >= observed. 285 same-ASN pairs (164 without weeks 25-26).
Source: scripts/anatomy/a10_tls_asn_cojump.py -> results/anatomy/a10_tls_asn_cojump.{json,md}. Caveat: ASN is a coarse proxy
(large clouds host unrelated tenants).

## A1. TLS vs QUIC side by side (STEP 2.1)
Script: `scripts/anatomy/p1_side_by_side.py` (job 1115174, 1000 permutations) -> `results/anatomy/paper/p1_side_by_side.json`,
`figs/anatomy/paper/tab_side_by_side.{md,tex}`.

| | TLS 2022 | TLS w/o 22 Jun (wk 25-26) | QUIC 2024-25 | QUIC w/o 17 Feb (2025-W08) |
|---|---|---|---|---|
| apps eligible / degraded | 174 / 137 | 150 / 113 | 50 / 23 | 35 / 8 |
| step apps | 100 | 76 | 21 | 6 |
| step fraction [95% CI] | 73% [66, 80] | 67% [58, 75] | 91% [78, 100] | 75% [38, 100] |
| share of lost F1 in steps [95% CI] | 76% [69, 84] | 71% [62, 79] | 89% [74, 100] | 73% [36, 100] |
| median 10-90% width, step apps (weeks) | 1.7 | 1.6 | 0.12 | 0.10 |
| median width, all degraded apps (weeks; bimodal) | 4.1 | 5.6 | 0.12 | 0.85 |
| shuffled-week control: step fraction (p95; p) | 29% (35%; p 0.001) | 29% (35%; p 0.001) | 31% (48%; p 0.001) | 30% (62%; p 0.012) |
| step fraction across THR 0.10-0.25 | 73-74% | 67-68% | 85-91% | 67-80% |
| distinct jump weeks / largest one-week share | 27 / 13% (2022-W26) | 25 / 11% | 6 / 71% (2025-W08, 15 apps) | 5 / 33% |
| total lost F1 (sum of drops, degraded apps) | 68.9 | 56.9 | 8.5 | 3.5 |

Notes:
- p = (1 + #perms with step fraction >= observed) / 1001; 0.001 is the floor at 1000 permutations.
- The earlier docs quoted the control from 20 permutations (TLS 0.29, QUIC 0.30); 1000 permutations give 0.287 / 0.306.
- QUIC w/o 17 Feb has only 8 degraded apps: CI [38, 100]. Say "6 of the remaining 8", not a percentage.
- The 'w/o' columns remove apps whose step changepoint is in the cluster weeks from every count (as a4d for TLS).
- Other TLS robustness rows (FS-Net 69% / 71%; week-1 source 68% / 71% excl. week-10 break): `results/anatomy/a3_anatomy_robustness.json` (A3, 20 permutations).
- Tor WF (onset only, 6 snapshots): 52 of 102 sites drop at the 0.15 cutoff; first drops at day 30 (5), 90 (21), 150 (16), 270 (10); 50 never drop; `results/anatomy/b2_wf_onset.md`.

Abstract-relevant: "73% of degraded applications on TLS and 91% on QUIC lose accuracy in an abrupt step ... on TLS these steps
carry 76% of the lost F1" -> confirmed; QUIC steps carry 89% [74, 100]. "typically within two weeks" -> TLS step apps median
1.7 weeks; QUIC 0.12 weeks (within a day or two). CAVEAT for the abstract: "the aggregate decline is smooth" is true for TLS
only; QUIC's aggregate macro-F1 itself steps on 17 Feb (0.600 W07 -> 0.500 W08; fig_quic_jumps.png).

## A2. Cause taxonomy, TLS next to QUIC (STEP 2.2)
Script: `scripts/anatomy/p2_taxonomy_table.py` (reads `results/anatomy/a2_taxonomy.json` [pre-registered, ANATOMY_A2_PREREG.md]
and `results/anatomy/b1_quic_taxonomy.json`; no refit) -> `results/anatomy/paper/p2_taxonomy.json`, `figs/anatomy/paper/tab_taxonomy.{md,tex}`.
Cells: step apps (share of lost-F1 mass). The step-size gate keeps 83 of 100 TLS and 19 of 21 QUIC step apps.

| class | TLS 2022 | QUIC 2024-25 | QUIC w/o 17 Feb | QUIC: recall loss on full handshakes | QUIC: median recall drop, full / resumed |
|---|---|---|---|---|---|
| same client and endpoint (app or server behavior change) | 32 (47%) | 11 (58%) | 2 (38%) | 94% | +0.40 / +0.05 |
| collateral (other apps' changed flows land in the app) | 31 (25%) | 5 (26%) | 1 (21%) | 72% | +0.12 / +0.03 |
| client update (new TLS fingerprint) | 3 (5%) | 1 (10%) | 1 (41%) | 45% | +0.54 / +0.08 |
| endpoint / CDN move (new ASN) | 3 (6%) | 0 | 0 | – | – |
| mixed client + endpoint | 3 (4%) | 0 | 0 | – | – |
| unexplained | 7 (8%) | 2 (6%) | 0 | 61% | +0.25 / +0.01 |
| insufficient data | 4 (5%) | 0 | 0 | – | – |
| step apps | 83 | 19 | 4 | | |

- TLS "client update + endpoint move + mixed" = 9 apps, 15% of lost F1 (abstract: "Client updates and server moves explain only 15%") -> confirmed.
- TLS: 61% of apps keep their class across 13 threshold variants; 5 of 9 known cases match (A2, `a2_taxonomy.json` stability/known_cases).
- QUIC client = sorted TLS-extension fingerprint (~213 values/week; QUIC user agents are almost always empty) -> coarse; no same-client test (no client IPs).
- "Loss on full handshakes" alone is weak evidence when most flows are full handshakes; the contrast is the recall drop on full vs resumed handshakes (last column).
- Collateral is not label shift (TLS): volume explains 13-14%; an oracle prior lifts collateral precision only 0.58 -> 0.63 (`a5_collateral_decomp`, ANATOMY_RESULTS.md 3b).

## A3. The 17 Feb 2025 event (STEP 2.3)
Script: `scripts/anatomy/p3_feb17.py` (job 1115182; imports b1_infra.load read-only) -> `results/anatomy/paper/p3_feb17.json`,
`figs/anatomy/paper/tab_feb17.{md,tex}`. Older figure: `figs/anatomy/fig_quic_server_flight.png` (b1_infra.py / fig_quic_server_flight.py).
Flight = server->client bytes within the first 10 packets, full handshakes (no PSK ext 41), median Mon-Fri 10-14 Feb vs 17-21 Feb 2025.

- ASN of the 15 W08 jumpers: 12 on AS15169 (Google), 2 on AS13335 (Cloudflare: cloudflare-cdnjs, connectad), 1 on AS396982 (Google Cloud,
  68% of its flows: usercentrics). So all 15 are behind Google, Google Cloud or Cloudflare ASNs.
- BUT only Google's front end (AS15169) changed: of 22 Google-served apps with >= 30 full-handshake flows and flights below the 8,400 B
  window ceiling, 19 shrank by >= 100 B (median change -715 B); Cloudflare 0 of 3 changed (median +1 B). The 3 non-AS15169 jumpers show no
  flight change: cloudflare-cdnjs is collateral (new false positives are discord flows), connectad and usercentrics are small and unexplained.
- Of the 12 Google jumpers: 9 "same client and endpoint" (full-handshake recall collapses, resumed holds; e.g. calendar 0.85 -> 0.23 full,
  0.21 -> 0.19 resumed; flight 8,073 -> 6,736 B), 3 collateral (firebase-crashlytics, google-gstatic, google-www).
- Flight change of the 12 Google jumpers: -464 to -1,337 B (google-usercontent sits at the 8,400 B ceiling: change not visible in the window).
- Apps on the same servers that did NOT jump in W08 (AS15169): youtube, google-services, dns-doh, google-drive, google-translate,
  google-imasdk, google-conncheck, chrome-remotedesktop, google-colab (+ google-hangouts/-safebrowsing W06, google-pay W51, google-recaptcha
  ramp W47: degraded in other weeks). Most of their flights shrank too (e.g. dns-doh -738 B, youtube -470 B) and full-handshake recall fell
  (youtube 0.92 -> 0.65, google-services 0.85 -> 0.56), but F1 held (unchanged resumed sessions, large volume). spotify and snapchat
  (on Google's network, own TLS termination) unchanged (+7 / -1 B); discord on Cloudflare unchanged (+14 B).
- Cause unconfirmed; consistent with a shorter server handshake flight in full handshakes (e.g. a shorter certificate chain).

Abstract implication: "one change to Google's and Cloudflare's handshakes accounts for 15 of 21 jumps" is NOT supported. Supported:
"15 of 21 QUIC jumps fall in one week; 12 of them are Google services whose servers' full-handshake reply shrank on 17 Feb 2025".
TLS counterpart (a10, 10,000 permutations): step apps sharing a dominant DST_ASN co-jump in the same week 1.85x more than chance (p 0.004);
2.64x without weeks 25-26 (p 0.0003) (`results/anatomy/a10_tls_asn_cojump.md`). ASN is a coarse proxy for shared infrastructure.

## A4. Per-dataset F1-over-time figures (STEP 2.4)
Script: `scripts/anatomy/p4_fig_jumps.py` -> `figs/anatomy/paper/fig_tls_jumps.png`, `fig_quic_jumps.png` (PNG only), values in
`results/anatomy/paper/p4_fig_jumps.json`. Gray = all-apps macro-F1 per week; dashed = the e4 step fit.

| dataset | app | changepoint | F1 before -> after (step fit) | drop |
|---|---|---|---|---|
| TLS | adobe-notifications | 2022-W22 | 0.91 -> 0.08 | 0.98 |
| TLS | docker-registry | 2022-W27 | 0.99 -> 0.04 | 1.00 |
| TLS | adobe-updater | 2022-W35 | 0.94 -> 0.31 | 0.74 |
| TLS | firefox-settings | 2022-W44 | 0.86 -> 0.01 | 0.96 |
| QUIC | google-pay | 2024-W51 | 0.50 -> 0.01 | 0.45 |
| QUIC | google-hangouts | 2025-W06 | 0.76 -> 0.11 | 0.69 |
| QUIC | openx | 2025-W07 | 0.68 -> 0.37 | 0.34 |
| QUIC | google-calendar | 2025-W08 | 0.87 -> 0.32 | 0.57 |

TLS apps avoid the weeks 25-26 cluster; docker-registry, adobe-updater and firefox-settings have case studies in docs/drift_case_studies/.

## A5. A1: unsupervised adaptation and apps that never changed (STEP 2.5)
Current: `results/anatomy/tables_a1_compact.md` (A1, `scripts/anatomy/a1_adaptation_damage.py`). PENDING: re-aggregation with
Proteus MM 35/36 weeks once job 1115168 (week 29) lands; QUIC AdaBN/TENT only if < 5 GPU-h.
- Stable (never-changed) apps, mean dF1 on FQ weeks: negative for every method on both backbones (MM: AdaBN -0.020 ... DroidEvolver++
  -0.688; FS: AdaBN -0.010 ... DroidEvolver++ -0.696); share of stable app-weeks helped 0.00-0.04.
- Label-free DANN (MM): +0.020 FQ overall, -0.013 [-0.02, -0.00] on stable apps, +0.042 on jumped apps after the jump.

# Part R — repair case study
Draft 2026-11-02. Every number is copied from the named doc/file; no new runs except the QUIC scratch completion (job 1115167).
Protocol (TLS): week-16 source, Multimodal_CESNET (new backbone), FQ = macro-F1 over all 180 apps, weeks 41-52, on the
standard eval rows (identical rows for every row of the table). Labels are lab recordings only: chosen by TRUE app, one
session = one client (SRC_IP, else JA3) x one DST_ASN x one day (widened day -> week -> no client limit if too few flows),
drawn from the dense pool (the full 10% embedding dump), recorded in week t-1 to repair week t, accumulated over weeks,
plus 150 source rows per app. Equal split across apps, 1 session per app per week unless noted. Prior: frozen week-16 prior
(chosen on weeks 17-40 only; LAB_LABELS_PRIOR_SELECT.md). 3 seeds (std <= 0.005).
Gap closed = (FQ - 0.6246) / (0.9161 - 0.6246): static and the corrected weekly retrain (checkpoint on a 5% split of each
week's training data), both on the same eval rows.

## R1. Compact table (TLS, frozen week-16 prior)

| row | head | labels/wk | FQ | gap closed | source |
|---|---|---|---|---|---|
| static (week-16 model, no update) | – | 0 | 0.6246 | 0% | corrected_anchor.json |
| best unsupervised: DANN, label-free checkpoint (last epoch) | network (DANN) | 0 | 0.646 | 7% | LAB_LABELS_SUMMARY.md item 7 |
| detector: label-free degraded-apps (tau 0.0094, ~138 apps flagged/wk), K=5 | GPU last-layer refit | 691 | 0.744 | 41% | LAB_LABELS_W16.md table G |
| record all apps, K=5 | GPU last-layer refit | 889 | 0.770 | 50% | LAB_LABELS_W16.md table G |
| last-layer refit | GPU last-layer refit | ~900 (889) | 0.770 | 50% | LAB_LABELS_PHASE3_TABLE.md (frozen) |
| full fine-tune (16 epochs) | network | ~900 | 0.782 | 54% | idem |
| retrain from scratch (30 epochs) | network | ~900 | 0.645 | 7% | idem |
| last-layer refit | GPU last-layer refit | ~17k (16,584) | 0.791 | 57% | idem |
| full fine-tune (16 epochs) | network | ~17k | 0.818 | 66% | idem |
| retrain from scratch | network | ~17k | 0.792 | 57% | idem |
| last-layer refit | GPU last-layer refit | ~100k (94,314) | 0.823 | 68% | idem |
| full fine-tune (16 epochs) | network | ~100k | 0.857 | 80% | idem |
| retrain from scratch | network | ~100k | 0.869 | 84% | idem |
| weekly retrain on all of the week's training flows (anchor) | network | ~6.1M | 0.9161 | 100% | LABEL_INFLATION.md J-2 |

Notes:
- Detector vs all apps: all-apps beats label-free degraded-apps at every K from 5 to 1000 by 0.021-0.027 (frozen prior; every
  seed; BBSE 0.026-0.032), also at matched labels/wk (table G). The detector is dropped.
- Heads: "GPU last-layer refit" = logistic-regression head on frozen embeddings, GPU solver validated against sklearn
  (max |dF1| 0.0013, agreement >= 99.59%, +-0.0004 FQ). One head per comparison: the detector and all-apps rows share it.
- Prior-correction gain (frozen prior minus none, ~900 -> ~100k): refit +0.039 -> +0.021; fine-tune +0.035 -> +0.012;
  scratch +0.039 -> +0.013 (LAB_LABELS_PHASE3_TABLE.md). BBSE sensitivity: ~900 refit 0.769 (49%), ft 0.774 (51%); ~100k ft 0.851,
  scratch 0.871 (85%).
- Beyond ~100k: scratch 0.880 (88%) at ~200k labels/wk (8-epoch fine-tune there; LAB_LABELS_SUMMARY.md item 4). K x sessions
  plateau for the refit head: ~0.82-0.83 (68-72%).
- Anchor sensitivity (LAB_LABELS_ANCHOR_PRIOR.md): re-weighting the anchor to the frozen source prior lowers it to 0.9046
  (gap closed at ~900 ft 56%, ~100k scratch 87%); the uniform-source version to 0.8807 (62% / 95%). Headline = raw 0.9161.
- Abstract check (2026-11-02): "about half of the gap ... at 900 labels a week" -> refit 49.99%, fine-tune 54.1%: OK.
  "up to 84% at ~100k labels/week" -> scratch 0.8692 = 83.9% (frozen prior, 3 seeds): OK (BBSE 85%; ~200k/wk 88%).

## R2. Label inflation: looked-up labels vs lab labels

Headline pair (same allocation, ~900 labels/wk, GPU refit head, dense pool, lag 1, same eval rows; LABEL_INFLATION.md J and
LAB_LABELS_W16.md J):

| arm (~900 labels/wk) | none | frozen week-16 | BBSE |
|---|---|---|---|
| old all-apps: flows chosen by PREDICTED class, ∝ BBSE (published selection) | 0.771 | 0.768 | 0.759 |
| uniform-random live flows | 0.777 | 0.774 | 0.766 |
| lab sessions, same ∝ BBSE allocation | 0.660 | 0.666 | 0.660 |
| lab sessions, equal split (recommended recipe) | 0.732 | 0.770 | 0.769 |

- The paper's published all-apps number was 0.786 (old pipeline). With lab labels the same allocation scores 0.660 (0.666
  with the frozen prior). Inside one controlled pair (same pool, head, rows, prior) the inflation is +0.111 (none) / +0.102
  (frozen) / +0.099 (BBSE); 0.786 - 0.660 = 0.126 mixes the old pipeline with the controlled lab arm.
- Per-method inflation (a) published/looked-up selection minus (b) lab sessions, equal labels/wk (LABEL_INFLATION.md J, J-2):

| method (head) | prior | (a) | (b) | inflation |
|---|---|---|---|---|
| all-apps, predicted-class ∝BBSE (GPU refit) | none / BBSE | 0.771 / 0.759 | 0.660 / 0.660 | +0.111 / +0.099 |
| uniform-random live flows (GPU refit) | none / BBSE | 0.777 / 0.766 | 0.660 / 0.660 | +0.117 / +0.106 |
| full fine-tune, uniform-random vs sessions (network) | none / BBSE / frozen | 0.775 / 0.766 / 0.776 | 0.682 / 0.674 / 0.691 | +0.092 / +0.091 / +0.085 |
| prototype few-shot (NCM), own flags | – | 0.623 | 0.618 | +0.005 |
| open-set triggered repair (NCM), own flags | – | 0.598 | 0.594 | +0.004 |
| weekly retrain, all flows vs lab sessions K=max (UNEQUAL labels: 6.1M vs 5.2M) | none | 0.916 | 0.810 | +0.106 |
| MFWDD retrain at week 22, all flows vs lab K=max (UNEQUAL) | none | 0.636 | 0.575 | +0.061 |

- Reading: uniform-random beats predicted-class selection, so the inflation is mostly label diversity (random live flows span
  every client and day), not targeting of the model's mistakes. Old degraded-apps also used true counts in its flag, shot size
  and threshold, and labeled 607 distinct flows/week, not 305 (audit F9).
- Abstract check: "overstate repair by up to 0.13" -> the controlled same-head pairs give +0.09 to +0.12 (max +0.117);
  0.13 only by comparing the old paper's 0.786 with the controlled lab arm. Suggest "by 0.09-0.12 macro-F1" or "up to 0.12".

## R3. Lab realism, one line each
- Realistic sessions: confining labels to client x ASN x day sessions costs 0.014-0.026 FQ vs unrestricted labels from the same
  pool (LAB_LABELS_COMPARISONS.md B; full session cost on the dense pool 0.032-0.039, table E).
- Label lag: recording in week t-1 instead of week t costs the label-free arms 0.006-0.009 FQ on the same eval set (COMPARISONS C).
- Sessions vs volume: at equal labels/wk, 8 sessions per app beat 1 by +0.013-0.017 (1.5k-13.5k labels/wk; LAB_LABELS_W16.md I-b);
  weekly re-recording beats every 2/4/8 weeks (-0.011 / -0.029 / -0.056 at K=5, table L); K=5 weekly (889/wk, 0.770) ~ K=100
  every 4 weeks (4,211/wk, 0.768).

## R4. QUIC repair (CESNET-QUICEXT-25; ANATOMY_RESULTS.md "B1 repair", results/anatomy/quic/repair/)
Source 2024-W41; final quarter = last 12 used weeks (2025-W10, W12-W22); 50-app macro-F1 on the repair-pool rows (1/10 of each
week's test split); lag 1; lab sessions = sorted TLS-extension fingerprint x DST_ASN x day (coarse: no client IPs, user agents
empty); bank = 150 source rows per app + recordings. One seed except refit K=5 (3). Uniform 1:100 sampling without per-app
rebalancing makes rare apps thin (b1_rare_apps.md).
Both final-quarter anchors trained without divergence (no NaN in 24 training logs) and the large-K repairs beat them, so, as
decided, QUIC is reported as absolute macro-F1 and gain over static, not gap closed.

| row | labels/wk | macro-F1, frozen source prior (uniform pi_s for class-balanced heads) | gain over static |
|---|---|---|---|
| static | 0 | 0.481 | – |
| last-layer refit, K=5 | 246 | 0.596 ± 0.001 (frozen pi_s = bank counts; uniform-pi_s 0.589) | +0.115 |
| last-layer refit, K=max | 77,121 | 0.692 | +0.211 |
| full fine-tune, K=max, stop on accuracy | 77,121 | 0.820 | +0.339 |
| full fine-tune, K=max, stop on mean per-app recall | 77,121 | 0.810 | +0.329 |
| scratch, lr 1e-3 (DEVIATION from TLS lr 3e-3), stop on mean per-app recall | 77,121 | 0.802 | +0.321 |
| scratch, lr 1e-3, stop on accuracy | 77,121 | 0.817 (12/12 weeks; jobs 1110777 + 1115167) | +0.336 |
| weekly retrain, unbalanced, checkpoint on accuracy (raw) | all train flows | 0.654 | +0.173 |
| weekly retrain, class-balanced, checkpoint on mean per-app recall (raw / + frozen source prior) | all train flows | 0.624 / 0.770 | +0.143 / +0.289 |

- Scratch deviation: at lr 3e-3 (TLS recipe) the weights go NaN in epoch 2-3 in 12/12 weeks (control job 1110779). Cause:
  the GeM pooling's learnable exponent p grows (3.0 -> 6.9 in 2 epochs); at p >~ 7.5, eps^p underflows in float32 and d/dp is
  NaN. lr 1e-3 delays it (NaN at epochs 17-26 in some weeks, after the selected checkpoint), so the reported models are the
  early-stopped pre-NaN checkpoints. DECISION (user, 2026-11-02): keep lr 1e-3 with the pre-NaN checkpoint, labelled as a
  deviation with this GeM-exponent caveat; no exponent cap, no more reruns.
- Prior: on QUIC the frozen source prior beats BBSE everywhere (refit K=5 0.596 vs 0.521); the BBSE estimate is noisier on
  QUIC's skewed weeks (hypothesis).
