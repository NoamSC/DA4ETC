# NUMBERS — every paper number with its source (single numbers file)

Every number here is copied from a file written by the named script or from the evidence doc named next to it (docs/results/,
docs/audits/); nothing is typed by hand. Edit in place; changes get a dated line in docs/STATUS.md "Log".
Sections: A = anatomy (A0 = abstract check), R = repair case study.

## Protocol (applies to every number unless a row says otherwise)
- Backbone: Multimodal_CESNET, new clip+mask backbone (TLS source model exps/cesnet_mm_repro_w16_nw2). FS-Net = appendix only. Never
  mix numbers from the old backbone.
- TLS (CESNET-TLS-Year22): source week 16 (main), week 1 secondary; week 10 is a sensor artifact; 22 June 2022 (weeks 25-26) is a
  measurement + curation artifact (A9; histogram export re-enabled on three links), numbers given with and without its apps.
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

## QS2. QUIC source v3 = source_final (2026-11-14; supersedes QS; user: "make sure all is valid comparison")
Why: dann_srconly was still under-trained (the UniAlign no-alignment control, source rows only, beat it by +0.075 last-12).
Selection on SOURCE validation only (b11_source_val.py; held-out rows of the 2024-W41 train split, n 250,500; never target data):
| candidate (source-only) | val acc | val macro-F1 | val NLL | last-12 pool macro-F1 (diagnostic, not used to select) |
|---|---|---|---|---|
| source_2024-W41 (first run) | 0.856 | 0.630 | 0.443 | 0.481 |
| dann_srconly (+10 ep) | 0.904 | 0.746 | 0.292 | 0.559 |
| source_converged (b10: +339 ep x 10% rows, CE, best val acc ep 308) | 0.936 | 0.859 | 0.193 | 0.597 |
| unialign_noalign (dann_srconly + 100 ep LS 0.1 + ensembling) | 0.937 | 0.867 | 0.279 | 0.635 |
| ext1 = source_converged + the same 100-ep recipe | 0.943 | 0.878 | 0.283 | 0.650 |
| ext2 = ext1 + the same | 0.944 | 0.885 | 0.275 | 0.655 |
| ext3 = ext2 + the same (CHOSEN, copied to source_final) | 0.943 | 0.887 | 0.265 | 0.655 |
Stop rule: gain in val macro-F1 +0.019 -> +0.007 -> +0.002 with val accuracy falling: converged; chosen = best val macro-F1.
Provenance: results/anatomy/quic/source_final/provenance.json. Every QUIC number in QS (dann_srconly) is superseded below.
- A1 (p1, full test split): degraded 33 of 50; step 28/33 = 85% [47, 96]; lost F1 in steps 85% [48, 97]; shuffled 11.1%
  (p 0.001); 8 step weeks; 2025-W08 holds 18 of 28; w/o W08 10 of 15 (67%), lost F1 69%. All-app macro-F1 W07 -> W08 0.839 -> 0.701.
  Robustness (p9): first-trained model 83% / 79%; 2024-W33 model 74% / 82%.
- A2 (p2, 28 step apps): same clients and servers 49% (15 apps); collateral 23% (6); client update or server move 15% (4);
  unexplained / insufficient data 13% (3 insufficient). Same-clients class: full handshakes carry 98% of the recall loss; median
  recall drop full / resumed +0.39 / +0.00.
- Co-jump (p6): QUIC 1.59x chance (p < 0.001) - now significant (was 1.03-1.12x, uninformative).
- A3 (p3, p8): W08 jumpers 18, all Google (dns-doh, firebase-crashlytics, google-ads/-authentication/-autofill/-calendar/-docs/-drive/
  -fonts/-gstatic/-imasdk/-photos/-play/-safebrowsing/-translate/-usercontent/-www, youtube). All-Google full handshakes, server
  bytes in the first 10 packets 6,163 -> 5,404 (model-free). Jumpers: leading full-size server datagrams mean 5.67 -> 4.58 (median
  5 -> 5); packet 7 from the server 92% -> 61%. google-ads recall, changed hostnames 0.98 -> 0.62; unchanged 0.97 -> 0.95.
- A8 (p11): reference macro-F1 0.886; observed drop 0.226, traffic-only 0.220, app-mix only 0.011 (max 0.013), x10^4 0.013.
- A5c (p14, pool rows, last 12 weeks; static 0.655, year 0.759; dF1 vs static): AdaBN 0.642 (-0.013), TENT 0.399 (-0.256),
  CoTTA 0.384 (-0.270), self-training 0.635 (-0.020), UniAlign 0.654 (-0.001), DroidEvolver++ 0.366 (-0.289), Proteus 0.363
  (-0.291), DANN 0.638 (-0.017). Matched controls: UniAlign alpha 0 0.653 (-0.002); self-training same-budget source fine-tune
  0.654 (-0.000); DANN lambda 0 0.643 (-0.012), DANN no target 0.630 (-0.024); Proteus same-steps source-only 0.590 (-0.065);
  DroidEvolver++ frozen pool 0.632 (-0.023). Every method <= static; UniAlign and self-training controls ~ static (source converged).
- Never-changed apps (p15, 17 apps, FQ mean dF1 [95% CI], pool rows): AdaBN -0.023 [-0.046, -0.004], TENT -0.170 [-0.302, -0.064],
  CoTTA -0.197 [-0.300, -0.111], self-training -0.002 [-0.009, +0.005], UniAlign -0.000 [-0.005, +0.006], DroidEvolver++ -0.259
  [-0.413, -0.120], Proteus -0.281 [-0.413, -0.162], DANN -0.040 [-0.079, -0.008]; controls: UniAlign alpha 0 -0.001, self-training
  -0.002, DANN lambda 0 -0.033, DANN no target -0.042, Proteus -0.078, DroidEvolver++ frozen pool -0.012. All test rows (p5):
  AdaBN -0.034, TENT -0.244, DANN -0.057 (lambda 0 -0.050, no target -0.056).
- R4 (b1_repair from source_final; pool rebuilt; seeds 0-2 everywhere): no update 0.655; last layer K=5 0.701 +- 0.002, K=25
  0.693 +- 0.004, K=100 0.687 +- 0.003, K=max 0.803 +- 0.001; fine-tune K=25 0.700 +- 0.005, K=100 0.729 +- 0.001, K=max (every
  labeled flow, upper bound) 0.847 +- 0.001 (fig_repair line = 3-seed mean since 2026-11-14; it plotted seed 0, 0.846); from scratch (random init, independent of the source, lr 1e-3, 3 seeds, fq_by_prior.src_frozen_unif_s of results/anatomy/quic/repair/scratch_K{K}_S1_seed*_lr1e-3.json) K=5 0.463, K=25 0.495, K=100 0.532, K=max 0.819 (0.817/0.818/0.821; was "0.817" = seed 0). Added 2026-11-15.
- R5 (p7): K=5 (uniform pi_s, 3 seeds) frozen prior 0.712 vs BBSE 0.683; K=max (uniform pi_s, seed 0) 0.803 vs 0.799. Corrected
  2026-11-14: "0.710 vs 0.673" were the bank-count pi_s keys (fq.frozen / fq.bbse_fixed), not the QUIC convention used at K=max,
  in tab_bbse_heldout and fig_prior (fq.frozen_unif_s / bbse_fixed_unif_s). p7 K=5 (0.712) != R4 K=5 (0.701) by design: p7 refits
  the head on a disjoint source split (80 held-out BBSE rows per app removed first, bank 150/app from the rest, rng 7); same rows,
  recordings, seeds and pi_s. Repair number = R4 0.701; p7 only for the prior comparison.
- 17 Feb weekly (p13, fig_google_weekly): full-handshake recall of the 18 apps flat then one drop in 2025-W08; resumed flat; the mean
  full-size datagram count rose ~1 in late Dec without recall loss and fell back in W08 (as QS caveat).

## QS. QUIC source switch (2026-11-13; user: "make the converged model the QUIC source everywhere")
QUIC source = results/anatomy/quic/dann_srconly (quic_data.SRC_RUN): the 2024-W41 model trained 10 more epochs on its own rows
(lr 1e-4, no target data, last epoch); source-week test macro-F1 0.745 (first run source_2024-W41: 0.632, under-trained). Every
QUIC number below in A00b-A8, R4, R5, W is SUPERSEDED by this block (old -> new). Old outputs: archive/<path> (archive/MOVES.tsv).
Model-level QUIC macro-F1 = repair-pool rows (fixed 1/10 sample of each week's test split), all 50 apps, last 12 used weeks (R4);
per-app anatomy = full test split.
- A1 (p1): degraded 23 -> 31 of 50; step 19/23 = 83% [25, 97] -> 25/31 = 81% [25, 94]; lost F1 in steps 79% -> 79% (78.5%)
  [24, 94]; shuffled 11.5% -> 11.6% (p 0.001); step weeks 4 -> 6; 2025-W08 holds 15 of 19 -> 19 of 25; w/o W08 4 of 8 -> 6 of 12.
  Robustness (p9): first-trained model = old main (83% / 79%); 2024-W33 model 74% / 82% (unchanged).
- A2 (p2, step apps 19 -> 25): same clients and servers 58% -> 59% (16 apps); collateral 26% -> 28% (6); client update or server
  move 10% -> 10% (2); unexplained 6% -> 3% (1).
  Same-clients-and-servers class: full handshakes carry 94% -> 96% of the recall loss; median recall drop full / resumed
  +0.40 / +0.05 -> +0.37 / +0.02. All-app QUIC macro-F1 (full test split) W07 -> W08: 0.600 -> 0.500 becomes 0.714 -> 0.595.
- Co-jump (p6): QUIC 1.03x (p 0.41) -> 1.12x (p 0.23): still uninformative (one dominant week).
- A3 (p3, p8, p13): W08 jumpers 15 (12 Google, 2 Cloudflare, 1 Google Cloud) -> 19 (17 Google incl. youtube / dns-doh /
  google-translate / google-imasdk / google-safebrowsing, 1 Cloudflare, 1 Fastly). All-Google full handshakes, server bytes in the
  first 10 packets 6,163 -> 5,404 (model-free, unchanged). Jumpers' leading full-size server datagrams: median 5 -> 4 becomes
  median 5 -> 5, mean 5.65 -> 4.48 becomes 5.67 -> 4.58 (modes 4/6 -> 3/5: one datagram fewer); packet 7 sent by the server
  94% -> 58% becomes 92% -> 61%. google-ads recall, changed hostnames 0.94 -> 0.46 becomes 0.97 -> 0.59; unchanged hostnames
  0.95 -> 0.90 becomes 0.96 -> 0.94. Weekly (p13, fig_google_weekly): full-handshake recall of the 17 apps 0.89 (W07) -> 0.42
  (W08), flat otherwise; resumed 0.85 -> 0.85. CAVEAT: their mean full-size datagram count also ROSE 4.5 -> 5.6 from late Dec
  (W51-W01) with no recall loss, and returned to ~4.6 (the October / training-week level) in W08; the count alone does not explain
  the failure (packet order / interleaving also changed: packet-7 server share).
- A5 (p5; dF1 vs the converged source, same rows; FQ): AdaBN -0.004 -> +0.011 (never-changed -0.019 [-0.04, -0.00]); TENT -0.042
  -> -0.070 (never-changed -0.050 [-0.08, -0.02]); DANN +0.009 vs trained-longer -> +0.009 vs the source (never-changed -0.007
  [-0.02, +0.01]); lambda-0 control +0.008 (-0.009). Every never-changed mean still < 0 (QUIC DANN's CI spans 0).
- A5b QUIC (pool rows, last 12 weeks): no update 0.559, AdaBN 0.574, TENT 0.496, DANN 0.569.
- A8 (p11): reference macro-F1 0.632 -> 0.745; observed drop 0.149 -> 0.179, traffic-only 0.143 -> 0.171, app-mix only 0.023
  (max 0.026) -> 0.017 (max 0.019), x10^4 0.025 -> 0.021 (max 0.052).
- R4 (b1_repair, from the converged checkpoint / embeddings; pool rebuilt): no update 0.481 -> 0.559 (the "trained longer"
  baseline 0.566 was the same model on full test rows; dropped as a second line). Last layer K=5 0.589 -> 0.642 +- 0.005,
  K=25 0.611 -> 0.652, K=100 0.602 -> 0.654, K=max 0.692 -> PENDING (job 1188434); fine-tune K=25 0.638 -> 0.677, K=100 0.648 ->
  0.685, K=max (every labeled flow, upper bound) 0.820 -> 0.833; from scratch (random init) 0.817 unchanged. Weekly-retrain anchors
  (independent of the source) 0.654 / 0.770 unchanged.
- R5 QUIC K=5 (p7): frozen prior 0.590 vs BBSE 0.560 -> 0.652 vs 0.607; K=max PENDING (job 1188443).

## A00. What the abstract must contain (bullets, user 2026-11-04: no prose yet)
- Setting: per-application dissection of encrypted-traffic classifier decay; a year of TLS (CESNET-TLS-Year22, 180 apps, 2022)
  and a year of QUIC (CESNET-QUICEXT-25, 50 apps, 2024-25) from the same national backbone.
- Decay is made of jumps, not drift: 61% of degraded apps on TLS and 83% (19 of 23) on QUIC lose accuracy in an abrupt step
  (shuffled-week control 9-11%); steps carry 70% (TLS) / 79% (QUIC) of the lost F1; typically within 2 weeks (TLS median 1.7 wk;
  QUIC within one week). Robust: FS-Net backbone 60%, week-1 source 60%. [A1, A5-robustness p9]
- Causes, as shares of the F1 lost in steps (TLS): same clients reach the same servers but the traffic changes 47%; collateral (other
  apps' changed flows land in the app) 25%; client updates + server moves only 15%. QUIC: 58% / 26% / 10%. [A2]
- Shared infrastructure makes jumps co-timed: TLS apps on the same network co-jump 2.3x chance (p 0.001); on QUIC 15 of the 19 step apps
  jump in one week, 12 of them Google services: at 09:00 UTC on 17 Feb 2025 Google's front ends started sending one datagram fewer in
  full handshakes (resumed unchanged); the change was regional (not seen from Japan, MAWI). [A0, A3]
- Unsupervised adaptation cannot fix this: no method tested (8 on TLS, 2 on QUIC) helps apps that never changed (every mean change < 0);
  the best net gain is 0.02 macro-F1 (label-free DANN). [A5]
- Repair needs labels: lab-recorded labels (realistic sessions, 1-week lag) close about half of the gap to weekly retraining at ~900
  labels/week (refit 50%, fine-tune 54%) and 84% at ~100k/week (retrain from scratch). [R1]
- A frozen source label prior is enough: within 0.014 of the true-prior oracle; a label-shift estimate (BBSE, corrected, held-out
  rows) is no better (TLS -0.004 to -0.008; QUIC -0.02 to -0.03). Prior correction matters, its precision barely does. [R5]
- Out: the label-inflation claim (specific to the previous draft's allocation, R2); "the aggregate decline is smooth" holds for TLS only
  (QUIC's aggregate steps on 17 Feb); "Google and Cloudflare" (Google only); BBSE numbers.

## A00b. Writing the abstract: framing, IMC rules, key numbers (2026-11-06)
QUIC numbers in this section: superseded 2026-11-13, see QS.
Framing (IMC is a measurement venue; the contribution is what we measured, not a method):
- Lead with the measurement: a per-application, year-long look at how encrypted-traffic classifiers decay, on two protocols
  (TLS 2022, QUIC 2024-25) from one national backbone, plus an external vantage (MAWI, Japan) for one event.
- Order: (1) decay is jumps, (2) why apps jump (own traffic, shared infrastructure), (3) consequences: unsupervised adaptation
  cannot follow, repair needs lab labels. MEDIC is not a headline contribution; repair is "what it takes", last and short.
- Motivation in one clause: ECH removes the SNI that auto-labeled traffic, so labels must be recorded and decay is hard to see.
Rules (IMC 2027 CFP + submission instructions, conferences.sigcomm.org/imc/2027/, checked 2026-11-06):
- Cycle 1 (https://imc2027-cycle1.hotcrp.com/; hard deadlines 23:59 AoE = 13:59 IST next day): register title + abstract Tue 10 Nov 2026, submit Tue 17 Nov 2026; early reject 5 Jan, rebuttal 26 Jan - 2 Feb,
  notification 25 Feb 2027. Abstract: recommended <= 200 words; avoid charged terminology.
- Template \documentclass[10pt,sigconf,letterpaper,anonymous,nonacm]{acmart}; numbered pages; PDF < 15 MB; non-compliance is
  desk-rejected. 13 pages of technical content + unlimited references/appendices; the body must be self-contained (reviewers read
  only the mandatory appendices). Double-blind: no names, own prior work in the third person.
- Mandatory appendix sections titled "Ethics", "Open Science" (artifacts, how to reproduce, licenses) and "Generative AI" (tools and
  versions; AI-written sentences need a footnote). Upload the .bbl references file.
- Previously rejected papers must upload a short anonymized list of prior reviewer issues and how each was addressed: check whether
  the NDSS '27 MEDIC rejection counts. Checked 2026-11-07: the instructions say "previously rejected papers" with no venue limit;
  the list is shown to reviewers only after they submit their reviews (decision with the user; see STATUS).
- Figures must be legible without color (grayscale / colorblind): add markers or line styles to the paper figures.
Numbers worth the words (choose 5-6; all in A00/A1-A7/R1/R5):
- 61% (TLS) / 83% (QUIC, 19 of 23) of degraded apps lose accuracy in a step; 9-11% with weeks shuffled.
- Steps carry 70% / 79% of the lost F1; TLS transitions ~2 weeks (median 1.7), QUIC within one week.
- Causes (of F1 lost in steps, TLS): 47% same clients and servers, 25% collateral, 15% client updates or server moves.
- Shared infrastructure: same-network apps co-jump 2.3x chance; 15 of 19 QUIC step apps in one week, 12 Google services;
  17 Feb 2025 09:00 UTC: one server datagram fewer in full handshakes.
- Adaptation: no method helps apps that never changed; best net gain +0.02 macro-F1.
- Repair: lab labels close ~half the gap at ~900 labels/week (refit 50%, fine-tune 54%), 84% at ~100k; a frozen prior suffices.
Avoid: "label inflation"; "Google and Cloudflare"; BBSE; "certificate chain" as fact (say "consistent with"); "aggregate decline is
smooth" for QUIC; cause shares without "of the F1 lost in steps"; sub-week QUIC widths; MEDIC's old 33-52%.

### Abstract v4 (2026-11-07, user edits of v3; every number from A00/A1/A5/R1)
User edits: "to understand why"; TLS/QUIC merged into ranges (61-83% OF DEGRADED apps, 70-79%); adaptation without numbers
("small fraction" = best +0.02 of the 0.29 gap); repair as "propose and evaluate", simulated (sessions emulated from the dataset),
TLS only, 84% at ~100k labels/wk (88% exists at ~200k, 4 sessions/app, so not "up to 84%").
Encrypted traffic classifiers are known to lose accuracy after deployment. To understand why, we track each application's flows
over a year of TLS (180 applications, 2022) and of QUIC (50 applications, 2024-25) on a national backbone. We find that per-
application decay mostly consists of abrupt changes: 61-83% of degraded applications lose accuracy in a single step, and these
steps carry 70-79% of the lost F1. Surprisingly, client updates and servers moving to new networks explain only 10-15% of the F1
lost in steps. Most often the application's traffic changes while the same clients reach the same server networks (47-58%); a
quarter of the loss falls on applications whose own traffic is still largely recognized, as other applications' changed traffic is
classified as theirs. To keep classifiers accurate despite these changes, we test a range of existing unsupervised adaptation
methods; none recovers more than a small fraction of the loss. Since Encrypted Client Hello removes the server names that labeled
traffic and label-free methods fall short, we propose and evaluate a different approach: per-application labels recorded in a lab.
In a simulation on TLS, they close 84% of the gap to weekly retraining at ~100k labels a week.

### Abstract v4c (2026-11-09): v4 with TLS without the 22 June artifact steps (A9); ready if the user switches
TLS 56% / 66% (A1 corrected column), causes 45 / 28 / 18 (A2), QUIC unchanged.
Encrypted traffic classifiers are known to lose accuracy after deployment. To understand why, we track each application's flows
over a year of TLS (180 applications, 2022) and of QUIC (50 applications, 2024-25) on a national backbone. We find that per-
application decay mostly consists of abrupt changes: 56-83% of degraded applications lose accuracy in a single step, and these
steps carry 66-79% of the lost F1. Surprisingly, client updates and servers moving to new networks explain only 10-18% of the F1
lost in steps. Most often the application's traffic changes while the same clients reach the same server networks (45-58%); about
a quarter of the loss falls on applications whose own traffic is still largely recognized, as other applications' changed traffic
is classified as theirs. To keep classifiers accurate despite these changes, we test a range of existing unsupervised adaptation
methods; none recovers more than a small fraction of the loss. Since Encrypted Client Hello removes the server names that labeled
traffic and label-free methods fall short, we propose and evaluate a different approach: per-application labels recorded in a lab.
In a simulation on TLS, they close 84% of the gap to weekly retraining at ~100k labels a week.

### Abstract v5-MEDIC (2026-11-09; user: "if we still wanted MEDIC around"): v4c numbers + MEDIC as the design built on the findings
MEDIC = weekly lab recording of every app (R6: targeting no gain, even oracle) + weekly retrain from the source model (full ft;
scratch at ~100k) + frozen source prior (R5; A8 mix barely matters). "five flows per app per week" = K=5, S=1, ~889/wk: refit 50%,
ft 54% (R1). "~100k labels close 84%" = scratch K=1000 (94k/wk, R1).
Encrypted traffic classifiers are known to lose accuracy after deployment. To understand why, we track each application's flows
over a year of TLS (180 applications, 2022) and of QUIC (50 applications, 2024-25) on a national backbone. We find that per-
application decay mostly consists of abrupt changes: 56-83% of degraded applications lose accuracy in a single step, and these
steps carry 66-79% of the lost F1. Surprisingly, client updates and servers moving to new networks explain only 10-18% of the F1
lost in steps. Most often the application's traffic changes while the same clients reach the same server networks (45-58%), and
about a quarter of the loss falls on applications whose own traffic is still recognized. Existing unsupervised adaptation methods
recover only a small fraction of the loss. Since Encrypted Client Hello removes the server names that labeled traffic, we design
MEDIC from these findings: it records every application in a lab each week, since steering labels to changed applications does not
help, even with hindsight, and corrects with a fixed class prior, since the application mix barely matters. Simulated on TLS, five
lab-recorded flows per application per week close half the gap to weekly retraining; ~100k labels close 84%.

### Abstract v6 (2026-11-09; user's latest text + MEDIC = Maintenance of Encrypted-traffic classifiers by Dedicated In-lab Capture;
trimmed 209 -> 199 words). Numbers: all-apps TLS (A1, A2; corrected variant in A9), A5, R1 (84% = scratch at ~100k labels/wk).
Encrypted traffic classifiers are known to lose accuracy after deployment. To understand why, we track each application's flows
over a year of TLS (180 applications, 2022) and of QUIC (50 applications, 2024-25) on a national backbone. We find that per-
application decay mostly consists of abrupt changes: 61-83\% of degraded applications lose accuracy in a single step, and these
steps carry 70-79\% of the lost F1. Surprisingly, client updates and servers moving to new networks explain only 10-15\% of the F1
lost in steps. Most often the application's traffic changes while the same clients reach the same server networks (47-58\%); a
quarter of the loss falls on applications whose own traffic is still largely recognized, as other applications' changed traffic is
classified as theirs. To keep classifiers accurate despite these changes, we test several existing unsupervised adaptation
methods; none recovers more than a small fraction of the loss. Since Encrypted Client Hello removes the server names that labeled
traffic and label-free methods fall short, we propose and evaluate MEDIC (Maintenance of Encrypted-traffic classifiers by
Dedicated In-lab Capture), which retrains the classifier on per-application lab recordings. Simulated on TLS, it closes 84\% of
the gap to weekly retraining on ground-truth labels.

### Abstract v7 (2026-11-09; CURRENT): v6 with TLS without the 22 June artifact steps and the repair budget; 199 words
Verified from outputs: p1 TLS_wo_cluster 55.7% / 65.9%, QUIC 82.6% / 78.6%; p2 TLS_wo_22Jun client+endpoint+mixed 18.2%, same
client and endpoint 44.8%, collateral 28.3% (QUIC 10.3% / 58.5% / 25.6%); scratch K=1000 FQ 0.8692 at 94,314 labels/wk =
83.9% of (0.9161 - 0.6246). Registration form: plain "%".
Encrypted traffic classifiers are known to lose accuracy after deployment. To understand why, we track each application's flows
over a year of TLS (180 applications, 2022) and of QUIC (50 applications, 2024-25) on a national backbone. We find that per-
application decay mostly consists of abrupt changes: 56-83\% of degraded applications lose accuracy in a single step, and these
steps carry 66-79\% of the lost F1. Surprisingly, client updates and servers moving to new networks explain only 10-18\% of the F1
lost in steps. Most often the application's traffic changes while the same clients reach the same server networks (45-58\%); a
quarter of the loss falls on applications whose own traffic is still largely recognized, as other applications' changed traffic is
classified as theirs. To keep classifiers accurate, we test several existing unsupervised adaptation methods; none recovers more
than a small fraction of the loss. Since Encrypted Client Hello removes the server names that labeled traffic and label-free
methods fall short, we propose and evaluate MEDIC (Maintenance of Encrypted-traffic classifiers by Dedicated In-lab Capture),
which retrains the classifier on per-application lab recordings. Simulated on TLS at ~100k labels/week, it closes 84\% of the gap
to weekly retraining on ground-truth labels.

### Abstract v8 (2026-11-09; user edits of v7 + fixes; proposed): title "Why Encrypted Traffic Classifiers Decay: A Year-Long Study of TLS and QUIC"
"up to 88%" = scratch, 4 sessions/app, K=1000: FQ 0.8802 (3 seeds) at 196,137 labels/wk = 87.7% of the gap (R1); 84% = 1 session/app at
94,314 labels/wk.
Encrypted traffic classifiers are known to lose accuracy after deployment. To understand why, we track each application's flows
over a year of TLS (180 applications, 2022) and of QUIC (50 applications, 2024-25) on a national backbone. We find that per-
application decay mostly consists of abrupt changes: 56-83\% of degraded applications lose accuracy in a single step, and these
steps carry 66-79\% of the lost F1. Surprisingly, client updates and servers moving to new networks explain only 10-18\% of the F1
lost in steps. Most often the application's traffic changes while the same clients reach the same server networks (45-58\%); a
quarter of the loss falls on applications whose own traffic is still largely recognized, as other applications' changed traffic is
classified as theirs. To keep classifiers accurate over time, we test several existing unsupervised adaptation methods; none
recovers more than a small fraction of the loss. Since Encrypted Client Hello removes the server names that have labeled traffic
so far, we propose and evaluate MEDIC (Maintenance of Encrypted-traffic classifiers by Direct In-lab Capture), which retrains the
classifier on per-application lab recordings. Simulated on TLS, it closes up to 88\% of the gap to weekly retraining on ground-
truth labels.

### Abstract v9 (2026-11-10; user's new structure: DA fails -> anatomy -> labels/ECH -> MEDIC; 199 words; proposed)
Numbers: A1/A2 (TLS w/o artifact, QUIC), A5 (best +0.02 TLS DANN; QUIC +0.009 vs trained longer), R3/recipe L (re-recording every
2/4/8 weeks -0.015/-0.035/-0.064 = BBSE prior; headline frozen prior -0.011/-0.029/-0.056, table L, corrected 2026-11-14), R1 (K=5 refit 50% / ft 54%; 88% scratch S=4). NOT used from the user draft (contradicted):
MEDIC as "identify the drifted apps and refit the last layer, no labels for all apps" (R1: detector 0.744 at 691/wk vs all apps
0.770 at 889/wk, all-apps wins at every K; R6: even oracle targeting loses; last layer < full fine-tune).
Encrypted traffic classification (ETC) models lose accuracy over time, and unsupervised domain adaptation, successful in vision
and language, recovers little of the loss. To understand why, we analyze a year of TLS (180 applications) and QUIC (50
applications) traffic from two public national-backbone datasets. Decay is not a smooth drift of the whole traffic distribution:
56-83\% of degraded applications lose accuracy in a single abrupt step, and these steps carry 66-79\% of the lost F1; summed, they
can look like gradual global decay. Client updates and server migrations explain only 10-18\% of the F1 lost in steps; about a
quarter is collateral: other applications' changed traffic classified as the affected one. Adaptation cannot follow such changes:
the best unsupervised method gains at most 0.02 macro-F1. Encrypted Client Hello also removes the server names that supplied
ground truth, so labels must come from recording known applications in a lab, and recording less often than weekly costs accuracy.
We present MEDIC (Maintenance of Encrypted-traffic classifiers by Direct In-lab Capture), which records every application weekly
and retrains the classifier. Five lab-recorded flows per application per week close half the gap to weekly retraining on full
labels; more labels close up to 88\%.


### Abstract v10 (2026-11-13; CURRENT, user-approved): registered text + (1) "closing up to 88% ... weekly retraining on ground-truth labels in simulation" (R1: S=4, ~196k labels/wk, 87.7%), (2) "and the nature of decay here is poorly understood" (replaces the untested causal clause), (4) "(56-83% of degraded applications)", (bracket) "has proven effective in" (A1: TLS w/o artifact 56%, QUIC 83%; QUIC end pending the converged-source rerun). 198 words.

Encrypted Traffic Classification (ETC) models suffer severe degradation over time. While Domain Adaptation (DA) has proven effective in vision and NLP, existing unsupervised DA methods fall short in ETC, and the nature of decay here is poorly understood. To uncover why classifiers decay, we analyze a full year of TLS and QUIC backbone traffic from two public national-backbone datasets. We find that overall performance decay is not driven by a smooth, gradual drift across the entire traffic distribution. Instead, individual applications experience sudden, localized performance drops (56–83% of degraded applications) that accumulate over time, masquerading as continuous global drift. Unexpectedly, conventional explanations such as client updates or server migrations account for only a small fraction of these drops. Model performance maintenance is hard, as Encrypted Client Hello (ECH) removes the server names (SNI) that supplied ground truth, leaving operators without labels or a signal for when to retrain. Without labels or an effective label-free method, operators must record known applications in a lab. We present MEDIC (Maintenance of Encrypted-traffic classifiers by Direct In-lab Capture), which records every application weekly and retrains the classifier, closing up to 88% of the gap to weekly retraining on ground-truth labels in simulation.

## A0. Abstract numbers, checked against the raw outputs (2026-11-02; user's abstract of 2026-11-02)

| abstract claim | value in the outputs | source | verdict |
|---|---|---|---|
| steps carry 76% of lost F1 (TLS) | step rule (gated, user 3 Nov): 0.703 [cluster CI 0.56, 0.80] (83 of 137 degraded apps step); BIC-only rule 0.762 | p1_side_by_side.json `TLS.gated` | CHANGE to 70% |
| steps carry 89% of lost F1 (QUIC) | gated: 0.786 [cluster CI 0.20, 0.97] (19 of 23); BIC-only 0.892 | p1_side_by_side.json `QUIC.gated` | CHANGE to 79% (quote with counts) |
| 12 of 15 co-timed QUIC jumps are Google services, handshake shrank on 17 Feb 2025 | 12 of the 15 W08 jumpers are on AS15169 (Google); their full-handshake server flight shrank by 464-1,337 B in 11; the 12th (google-usercontent) sits at the 8,400 B ceiling of the 10-packet window, so its change is not measurable there. Of the 12, 9 are "same client and endpoint" and 3 collateral (firebase-crashlytics, google-gstatic, google-www: their own flights shrank too, but their loss is precision-driven) | p3_feb17.json; p2_taxonomy.json | OK. Precise form: "12 of the 15 are Google services, served by front ends whose full-handshake reply shrank on 17 Feb 2025" |
| up to 84% of the gap at ~100k labels/week | retrain from scratch, frozen prior, K=1000 S=1 (94,314 labels/wk): 0.8692 (seeds 0.8680 / 0.8712 / 0.8684) -> 83.9% vs exact anchors 0.6246 / 0.91612 | points_net/scratch__all_equal_K1000_S1_..._s{0,1,2}.json; corrected_anchor.json | OK ("84%"). Fine-tune at the same budget 0.8572 (79.8%). BBSE version 85%; ~200k/wk 88% (8-epoch fine-tune there) |
| about half the gap at ~900 labels/week | refit 0.7703 (49.99%), fine-tune 0.7824 (54.1%) | points_dense_gpu / points_net K=5 S=1 | OK |

Full abstract sweep (2026-11-03; the brief's abstract with the user's 2 Nov changes applied), the claims not in the table above:

| abstract sentence | value | source | verdict |
|---|---|---|---|
| 180 applications (TLS, 2022); 50 applications (QUIC, 2024-25) | 180 apps, 174 eligible; 50 apps | protocol; p1 | OK |
| 73% of degraded apps on TLS and 91% on QUIC lose accuracy in an abrupt step | gated: 61% (83/137), 83% (19/23); shuffled control 9% / 11% (p 0.001) | tab_side_by_side (p1) | CHANGE to 61% / 83% (19 of 23) |
| typically within two weeks | median 10-90% width of step apps 1.7 wk (TLS); QUIC below the weekly resolution | p1 | OK (do not claim sub-week QUIC widths) |
| client updates and server moves explain only 15% of the lost F1 | TLS: client 5% + endpoint 6% + mixed 4% = 15% of the F1 lost by the 83 gated step apps = 10.5% of all lost F1 | tab_taxonomy (p2) | FLAG: say "of the F1 lost in steps" (TLS; QUIC client 10%, endpoint 0%) |
| in 47% the same clients reach the same servers; another 25% collateral | TLS 47% (32 apps), 25% (31 apps) of the F1 lost in steps (33% / 18% of all lost F1); QUIC 58% / 26% | p2 | OK with "of the F1 lost in steps" |
| apps that share serving infrastructure jump together | TLS gated steps: same-ASN co-jump 2.32x chance (p 0.001), 3.28x w/o weeks 25-26; 1.98x (p 0.006) / 2.95x w/o boundary-pinned changepoints; QUIC: 15 of the 19 step apps jump in 2025-W08 | p6; p1 | OK ("2-3x") |
| no method we test helps apps that never changed; the best gains only 0.02 macro-F1 | see A5: every never-changed mean < 0 (TLS, QUIC); best +0.020 (TLS DANN), QUIC best +0.0005 | p5 | OK |
| up to 85% with more | 84% frozen prior (headline); 85% BBSE; user changed it to "up to 84%" | R1 | OK as 84% |
| evaluations that look up labels per flow overstate repair by up to 0.13 | +0.10-0.12 only for the published ∝BBSE allocation (its lab arm records 141 of 180 apps/wk); vs the equal lab split: +0.04 / 0.00 / -0.01 (none / frozen / BBSE) | R2 | FLAG D2: reframe (R2 review note) |
| one change to Google's and Cloudflare's handshakes (old wording) | Cloudflare: 0 of 3 W08 apps changed; replaced by the user's "12 of 15 are Google services" | A3 | superseded (OK in the new wording) |

QUIC step share with and without the 17 Feb cluster (requested 2026-11-02; gated step rule since 3 Nov): with it 79% of lost F1
(19 of 23 degraded apps step); without the 15 W08 apps 48% (4 of the remaining 8 step; small n, quote as counts). BIC-only rule: 89% / 73%.

TLS same-ASN co-jump (requested 2026-11-02): step apps whose dominant DST_ASN (>= 50% of their flows, weeks 16-20; 96 of 100 step
apps) is shared jump in the same week 1.9x as often as chance (co-jump rate 0.102 vs permutation null 0.055; p = 0.004) and 2.6x
without the 22 June apps (0.122 vs 0.046; p = 0.0003). Within +-1 week: 1.6x (p = 0.002) and 2.0x (p = 0.0004). Test: one-sided
permutation test, changepoint weeks permuted across the step apps with ASN labels fixed, 10,000 permutations; p = share of
permutations with a same-ASN co-jump rate >= observed. 285 same-ASN pairs (164 without weeks 25-26).
Source: scripts/anatomy/a10_tls_asn_cojump.py -> results/anatomy/a10_tls_asn_cojump.{json,md}. Caveat: ASN is a coarse proxy
(large clouds host unrelated tenants).
Robustness (review 2026-11-03; scripts/anatomy/p6_cojump.py -> results/anatomy/paper/p6_cojump.json, figs/anatomy/paper/tab_cojump.md;
p with +1 correction): all step apps 1.85x (p 0.0043); w/o weeks 25-26 2.64x (p 0.0004). 9 step apps have their changepoint pinned
to the last weeks the fit allows (8 at week 50, incl. three Meta apps: a late-December decline); without them 1.56x (p 0.030), and
without them and weeks 25-26 2.34x (p 0.003). With the step-size gate (step >= 0.10, 79 apps): 2.32x (p 0.001); w/o weeks 25-26
3.28x (p 0.0001); gated without boundary-pinned 1.98x (p 0.006), and without weeks 25-26 too 2.95x (p 0.0008). Paper (gated
step rule): "2.3x chance (p 0.001), 2-3x across variants".

## A1. TLS vs QUIC side by side (STEP 2.1)
QUIC numbers in this section: superseded 2026-11-13, see QS.
Script: `scripts/anatomy/p1_side_by_side.py` (job 1118176, 2026-11-03; 1000 permutations) -> `results/anatomy/paper/p1_side_by_side.json`
(keys `<column>.gated` = headline, `<column>.bic` = sensitivity), `figs/anatomy/paper/tab_side_by_side.{md,tex}`.
STEP RULE (user, 2026-11-03): a step = the step model beats the ramp by BIC AND the fitted F1 loss at the step is >= 0.10
(anat_common.GATE / gate_steps; the A2 taxonomy's pre-registered gate, so A1 and A2 describe the same 83 / 19 apps). The earlier
BIC-only rule counted 17 TLS steps < 0.10 (2 upward: soundcloud, nvidiagfe-services) and on QUIC whatsapp (upward) and instagram;
it stays as a sensitivity row. CIs: changepoint-week cluster bootstrap (co-timed steps resampled together) and app bootstrap.

| | TLS 2022 | TLS w/o 22 Jun artifact steps (A9; 15 exposed apps, wk 25-26) | QUIC 2024-25 | QUIC w/o 17 Feb (2025-W08) |
|---|---|---|---|---|
| apps eligible / degraded | 174 / 137 | 159 / 122 | 50 / 23 | 35 / 8 |
| total lost F1 (sum of drops, degraded apps) | 68.9 | 60.0 | 8.5 | 3.5 |
| step apps | 83 | 68 | 19 | 4 |
| step fraction [cluster CI] (app CI) | 61% [45, 72] ([52, 69]) | 56% [39, 67] | 83% [25, 97] ([65, 96]) | 50% (4 of 8) |
| share of lost F1 in steps [cluster CI] (app CI) | 70% [56, 80] ([62, 78]) | 66% [50, 77] | 79% [20, 97] ([57, 97]) | 48% [11, 89] |
| shuffled-week control: step fraction (p95; p) | 9% (13%; p 0.001) | 9% (p 0.001) | 11% (22%; p 0.001) | 10% (25%; p 0.005) |
| step fraction across THR 0.10-0.25 | 55-69% | 50-64% | 77-84% | 50-53% |
| distinct jump weeks / largest one-week share | 24 / 14% (2022-W26, 12 apps) | 24 / 10% | 4 / 79% (2025-W08, 15 of 19) | 3 / 50% |
| median 10-90% width, step apps (weeks) | 1.7 | 1.7 | < 1 (below weekly resolution) | 0.85 |
| sensitivity, BIC rule: step apps / fraction / share of lost F1 | 100 / 73% / 76% | 82 / 69% / 73% | 21 / 91% / 89% | 6 / 75% / 73% |
| sensitivity, BIC rule: shuffled-week control | 28% | 28% | 30% | 30% |

Notes:
- p = (1 + #perms with step fraction >= observed) / 1001; 0.001 is the floor at 1000 permutations. The null uses the same rule.
- Cluster CI: step apps sharing a changepoint week form one cluster, other degraded apps are singletons. QUIC's 15 W08 apps are one
  event, so QUIC is best quoted as counts ("19 of 23 degraded apps step; 15 of the 19 in one week").
- Width: weekly points cannot resolve a 10-90% width below one week (the logistic fit then sends it to ~0; QUIC's 0.12 is that
  artifact). Say "within one weekly interval" for QUIC; TLS 1.7 wk = "typically within two weeks".
- The 'w/o' columns remove the cluster's step apps under each rule (TLS gated: 20 apps; BIC: 24); degraded counts differ.
- Specificity against ramps (reviewer, BIC rule): a ramp null (fitted ramp + permuted residuals) gives false-step rates of 14.5% (TLS)
  and 8.6% (QUIC); the gate lowers these further.
- QUIC w/o 17 Feb has only 8 degraded apps: quote "4 of the remaining 8".
- Robustness panels under the paper rule (`scripts/anatomy/p9_robustness.py`, job 1121078, 1000 permutations ->
  `results/anatomy/paper/p9_robustness.json`, `figs/anatomy/paper/tab_robustness.md`): FS-Net backbone 60% [45, 71] step, 68% of lost
  F1 (88 of 146 degraded; control 10%); week-1 source without the week-10 break apps 60% [46, 71], 66% (56 of 94; control 9%). BIC-only
  rule: 68% / 71% on both (= A3's earlier rows). The week-1 source over weeks 17-52 only (46% gated / 87% BIC) is not comparable: its
  week-1 reference charges the weeks 1-16 losses (incl. the week-10 break) to the window; keep it out of the paper.
- Tor WF (onset only, 6 snapshots): 52 of 102 sites drop at the 0.15 cutoff; first drops at day 30 (5), 90 (21), 150 (16), 270 (10); 50 never drop; `results/anatomy/b2_wf_onset.md`.

Abstract-relevant: "61% of degraded applications on TLS and 83% (19 of 23) on QUIC lose accuracy in an abrupt step, typically within
two weeks; on TLS these steps carry 70% of the lost F1 (QUIC 79%)". CAVEAT: "the aggregate decline is smooth" is true for TLS only;
QUIC's aggregate macro-F1 itself steps on 17 Feb (0.600 W07 -> 0.500 W08).
- QUIC robustness, model trained on 2024-W33 (eight weeks before the main source; p9 'QUIC-W33', 2026-11-10; jobs 1168758-62):
  50 eligible / 43 degraded, 32 step: 74% [cluster CI 39, 89], 82% [49, 93] of the lost F1; shuffled 7% (p 0.001); BIC-only 91%;
  9 distinct jump weeks, the largest 2025-W08 (15 apps); median width 1.3 weeks. TLS panels unchanged by the rerun.
- QUIC main model is under-trained (2026-11-10): 10 more epochs on its own training rows (lr 1e-4, no target data; b6 --no_target)
  raise its source-week test macro-F1 0.632 -> 0.745 (accuracy 0.856 -> 0.902). Anatomy with this better model (p9 'QUIC-W41-ft'):
  31 of 50 degraded, 25 step: 81% [25, 94], 79% [23, 95] of the lost F1; shuffled 11% (p 0.001); 6 distinct weeks, 19 apps in
  2025-W08. The QUIC anatomy holds. Caveat for repair/adaptation baselines: see A5, R4.


- FS-Net vs mm-CESNET-v2 step overlap (TLS week-16, all apps, gated rule; p9_robustness.py key FS-w16.overlap_with_MM, job 1201626, 2026-11-14): mm-CESNET-v2 83 step apps, FS-Net 88, both 62 (75% of mm-CESNET-v2's); of these 46 within +-1 week (38 same week). Paper S4-6: 'most of its steps fall on the same applications, in the same weeks'.

## A2. Cause taxonomy, TLS next to QUIC (STEP 2.2)
QUIC numbers in this section: superseded 2026-11-13, see QS.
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

- Class shares are shares of the F1 lost by the gated step apps (TLS 83 apps, 48.4 of the 68.9 F1 lost by all 137 degraded apps;
  review 2026-11-03). TLS "client update + endpoint move + mixed" = 9 apps, 15% of the F1 lost in steps = 10.5% of all lost F1;
  "same client and endpoint" 47% of step loss = 33% of all. Abstract wording must say "of the F1 lost in steps".
- TLS: 61% of apps keep their class across 13 threshold variants; 5 of 9 known cases match (A2, `a2_taxonomy.json` stability/known_cases).
- TLS without the 22 June artifact steps (exposed apps, weeks 25-26; 68 step apps; 2026-11-09, A9): same client and endpoint 25 (45%),
  collateral 28 (28%), client + endpoint + mixed 9 (18%), unexplained 5 (6%), insufficient 1 (3%). Unexposed apps only (31): 36% / 25% /
  22% / 10% / 6%: the same-client-and-endpoint class shrinks without exposed apps. (Earlier 'w/o weeks 25-26' version: 48% / 26% / 16.7%.)
- QUIC client = sorted TLS-extension fingerprint (~213 values/week; QUIC user agents are almost always empty) -> coarse; no same-client test (no client IPs).
- "Loss on full handshakes" alone is weak evidence when most flows are full handshakes; the contrast is the recall drop on full vs resumed handshakes (last column).
- Collateral is not label shift (TLS): volume explains 13-14%; an oracle prior lifts collateral precision only 0.58 -> 0.63 (`a5_collateral_decomp`, ANATOMY_RESULTS.md 3b).

- QUIC same-ASN co-jump (p6, 2026-11-10; 19 gated step apps, dominant DST_ASN from the taxonomy cache): 1.03x chance (p 0.41);
  without 2025-W08 (4 apps) 1.98x (p 0.50). Uninformative: 15 of 19 jumps share one week, so permuted weeks coincide too (null
  same-week rate 0.62). QUIC's shared-infrastructure evidence is the mechanism (A3: only Google's full handshakes changed).

A2r. Ramp apps, long window (2026-11-14; POST-HOC, A2 rules and parameters unchanged). Script `scripts/anatomy/a2b_posthoc.py
--ramp_long` (job 1201091) -> `results/anatomy/paper/p2_ramp_long.json`. Ramp = degraded and not a step under the paper rule (BIC + gate):
TLS week-16 model without the 22 June artifact steps (54 of 122 degraded; asserted = p1 TLS_wo_cluster), QUIC source_final (5 of 33;
= p1 QUIC). Windows: TLS weeks 17-19 vs 50-52; QUIC 2024-W42/W43/W45 vs 2025-W20/W21/W22. Same eval rows and models as A2 / QS2 A2.
Enough flows (>= 100 in both windows): TLS 52 of 54 (cesnet-login, uzis-api insufficient), QUIC 5 of 5. Share of the ramp apps' lost
F1 (sum of drops TLS 20.5, QUIC 2.2) vs the step apps (A2 TLS w/o 22 Jun; QS2 A2):
| class | TLS ramp (n) | TLS step | QUIC ramp (n) | QUIC step |
|---|---|---|---|---|
| same client and endpoint | 22% (12) | 45% | 52% (3) | 49% |
| collateral | 39% (24) | 28% | 48% (2) | 23% |
| client update + endpoint move + mixed | 34% (8 / 2 / 4) | 18% | 0 | 15% |
| unexplained / insufficient | 2% / 4% | 6% / 3% | 0 | 0 / 13% |
TLS ramps: client update and server move carry about twice the steps' share, same clients and servers half; QUIC's five ramps
(connectad, facebook-rupload, whatsapp same; google-recaptcha, instagram collateral) are too few for shares. Supersedes A2b part 3
(BIC-only ramps, 37 apps) for the paper.

## A3. The 17 Feb 2025 event (STEP 2.3)
QUIC numbers in this section: superseded 2026-11-13, see QS.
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
- Apps on the same servers that did NOT jump in W08 (AS15169): youtube, google-services, dns-doh (source F1 0.82-0.90; drop 0.05-0.14);
  weaker cases google-drive, google-translate (source F1 0.23 / 0.31). Not counted (review 2026-11-03): google-imasdk (source F1 0.13)
  and google-conncheck, chrome-remotedesktop, google-colab (source F1 0.00, < 30 full-handshake flows) cannot degrade by > 0.15
  by construction. (+ google-hangouts/-safebrowsing W06, google-pay W51, google-recaptcha ramp W47: degraded in other weeks.) Most of their flights shrank too (e.g. dns-doh -738 B, youtube -470 B) and full-handshake recall fell
  (youtube 0.92 -> 0.65, google-services 0.85 -> 0.56), but F1 held (unchanged resumed sessions, large volume). spotify and snapchat
  (on Google's network, own TLS termination) unchanged (+7 / -1 B); discord on Cloudflare unchanged (+14 B).
- Cause unconfirmed; consistent with a shorter server handshake flight in full handshakes (e.g. a shorter certificate chain).
- WHY (2026-11-03; `scripts/anatomy/p8_feb17_why.py` -> `results/anatomy/paper/p8_feb17_why.json`, `figs/anatomy/paper/tab_feb17_why.md`,
  `fig_feb17_hourly.png`; all W07 + W08 test flows, 2.35M):
  - Timing: a step on Mon 17 Feb 2025 at 09:00 UTC (first daytime hour below the midpoint of the pre/post daytime medians 6,159 /
    5,298 B; p8 job 1127672); 7 of the 8 busiest shrinking Google SNIs switch in that hour (www.youtube.com,
    google.com, calendar.google.com, googleads.g.doubleclick.net, youtubei.googleapis.com, two analytics hosts; www.google.com 05:00).
  - What changed: AS15169 full handshakes, median server flight 6,163 -> 5,404 B; the main modes move 8,000 -> 6,700 and 6,100 ->
    4,700 B (~1.3-1.4 kB, about one certificate). 80 of the 121 Google-served SNIs with a visible flight shrank (median -820 B,
    IQR -1,085 to -728); most of the rest are other tenants on Google's network that terminate TLS themselves (snapchat, spotify,
    ...) or sit at the 10-packet ceiling. Unchanged: resumed handshakes (no certificate; 2,358 -> 2,360 B), Cloudflare (4,882 ->
    4,872 B), client bytes (2,478 -> 2,512 B), QUIC versions (99.9% v1 both weeks).
  - Mechanism in the model's input: the server's first flight is one datagram shorter. Packet 7 of a full handshake was a server
    packet in 94% of the jumper apps' flows before, 58% after; mean server packets among the first 10: 5.98 -> 5.61. The largest
    input shifts (standardized mean difference) are dir7 +0.95, size6 -0.60, size7 -0.49, all ~0 on resumed handshakes.
  - Same-app natural experiment by SNI (review 2026-11-05: quote the within-app pairs; the pooled "unchanged" group, 0.80 -> 0.58,
    is a mix-of-apps effect dominated by google-usercontent at the 10-packet ceiling): google-ads, SNIs that changed 0.94 -> 0.46
    (50,782 flows after) vs SNIs that did not 0.95 -> 0.90 (347); google-authentication 0.63 -> 0.26 (5,519) vs 0.74 -> 0.71 (1,912).
    Pooled, flows to changed SNIs 0.82 -> 0.42. Splitting by flow size instead is confounded (the change is the packet ORDER).
  - Client mix ruled out (reviewer checks, scratchpad review2/c8-c11, not a repo output): client fingerprint (FP_EXT) mix TVD 0.069
    pre vs post; reweighting post flows to the pre fingerprint mix leaves the median at 5,408 B (raw 5,404; pre 6,163); in 833
    SNI x fingerprint cells (>= 100 flows each period) 81% shrank by >= 100 B (median -1,254 B); Chrome-style (GREASE) flights shrank
    6,960 -> 5,994 B. Note: 22% of Google "full" flows (one non-GREASE fingerprint) carry ~no server bytes in 10 packets (the 0-B
    mode); unchanged, it only dilutes medians.
  - Interpretation: a server-side change to the certificate flight of Google's front ends (resumed handshakes, which carry no
    certificate, are unchanged; key-exchange changes would affect both). Google Trust Services documents an optional shorter chain
    without the GlobalSign cross-sign (pki.goog "March 2025 - Alternate Chains Update"); no public note of a 17 Feb switch was found,
    so "consistent with a shorter certificate chain" is the strongest claim.
  - Robust to client interleaving (server-only packet sequence, client packets ignored; p8 section 7): leading full-size (>= 1,000 B)
    server datagrams, median 5 -> 4; the core 4/5/6 datagrams (44/12/26%) -> 3/4/5 (43/11/31%) is an exact one-datagram shift
    (flows with >= 9 fall 15.7% -> 3.3%, so the mean drop is 1.17, not 1.0); handshake flight median 6,176 -> 5,404 B, modes 8,000 -> 6,700 and 5,700 -> 4,400 B; resumed
    handshakes 1.11 -> 1.10. So the server sends one ~1.2 kB datagram less, not just a different interleaving.
  - External check, MAWI samplepoint-F (WIDE, Japan; transit to NTT AS2914 + BBIX; daily 05:00 UTC trace, first 2 GiB = ~4 min/day,
    10-21 Feb 2025; scripts/anatomy/m1_mawi_*.py -> results/anatomy/mawi/m1_mawi_flight.{json,md}, figs/anatomy/mawi/): NO such
    step. Google-like servers (8-byte server CIDs, token reuse; heaviest IPv6 /32 + IPv4 /15 per day, 47-59% of QUIC flows with a
    reply) keep the same full-handshake flight values (modes ~7,56x / 8,07x / 9,27x B; main mode 8,07x B = CESNET's pre-change
    8,073 B) before and after; combined median change -10 B [-55, -5]; only an IPv4-group reweighting from 18 Feb (-306 B median,
    no mode moves). Resumed and Cloudflare-like flights flat. So the 17 Feb change was regional: it reached the Google front ends
    serving CESNET (Europe) but not those serving the MAWI link by 21 Feb. Caveats: one 4-min window per day, operator-level groups.

Abstract implication: "one change to Google's and Cloudflare's handshakes accounts for 15 of 21 jumps" is NOT supported. Supported:
"15 of 21 QUIC jumps fall in one week; 12 of them are Google services whose servers' full-handshake reply shrank on 17 Feb 2025".
TLS counterpart (a10, 10,000 permutations): step apps sharing a dominant DST_ASN co-jump in the same week 1.85x more than chance (p 0.004);
2.64x without weeks 25-26 (p 0.0003) (`results/anatomy/a10_tls_asn_cojump.md`); robustness variants 1.56-3.28x in A0 (p6_cojump).
ASN is a coarse proxy for shared infrastructure.

## A3c. Google 2025-W08: what in the input changed (p18)
Script: `scripts/anatomy/p18_google_input.py` (extract: jobs 1203112-1203119, cpu-killable; analyze: job 1203267, killable GPU) ->
`results/anatomy/paper/p18_google_input.json`, `figs/anatomy/paper/fig_google_input.png`; cache `results/anatomy/p18_cache/`.
Model source_final (QS2) everywhere; predictions on the cached rows equal infer_source_final (W07, W08: 1.000). Rows: the 18 p13
jumper apps, AS15169, full handshakes (no PSK). TRAIN = 2024-W41 rows the model was fit on (labelled train rows minus the seeded
validation rows; n_fit checked against split.json), 797,770 flows; PRE = 2025-W06+W07 test (488,708); POST = W08+W09 test (537,873).
Flight = server-only packet sequence: full datagrams = leading server datagrams of the connection's first server datagram size
(+-2 B; 1,200 B on 53% of TRAIN, 86% of POST connections); last datagram = the next, partial one (its size = flight length mod
datagram size). Readable in 96-98% of flows.
- What moved: per app, the flight shrank by a median 1,344.5 B (= one 1,200 B datagram + 144 B). So the count of full datagrams fell
  by one AND the last datagram's size changed (POST main mode 725 B, 29% of 1,200-B flows; TRAIN/PRE modes 875 / 850 / 1,175 B).
- The count is NOT new (author's point confirmed): app x datagram size x count combination seen >= 20 times for the same app in
  TRAIN: POST 99.7% of flows. The mean count rose from 4.52 (TRAIN) to 5.63 (PRE) with no recall loss because the client mix moved to
  1,200-B datagrams (53% -> 74%), not because an app's flight changed: per-app median flight on 1,200-B connections, TRAIN -> PRE
  within +-111 B for 17 of 18 apps (google-play +2,089 B, a move between two modes both present in TRAIN); PRE -> POST -1,341 to
  -1,449 B for all 18.
- The last datagram size IS new for the app: same app x datagram size x last-datagram size (25-B bin) seen >= 20 times in TRAIN:
  2024-W41 test 99.0%, 2025-W03 99.2%, PRE 98.9%, POST 34.5% (seen only for other apps 57.4%, never 8.0%; thresholds 1 / 100:
  POST 54.8% / 32.6%). POST recall by group: seen for own app 0.68 (n 181,940), only other apps 0.32 (302,924), never 0.55 (42,440).
  Misclassified "other apps only" flows go to the app that owned that size in TRAIN 62% of the time (chance 24%; n 206,461).
  Resumed handshakes (control): 99.0% seen in POST.
- Interventions (uniform random POST flows, each given ONE part of a matched donor's input: same app + SNI + FP_EXT for 97%, else
  app + SNI, else app; recall, n ~29,400 each; share = (swap - none) / (all inputs - none)):
  | input part replaced | POST<-TRAIN | share | POST<-PRE | share |
  |---|---|---|---|---|
  | nothing | 0.461 | - | 0.465 | - |
  | flow statistics (44) | 0.462 | 0% | 0.463 | 0% |
  | IPT (30) | 0.390 | -14% | 0.394 | -15% |
  | +1 full datagram (count to donor's, last size kept) | 0.489 | 6% | 0.504 | 8% |
  | packets after the flight | 0.530 | 14% | 0.510 | 10% |
  | last datagram size only | 0.862 | 79% | 0.884 | 90% |
  | count + last size | 0.864 | 80% | 0.896 | 92% |
  | whole server flight (donor packets up to its last datagram) | 0.893 | 86% | 0.905 | 94% |
  | size+direction, packets 1-10 | 0.833 | 74% | 0.836 | 79% |
  | all inputs | 0.965 | 100% | 0.932 | 100% |
  Donor-free: last size + 144 B 0.861 (79%); - 144 B 0.480 (4%). Every app gains from the last-size swap (e.g. calendar 0.04 -> 0.82,
  n 3,588; google-ads 0.60 -> 0.90, 6,550; youtube 0.64 -> 0.92, 7,764).
  Reverse (post values into old flows; share of the loss that all post inputs cause): TRAIN 0.969 -> last size 0.708 (64%), count
  0.946 (6%), whole flight 0.648 (79%), after-flight 0.900 (17%); PRE 0.928 -> last size 0.626 (70%), count 0.924 (1%).
- Controls: swap artifact, POST donors into POST flows: last size 0.461 vs 0.460 none. Non-step pair W03 <- W02: 0.931 none, last
  size 0.901, whole flight 0.916, count 0.927 (swap cost <= 0.03). PRE <- TRAIN (count differs, no step): 0.927 none, 0.887 last size.
  Cloudflare full (n 4,373, labelled apps): every swap within 0.968 +- 0.015. Google resumed: none 0.917; swapping the last datagram
  costs ~0.12 in EVERY pair including same-period (0.791 POST<-POST, 0.797 POST<-PRE, 0.806 W03<-W02), so no period effect.
- Where the errors go (POST): calendar -> gstatic 62%; ads -> youtube 45%; youtube -> ads 47% / gstatic 39%; authentication,
  autofill, imasdk, photos, safebrowsing -> ads 77-96%; usercontent -> calendar 42%.
- Reading: the static model separates Google apps largely by the size of the last, partial datagram of the server's certificate
  flight. On 17 Feb that size moved by 144 B for every app (the flight lost ~1,344 B), onto sizes that in training belonged to other
  Google apps or to none; restoring that one value returns 79-90% of the lost recall; the extra full-size datagram returns 6-8%.
  Caveats: interventions edit sizes only (flow statistics left as recorded, they have no effect); the resumed control cannot test the
  last-datagram swap cleanly (its own swap cost is 0.12); owners counted among the 18 jumper apps only.

## A4. Per-dataset F1-over-time figure (STEP 2.4; QUIC redrawn on source_final 2026-11-15, N15)
Script: `scripts/anatomy/p4_fig_jumps.py` -> `figs/anatomy/paper/fig_jumps.png` (TLS and QUIC panels, PNG only), values in
`results/anatomy/paper/p4_fig_jumps.json`. Gray = all-apps macro-F1 per week; dashed = the e4 step fit. Every shown app is a
gated step (asserted in the script). openx removed (not degraded on source_final, A7b); old figure archived
(archive/figs/anatomy/paper/fig_jumps.2026-11-15_with_openx.png).
| QUIC | google-pay | 2024-W51 | 0.86 -> 0.53 | 0.41 |
| QUIC | google-hangouts | 2025-W06 | 0.88 -> 0.31 | 0.85 |
| QUIC | google-calendar | 2025-W08 | 0.92 -> 0.04 | 0.90 |
| QUIC | uber | 2025-W14 | 0.62 -> 0.26 | 0.55 |
(TLS rows unchanged: adobe-notifications W22, docker-registry W27, adobe-updater W35, firefox-settings W44; all gated, none an A9 W25-26 artifact step.)
(Previous A4 header and rows below are superseded for QUIC.)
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

TLS apps avoid the weeks 25-26 cluster; docker-registry, adobe-updater and firefox-settings have validated case studies in docs/drift_case_studies/ (c_*.md).

## A5. A1: unsupervised adaptation and apps that never changed (STEP 2.5)
QUIC numbers in this section: superseded 2026-11-13, see QS.
Source: scripts/anatomy/p5_a1_paper.py (runs a1_adaptation_damage.py unchanged, output redirected) -> results/anatomy/paper/
a1_tls_v2.{json,md}, p5_a1_quic.json; table figs/anatomy/paper/tab_a1.{md,tex}. Updated 2026-11-02 (job 1116793).
Groups from the static fits: never changed = eligible app with drop <= 0.15; jumped = step apps (gated step rule since 3 Nov),
weeks at/after the changepoint; degraded apps without a qualifying step form the non-step group.
dF1 = method minus static on the same rows, per app-week (Ntrue >= 30), FQ = weeks 41-52; 95% app-cluster bootstrap CI.

TLS (Proteus MM now 35 of 36 forward weeks; week 17 diverged twice, a reported failure):
- Never-changed apps lose F1 under every method on both backbones (FQ mean dF1). MM: AdaBN -0.020 [-0.028, -0.014],
  TENT -0.025, self-training -0.026, UniAlign -0.052, CoTTA -0.110, Proteus -0.176 [-0.235, -0.123], DroidEvolver++ -0.688;
  label-free DANN -0.013 [-0.023, -0.005]. FS-Net: AdaBN -0.010 ... DroidEvolver++ -0.696; the only CI reaching above 0 is
  FS-Net UniAlign -0.020 [-0.052, +0.005].
- Share of never-changed app-weeks helped (dF1 > 0.05): 0.000-0.009 MM, 0.000-0.045 FS-Net.
- Best net FQ gain: label-free DANN (MM) +0.020 macro-F1, with +0.053 [+0.026, +0.083] on jumped apps after the jump (gated step
  rule, job 1118177; +0.042 under the BIC-only rule); next AdaBN (MM) +0.005;
  every other method <= 0. The table omits the two "DANN as-run" reference rows (checkpoint chosen on the scored rows): MM +0.014,
  FS-Net +0.014 FQ; both also harm never-changed apps (-0.021 / -0.024). Say so if the paper reports DANN as run.
- Share of all F1 losses that falls on never-changed apps: FQ 0.12-0.34, year 0.09-0.30 (Proteus MM is the max, FS-Net UniAlign
  the year min).
- Change vs the old A1 (results/anatomy/tables_a1_compact.md, Proteus 23/36 weeks): Proteus MM FQ -0.057 -> -0.065, never
  changed -0.169 -> -0.176. Other point values unchanged; a few CI ends move by 0.01 (bootstrap draws shift with the row set).

QUIC (MM, source 2024-W41, 30 forward weeks, FQ = last 12 used weeks 2025-W10..W22; groups (gated step rule, job 1118177): 27
never changed, 19 jumped, 4 degraded without a step; jobs 1116796/1116797 + p5 --skip_tls 1117240; method rows = static rows, per-class counts checked equal in all 30 weeks):
- AdaBN (bs256): FQ +0.0005 macro-F1; never changed -0.004 [-0.011, +0.002] (helped 0.003, harmed 0.041 of app-weeks);
  jumped after the jump +0.009 [-0.03, +0.05] (gated step rule). A near no-op: no gain anywhere, harm not significant.
- TENT (bs64): FQ -0.071; never changed -0.042 [-0.070, -0.018] (harmed 0.27, helped 0.006); jumped after the jump -0.077 (gated);
  ramp apps -0.27. Year: -0.123.
- Share of all F1 losses on never-changed apps: FQ 0.24-0.26, year 0.28-0.32.

QUIC DANN (2026-11-10; b6_dann_quic.py: label-free, the 2024-W41 source fine-tuned per final-quarter week with the TLS DANN loss,
lambda 1.0, GRL 0.1, gamma 10, lr 1e-4, 10 epochs, last epoch; job 1168908; p5 'DANN ...'): vs the frozen model +0.092 macro-F1,
never changed +0.100 [+0.028, +0.193]. CONFOUND (as TLS week 1): fine-tuning on source rows only (no target) gives +0.083, never
changed +0.096; the main QUIC model is under-trained (A1). DANN vs that source-only model (p5 'vs_trained_longer'): +0.009
macro-F1; never changed +0.004 [-0.021, +0.032], jumped after the jump +0.016 [-0.014, +0.052], ramp +0.022. So the alignment
adds ~0.01 (TLS DANN +0.02): the conclusion holds. lambda-0 control (job 1169782: target batches, no adversarial loss): +0.091
vs frozen, +0.008 vs the source-only model (never changed +0.003 [-0.023, +0.027]) = DANN within 0.001: the adversarial loss adds
~0; the small +0.008 comes from target-week batches passing through BatchNorm (AdaBN-like statistics).

Abstract C4 (TLS, checked 2026-11-02): "no method we test helps applications that never changed" OK (every mean < 0; helped
share <= 0.045); "the best gains only 0.02 macro-F1" OK (DANN +0.020). Brief/paper text "-0.17 (Proteus)" -> -0.18 on MM;
"unchanged apps carry 9-34% of the total damage" OK only with 9% = year value; FQ range is 12-34%.
Abstract C4 (QUIC, checked 2026-11-03): OK. Neither method helps never-changed apps (AdaBN -0.004, CI includes 0; TENT -0.042);
best QUIC gain +0.0005 (AdaBN). Precise form: "no method helps apps that never changed; the best gains 0.02 macro-F1 (TLS) and
nothing on QUIC". Loss share over both datasets: FQ 12-34%, year 9-32%.

## A6. MAWI, operator-level steps vs ramps (external, unlabeled; user request 2026-11-04)
Script: `scripts/anatomy/m2_mawi_steps.py` (job 1124477; data from m1_mawi_*) -> `results/anatomy/mawi/m2_mawi_steps.{json,md}`,
`figs/anatomy/mawi/fig_m2_{counts,series,injection,prefix_full}.png`. 39 weekly samplepoint-F traces (Wednesdays, 2 Oct 2024 - 25 Jun
2025, ~4-min prefix each); groups by day-invariant traits only (QUIC server CID length 8 / 20 / other x IPv4/6, TCP/443 x IPv4/6);
47 (group, feature) series; distance = debiased TVD to weeks 1-3; changed = shuffled-week p < 0.01 and size >= gate; step = BIC + gate.
- 19 of 47 series change: 16 steps, 3 ramps. 12 of the 16 steps are one event: on 5 Mar 2025 (one series 26 Feb) the Google-like
  8-byte-CID QUIC group falls to 0.08-0.11x its weekly flows on the link (routing / composition, not a protocol change).
- Before that event (fit on the earlier weeks): 15 series change, 9 ramps and 6 steps; the 8-byte-CID group drifts gradually Oct-Feb
  (e.g. client Initials before the server reply 1 -> 2). Cleanest non-routing step: TCP/IPv4 handshake flight, 5 Feb 2025 (flows 0.97x).
- Cloudflare-like (20-byte CID) series: no change.
- Validation: injection PASS (false change 0.002; material injections detected 0.86; steps called step 0.81; 39-week ramps called
  ramp 0.78; false step on ramps 0.13; conservative: 20% of flows shifted is caught ~25%); shuffled-week null PASS (1.3% at nominal
  1%); prefix vs full FAIL on one of three criteria (group shares within 0.018 and calls agree 0.98, but only 0.84 of feature
  distributions within the week-to-week distance vs 0.9 required); W1 metric / reference weeks 1-5 PASS (0.81 / 0.96 agreement);
  New Year week visible as a one-week transient, no step dated to it PASS.
- Reading: MAWI cannot test per-app decay (no labels, operator-level groups). Operator aggregates on this foreign vantage show both
  gradual drift and routing steps; it neither confirms nor refutes the per-app claim. Use MAWI in the paper only for the 17 Feb
  regional check (A3), and at most as a limitations sentence for (B).

## A5b. Maintenance curve (fig_maintenance; p10 maintenance(), 2026-11-13)
ONE evaluation for every model-level macro-F1 (user, 13 Nov: "the test is always the real test"): the real test split's
evaluation rows (fixed 10% sample = lab_labels_grid.eidx_dense = static npz embedding_indices; never lab data), macro over all
180 apps (absent app = 0), as R1. Weekly retraining = corrected anchor (checkpoint on a 5% split of the training week), weeks
41-52 only; the old full-year weekly_retrain_diagonal (checkpoint picked on the test week, 0.941 all rows / present apps) is
not used. Mean of weeks 41-52 (TLS): static 0.625, weekly retraining 0.916, AdaBN 0.628, TENT 0.595, CoTTA 0.557,
self-training 0.602, UniAlign 0.559, DroidEvolver++ 0.154, Proteus 0.567, DANN (last epoch) 0.646 (= R1 anchors and the
fig_repair DANN line). QUIC panel: see QS (pool rows).

## A5c. QUIC unsupervised methods, full year (2026-11-13; p14_quic_uda.py, p15_quic_neverchanged.py)
SUPERSEDED 2026-11-14 (source dann_srconly was under-trained): see QS2 for every number; recipes below still apply (all start from source_final).
Source: scripts/anatomy/b7_uda_quic.py (CoTTA, self-training, Proteus, DANN fill), b8_unialign_quic.py, b9_droidevolver_quic.py ->
results/anatomy/quic/infer_<method>/; summaries scripts/anatomy/p14_quic_uda.py -> results/anatomy/paper/p14_quic_uda.json (macro-F1)
and p15_quic_neverchanged.py -> results/anatomy/paper/p15_quic_neverchanged.json (never-changed apps). Rows = A5b QUIC rows (repair-pool
rows of each forward week, 50 apps, absent app = 0; 2.42M rows over 30 weeks); start model = SRC_RUN (dann_srconly); zero target
labels. Jobs: GPU 1188674-89 + Proteus fill 1190518-20 + UniAlign control 1192459 (22.5 GPU-h incl. smoke), DE++ 1188690 (CPU),
p14 1192545, p15 1192546. Every method covers all 30 forward weeks.
Last-12-week macro-F1 (dF1 vs static 0.559) / year mean (static 0.651): AdaBN 0.574 (+0.015) / 0.654, TENT 0.496 (-0.063) / 0.552,
CoTTA 0.484 (-0.076) / 0.569, self-training 0.515 (-0.045) / 0.584, UniAlign 0.592 (+0.032) / 0.677, DroidEvolver++ 0.258 (-0.301)
/ 0.386, Proteus 0.389 (-0.170) / 0.536, DANN 0.569 (+0.010) / 0.651.
UniAlign matched control (b8 --alpha 0: same start, lr, 100 epochs, day-balanced batches, label smoothing, ensembling; no
alignment loss): 0.635 (+0.075) / 0.736. So alignment itself costs -0.043 (0.592 vs 0.635); UniAlign's gain over static is extra
source training. CAVEAT: the converged source is still improvable with source rows only (+0.075 last-12 from 100 more epochs at
lr 1e-4 with label smoothing + late-epoch ensembling; control ensemble = epochs 83-95, source val loss 0.279).
Never-changed apps (p15; 19 apps, groups/CI as p5; FQ mean dF1 vs static [app-bootstrap 95% CI], pool rows, 15 apps with
Ntrue >= 30 in the pool): AdaBN -0.021 [-0.041, -0.005], TENT -0.036 [-0.064, -0.016], CoTTA -0.071 [-0.105, -0.041],
self-training -0.014 [-0.036, +0.001], UniAlign +0.021 [-0.005, +0.045], DroidEvolver++ -0.367 [-0.487, -0.257], Proteus -0.160
[-0.259, -0.078], DANN -0.008 [-0.018, +0.001]; UniAlign control +0.043 [+0.018, +0.082] (alignment vs its control -0.022). All
test rows (p5 rows; reproduces p5 AdaBN / TENT / DANN): AdaBN -0.019, TENT -0.050, self-training -0.034, UniAlign +0.011
[-0.024, +0.040], Proteus -0.149, DANN -0.007, control +0.097 [+0.038, +0.178]. Every adaptation method except UniAlign has a
negative never-changed mean; UniAlign's is below its no-alignment control.
Recipe vs TLS (otherwise TLS hyper-parameters; TLS code imported unchanged where possible):
- All: 50 classes; adaptation rows = the week's 50-app test rows in b5's seeded order (TLS: the 10% weekly sample).
- CoTTA: streams only the repair-pool rows (~1/10; all rows ~10 GPU-h); output covers those rows.
- Proteus: adapts on the repair-pool rows, predicts all rows; origin = 10% of the source fit rows; faster batch glue (same
  batches); target-label F1 print dropped; last epoch. No NaN week (TLS week 17 diverged).
- UniAlign: fine-tuned from SRC_RUN at lr 1e-4 (TLS from scratch, 3e-3); 7 day domains of 2024-W41; validation = source
  held-out train rows (TLS: source-week test rows); ran all 100 epochs, ensemble of epochs 1-95 (t_s = 1).
- DroidEvolver++: embeddings of SRC_RUN on the repair-pool rows; reference = 2024-W41 pool rows; covers the pool rows only.
- DANN: b6 unchanged (fine-tuned from source_2024-W41, the matched control of SRC_RUN), 18 new weeks + the 12 earlier ones.

A5e (2026-11-15, night task N25; robust / source-free TTA under A5d: same start models, rows, weeks; default hyperparameters, no target
tuning). Scripts b12_robust_tta_quic.py, b13_robust_tta_tls.py, p23_quic_robust_tta.py (job 1205977) -> results/anatomy/paper/
p23_quic_robust_tta.json; p24_tls_robust_tta.py (job 1205711) -> p24_tls_robust_tta.json. CESNET-QUICEXT-25 last 12 weeks (static 0.655):
LAME 0.619 (never-changed apps -0.020 [-0.034, -0.007]); SAR 0.597 +- 0.003 (3 stream orders; never-changed -0.051, jumped +0.077);
SHOT 0.230 +- 0.003 (3 seeds; matched control 0.630, so the collapse is the adaptation); none above static in any of 30 weeks.
CESNET-TLS-Year22 weeks 41-52 vs static: LAME -0.011, SAR -0.004; never-changed LAME -0.004 [-0.008, -0.001], SAR -0.021. AdaBN/TENT
reproduce existing numbers exactly. ~13 GPU-h. Report: results/reports/workbench/night/N25_robust_tta.md.

## A5d. Validity of every adaptation comparison (2026-11-14; user: "make sure all is valid comparison, including unialign")
Rule: a method's gain counts as adaptation only if it starts from the static model (or has a matched control with the same start,
budget and selection), uses no target labels (training or checkpoint), and is scored on the same rows as static.
TLS (week-16 source; macro on the eval rows of A5b; never-changed on all inference rows, A5):
| method | start model | extra training | target data | labels | checkpoint | control -> result | flag |
|---|---|---|---|---|---|---|---|
| static | cesnet_mm_repro_w16_nw2 (100 ep x 10% rows, lr 3e-3) | - | - | week 16 | best val, week-16 test 10% | - | - |
| AdaBN / TENT / CoTTA | static ckpt, reset per week | none on source (TENT/CoTTA: BN-affine / EMA steps on target batches) | unlabeled stream | none | none | static is the control | OK |
| self-training | static ckpt | 3 epochs fine-tune on pseudo-labeled target rows (lr 1e-4) | unlabeled | none | last | same-budget source-only fine-tune (job 1197560): FQ 0.622 vs 0.602 vs static 0.625 | OK: control ~ static |
| UniAlign | FROM SCRATCH (not static) | 100 ep x 10%, lr 3e-3, LS 0.1, 7 day domains, ensembling | none | week 16 | ensemble by val loss on week-16 test rows (source week) | alpha-0 run (job 1192625; from scratch, same recipe, no alignment): FQ 0.591 vs UniAlign 0.559 vs static 0.625 (eval rows) | FLAG: start differs; the from-scratch recipe alone is -0.034 vs static and alignment a further -0.033 |
| DroidEvolver++ | own linear pool on static's frozen embeddings (eval rows) | 3 init epochs on week 16 + pseudo-label updates | unlabeled stream | week 16 | none | frozen pool, no updates: FQ 0.572 vs DE++ 0.157 vs static 0.634 (same rows) | OK: collapse is the updates; pool start is 0.06 below static |
| Proteus | static ckpt | 100 ep/week, Adam 1e-3, origin = week-16 labeled rows + target losses | unlabeled | week 16 | last epoch (metrics=None) | same-steps source-only: NOT RUN | missing control |
| DANN (last epoch) | FROM SCRATCH per target week | 50 ep x 10%, lr 3e-3, lambda 1 | unlabeled target week | week 16 | last epoch ("as run" = best on target test rows: REF ONLY, excluded) | lambda-0 per week: NOT RUN for week 16 (~70 GPU-h; week-1 lambda-0 control: alignment +0.058 of +0.067) | different start / budget / selection from static |
QUIC (source_final for every method; pool rows; last 12 weeks; static 0.655):
| method | start | extra training | target data | labels | checkpoint | matched control -> result | flag |
|---|---|---|---|---|---|---|---|
| AdaBN / TENT / CoTTA | source_final, reset per week | none on source | unlabeled stream | none | none | static | OK (TENT -0.256, CoTTA -0.270) |
| self-training | source_final | 3 ep on pseudo-labeled target rows | unlabeled | none | last | same rows count, labeled source rows: 0.654 (~ static) | OK: -0.020 is adaptation |
| UniAlign | source_final | 100 ep, LS, day domains, ensembling | none | source | ensemble by source val loss | alpha 0: 0.653 (~ static) | OK: alignment -0.001 |
| DroidEvolver++ | own pool on source_final embeddings | 3 init ep + updates | unlabeled stream | source | none | frozen pool 0.632 | OK: updates -0.266 |
| Proteus | source_final | 100 ep/week, lr 1e-3 | unlabeled | source | last epoch | same steps, source only: 0.590 | OK: adaptation -0.227 beyond the training |
| DANN | source_final (b6 now uses SRC_RUN) | 10 ep, lambda 1 | unlabeled week | source | last epoch | lambda 0: 0.643; no target: 0.630 | OK: adversarial loss -0.005 vs lambda 0 |
TLS self-training control (run 2026-11-14, `netttt_selftrain.py --control_source`): eval-row FQ 0.622 vs self-training 0.602 vs
static 0.625: control ~ static, the loss is adaptation (TLS row above: control now RUN).

## A8. Traffic change vs app-mix change (decomposition, TLS week-16 model; re-derived 2026-11-07) + week-10 synchrony
QUIC numbers in this section: superseded 2026-11-13, see QS.
Script `scripts/anatomy/p11_decomp.py` -> `results/anatomy/paper/p11_decomp.json`; figure `fig_decomp.png` (p10). Weeks 17-52, all
flows of the stored predictions (results/inference/cesnet_mm_repro_w16_vanilla). Traffic change only = week t's per-class confusion
at the week-16 class mix; app-mix change only = week-16 confusion at week t's mix; x1e4 = mix shift amplified, clipped, renormalized
(scored on the 78-105 classes left with traffic). Synthetic curves vs week 16 on the same classes (176-180 present in both weeks).

| change vs week 16 | macro-F1 (week 16: 0.933) | accuracy (0.961) | volume-weighted F1 (0.961) |
|---|---|---|---|
| real, final-quarter mean / max drop | 0.294 / 0.340 | 0.193 / 0.226 | 0.206 / 0.242 |
| traffic change only | 0.290 / 0.315 | 0.200 / 0.224 | 0.213 / 0.240 |
| app-mix change only, max abs deviation | 0.015 | 0.005 (0.0045) | 0.004 |
| app-mix change x1e4, final-quarter mean / max drop | 0.031 / 0.051 | 0.010 / 0.023 | 0.010 / 0.022 |

- Paper text (E, Sec. decompose) checked: "mix-only within 0.005 of its reference under accuracy and volume-weighted F1" OK (0.0045,
  0.0043); "real and feature-only fall by at least 0.19 under both metrics" OK (final-quarter mean, min 0.193); "x10^4 comes nowhere
  near" OK (0.031 vs 0.294 macro-F1). Under macro-F1 the mix-only curve stays within 0.015 (do not write 0.005 for macro-F1).
- Cache check: the shipped figure's feature-only and mix-only macro-F1 are reproduced exactly (max |diff| 3e-16). Its real curve
  divides by all 180 classes (absent apps count as F1 0), up to 0.017 low in weeks with absent apps; p11 uses the apps present
  (= sklearn). Use fig_decomp.png (p10) instead of fig_combined_penalties_ref16_f1acc_v2.png.
- QUIC (2026-11-10; p11 'quic', source 2024-W41, 30 forward weeks, final quarter = fq_weeks.json): macro-F1 0.632 at the source;
  final-quarter drop observed 0.149, traffic change only 0.143, app-mix change only 0.023 (max |dev| 0.026), x1e4 0.025; accuracy
  0.130 / 0.167 / -0.015. Same conclusion as TLS: the decay is traffic change, not app-mix change. fig_decomp = TLS + QUIC panels.
- Week-10 exporter change (week-1 model, weeks 2-52, results/inference_repro/week_1_vanilla; JSON key w1; 2026-11-07): across the
  event (weeks 10-12 minus 7-9) macro-F1 falls 0.215, traffic change only 0.208, app-mix change only 0.002 (accuracy 0.165 / 0.171 /
  0.000). Synchrony: 173 of 175 apps (99%) lose F1 and 62% lose >= 0.10 (median drop 0.16) across the week-10 boundary (3 weeks
  before vs after, >= 30 flows in all 6), vs median 7% (max 19%) losing >= 0.10 and median 55% (max 78%) losing any at the 41
  boundaries whose window does not contain week 10. Supports the appendix "every application is affected in the same week" (write
  "nearly every": 99% lose F1, 62% lose >= 0.10) and "attributes the drop almost entirely to feature drift".

## A9. The 22 June 2022 measurement artifact (dataset author's note, Nov 2026; checked on our data 2026-11-09)
Cause (author): until 22 June 10:38-10:52 UTC three peering links exported flows without packet histograms; curation rebuilt the
histograms from the packet sequence and dropped those flows with PPI_LEN = 30; after the switch, long flows from these links are kept
and short flows with > 2 extra histogram packets are dropped. Export was disabled on one link on 18 Jan, on two at unknown dates
(Feb-Jun). Script `scripts/anatomy/a11_link_artifact.py` -> `results/anatomy/a11_link_artifact.json` (+ a11_ppilen30.npz,
a11_phist_exact.npz; jobs 1159492, 1159548). Aggregates only.
- Timing confirmed: PPI_LEN = 30 share of all flows on 22 June 9.4% (09 UTC), 12.5% (10), 21.4% (11).
- Dates seen in the data (daily PPI_LEN = 30 share of the 62 apps whose share jumps on 22 June): 18 -> 19 Jan 0.22 -> 0.12 (author's
  18 Jan); 28-30 Jan 0.000 (gap); 10 -> 11 Apr 0.085 -> 0.048; 12 -> 13 May 0.066 -> 0.043; 22 Jun 0.04 -> 0.31. 11 Apr and 13 May
  are candidates for the two unknown dates; 13 May (week 19) is inside the TLS window (weeks 17-52).
- Not only selection: rebuilt histograms match the sequence exactly, exported ones do not. Share of PPI_LEN < 30 flows with histogram
  total = PPI_LEN: 0.80 on 21 June -> 0.48 on 23 June (eset-edtd, microsoft-settings, teamviewer-client 1.00 -> 0.00; teams 0.99 ->
  0.21; google-www 0.75 -> 0.74). So the histogram inputs of every flow on those links change on 22 June.
- Exposure per app = that exact-match share 15-21 June minus 23-29 June (~ share of the app's flows on the three links); median 0.28
  over the 174 eligible apps; 114 of 179 apps >= 0.05.
- Anatomy by exposure (TLS, paper rule, THR 0.15): exposure < 0.10 (69 eligible, 53 degraded): 57% step, steps carry 67% of the lost
  F1 (52% / 63% without W25-26 steps); 0.10-0.50: 57% / 67%; >= 0.50: 69% / 76% (58% / 65% without W25-26). Headline 61% / 70% holds
  in the apps the artifact does not touch. 15 of the 20 W25-26 steppers have exposure >= 0.25; google-drive, microsoft-update, eset-ts,
  eset-esa, xiaomi-tracking have ~0.
- Case studies: eset-edtd (exposure 1.00, recall falls 22-23 June) and opera-weather (0.51, step W25) coincide with the artifact: not
  application changes. xiaomi-tracking (-0.21; onset 27 June, ASN change) is not. Other cases: firefox 0.11 (W44), adobe 0.15 (W35),
  docker, chrome-remotedesktop, nvidiagfe ~0.
- Paper: 22 June is a documented measurement change like week 10 (not "network-wide packet-size shift"); week-1 source panels also
  cross 19 Jan and 11 Apr. QUIC is unaffected (other dataset).
- Corrected TLS (p1/p2/p6 "w/o 22 Jun artifact steps" = steps in weeks 25-26 of the 15 apps with exposure >= 0.10 removed;
  2026-11-09): 56% [39, 67] of 122 degraded apps step, 66% [50, 77] of the lost F1 (shuffled 9%); causes 45% same client and
  endpoint / 28% collateral / 18% client or endpoint move; same-ASN co-jump 3.18x (p 0.0002; all 2.32x; unexposed only 3.17x).
- Abstract v4 if the corrected TLS numbers are used: "56-83%" step, "66-79%" of lost F1, obvious causes "10-18%", same clients
  and servers "45-58%", a quarter (26-28%) collateral. Undecided (user).

## A7. Validated per-application case studies (user 2026-11-05: more manual cases, super-validated)
A9c (2026-11-15, night tasks N22 + N27; scripts/anatomy/p23_collection_scan.py, p25_w50_collection.py, p25_w50_anatomy.py; reports
night/N22_collection_scan.md, N27_w50_collection.md). TLS week 50 is an undocumented collection change around the documented 12-13 Dec
outage: 9-15 Dec Twitter, GitHub and Opera traffic drop to zero and Akamai falls 90% (all back 16-19 Dec); from 14 Dec IPv6 flows and
Meta traffic stay low and eset-edtd's histograms change. 7 step apps sit there (7 vs 1.5 expected, p 0.0006); none shows a client
update or server move (96-100% of post-step flows on known networks, hostnames, fingerprints); 6 have a collection mechanism
(facebook-graph, instagram, whatsapp: own flows 0.06-0.14x with false positives unchanged; seznam-search loses IPv6 flows;
opera-autoupdate receives eset-edtd flows with changed histograms; github one-week dip then W52 gitlab collateral); accuweather
open. Corrected TLS without those 6 steps vs A9: step share 56% -> 53% [38, 66]; lost F1 in steps 66% -> 64%; causes 45/28/18 ->
48/23/19%; same-ASN co-jump 3.18x -> 2.97x (p 0.0004); "at least half across cutoffs" fails at threshold 0.10 (48%). The A9 column
reproduces p1/p2/p6 exactly. ADOPTED 15 Nov (author: exclude): EXCL_W50_DEFAULT = True in anat_common; p12 table and fig_steps/causes/
stepweeks/stepmap regenerated (pre-switch copies in archive/figs/anatomy/paper/*.2026-11-15_with_w50.*).
Detail (N27 table): eligible/degraded 159/122 -> 153/116; step apps 62; step share cluster CI [39, 67] -> [38, 66] (app CI [48, 65] ->
[45, 62]); lost F1 in steps CI [50, 77] -> [49, 75]; shuffled control 9% (p 0.001) in both.

A2s (2026-11-15, night task N31; scripts/anatomy/p27_tls_input_swap.py, CPU 1207094 + GPU 1207141 -> results/anatomy/paper/
p27_tls_input_swap.json; static week-16 model, predictions match stored 100%): CESNET-TLS-Year22 "same clients and servers" steps,
input-group swaps between matched pre- and post-step flows (same app, SNI, JA3 where possible). Server packet sizes account for the
loss in 21 of 24 testable apps (dev 12/13, confirm 9/11). Pooled: giving pre-step flows the post-step server sizes reproduces 91% of
the loss [75, 103]; all other pre-step inputs together restore 8% [-5, 23]; server sizes alone restore 59% [44, 73] (a lower bound:
swaps only cost recall in controls); client sizes, order, timing, flow stats, histograms ~0. 15 of 25 steps begin inside the last
pre-step week of the A2 windows. Exception: docker-registry (order and flow statistics also change). Report night/N31_input_swap.md.

A2x. Alternative cause categories (2026-11-15; EXPLORATORY, rules fixed 2026-11-14 in the docstring of scripts/anatomy/p17_alt_causes.py,
A2 parameters). Script p17_alt_causes.py --analyze --half (TLS, job 1202535) + --only quic (job 1205519) -> results/anatomy/paper/
p17_alt_causes.json (TLS-only backup archive/results/anatomy/paper/p17_alt_causes.tls_only_job1202535.json). TLS = 68 step apps w/o
22 Jun (dev 34 / confirm 34, seed 0); QUIC = 26 (2 facebook skipped). Placebo P1 = same apps at random weeks >= 6 away, P2 = non-degraded
apps at the step week.
- Split of the A2 same-client-and-endpoint class. TLS: 25 apps, 45% of step loss.
  - server sizes moved 11 (40% of class mass); new /24 in the same ASN 6 (26%); packet order 3 (15%); client sizes 2 (9%); other 3.
  - QUIC: 15 apps, 53%, all Google; server sizes 12 (80%), order 2, timing 1.
- Server-size group moves (AUC vs adjacent-week null). TLS: 18/23 testable class apps (dev 10/12, confirm 8/11), 50% of all step apps,
  vs P1 17% / P2 16%. QUIC: 15/15, vs 6% / 9%. Prefix contribution >= 0.05: TLS 21% vs 2% / 0%.
- Not replicated (TLS):
  - server-only (client sizes unchanged): dev 7/12, confirm 2/11;
  - within-app hostname control: dev 5/9, confirm 1/7;
  - clusters: k=2, silhouette 0.34.
- Continuous split of step loss (precision / same print+ASN / client+endpoint):
  - TLS 40.0 / 41.5 / 14.9% (dev 46 / 41 / 12, confirm 34 / 42 / 17);
  - TLS incl. 22 Jun 35 / 45 / 13%;
  - QUIC 33 / 50 / 11%.
  - Same print+ASN = within 29.3 + prefix 9.5 + mix 1.9 + hostname 0.8 (TLS).
- QUIC fine client print (TLS-extension lengths) 1.0% and new hostname 0.9% of step loss.
- QUIC step apps vs P1 / P2: resumed share moves >= 0.05 in 64% vs 12 / 31%; 0-RTT 64% vs 8 / 23%.
- Absorber with its own step within +-1 wk: TLS 13%, QUIC 74%.

A3d (2026-11-15, night task N26; scripts/anatomy/p22_padding_robustness.py, GPU jobs 1205485/1205511 -> results/anatomy/paper/
p22_padding_robustness.json; source-week test rows, static models: TLS week 16, QUIC source_final): +64 B on server packets costs
0.15-0.31 macro-F1; +144 B costs 0.29-0.65 (TLS) / 0.28-0.41 (QUIC); 70-100% of apps lose >= 0.10 recall; the same change on client
packets costs 2-3x less. Fragility does not predict later steps (AUC 0.56 TLS, 0.47 QUIC, n.s.); low source-week recall predicts QUIC
steps (AUC 0.74). Synthetic -144 B costs 17 of 18 Google jumper apps >= 0.10 recall (median 0.30); +144 B costs adobe-updater 0.79.
Details and proposed text: results/reports/workbench/night/N26_padding.md.
A1r (2026-11-15, night task N23; scripts/anatomy/p22_reversion_rampnull.py, job 1205316 -> results/anatomy/paper/p22_reversion_rampnull.json;
reproduces A1/QS2 counts; QUIC source_final): REVERSION: no step app returns within 0.05 of its pre-step F1 by series end on either
dataset; TLS (w/o artifact) 3 of 68 win back >= half the step (sumava-camdata, obalky-knih, unpkg), QUIC 0 of 28; docker-registry
wins back 7%. RAMP NULL (paper BIC rule): false-step rate under realistic noise 6-10% (TLS) / 6-8% (QUIC), most conservative
noise model <= 23% / 32%, vs observed 56% / 85%; p = 0.002 (floor, 500 runs) in every null variant (supersedes the 14.5% / 8.6%
note). HETEROSCEDASTIC weights (binomial variance per week): step share 56 -> 53% (TLS), 85 -> 88% (QUIC); lost F1 in steps 66 -> 64%,
85 -> 87%.
A1p (2026-11-15, night task N18; scripts/anatomy/p21_client_panel.py, job 1203564 -> results/anatomy/paper/p21_client_panel.json;
TLS without the 22 June artifact steps; panel = client source-IP codes with flows in both 3-week windows around each step; all-flow
run reproduces A1: 137 degraded / 83 step): step share on panel flows 60/117 = 51% vs 55% all flows vs 54% all flows subsampled to
panel size (10 seeds); shuffled control 8-9% (p 0.003); lost F1 in steps 62% panel vs 65% all vs 64% matched; 53 of 55 apps stepping
on both do so within one week; per-app drop panel vs all r 0.96 (n 122), median 0.132 vs 0.135; vanished steps not concentrated in
semester/summer weeks. Caveat: top 1% source codes (likely NAT) carry 73% of flows; without them 44% vs 48% at matched size (14-16% of flows).
A7d (2026-11-15, night task N9; c1_case_evidence.py --dataset quic rerun on source_final, SLURM 1203511-15; old JSONs in
archive/results/anatomy/cases/, MOVES.tsv): CESNET-QUICEXT-25 cases now on the paper's model. google-calendar 0.92 -> 0.04 (was 0.87 -> 0.32),
same clients and servers; google-ads 0.94 -> 0.49 (was 0.84 -> 0.46), class COLLATERAL (precision share 0.64; was same clients and
servers); google-pay 0.86 -> 0.53 (was 0.50 -> 0.01); openx not degraded (0.875 -> 0.825, drop 0.089). A4 rows and c_quic_*.md
still carry the old values (stale until rewritten). Report: results/reports/workbench/night/N9_stale_quic.md.
A7c (2026-11-15; scripts/anatomy/p20_case_splits.py, job 1203258 -> results/anatomy/paper/p20_case_splits.json; static week-16 model,
10% test sample, F1 within each subset): firefox-settings on AS16509 0.84-0.97 every week W16-W43 (W43: 0.87, n 231), on other networks
0.00-0.02 (W43: 0.00, n 341; W44-W52 n 319-429). docker-registry on flows with a large first server packet (>= 1,000 B) 0.97-1.00 W16-W27
(W27: 0.97, n 36), on flows with a small one 0.00-0.02 from W27 (W27: 0.02, n 499), rising to ~0.15 by W52; no large-first-packet flows after W27.
A7b (2026-11-15, independent audits, scripts/anatomy/p19_case_<ds>_<app>.py -> results/anatomy/paper/p19_case_<ds>_<app>.json):
chrome-remotedesktop APPROVE (W33, F1 0.94 -> 0.56; n 543/485 recall 0.95 -> 0.27, precision 0.89 -> 0.89; same 24 client IPs carry 91%
of post flows, recall 0.96 -> 0.26; AS15169 100%). adobe-updater APPROVE (W35, 0.94 -> 0.31; 99% of the loss on unchanged JA3+ASN;
24 Aug ~19 UTC packet 4 (end of server first flight) +82 B exactly, recall 0.98 old size (n 179) vs 0.29 new (n 359); exposure 0.145).
xiaomi-tracking APPROVE (W26, 0.99 -> 0.16 -> 0.00; AS8069 -> AS20940 on 27 Jun 07-08 UTC; same 97 clients recall 0.99 -> 0.00;
artifact exposure before the move 0.000; A9's -0.21 is contaminated by 27-29 Jun). nvidiagfe-services APPROVE WITH CHANGE (dip W23-W27,
F1 0.98 -> 0.65-0.78; recall 0.987 -> 0.996, precision 0.975 -> 0.579 (n 1964/1640); 1298 of 1314 wrongly assigned flows are outlook's).
openx REJECT: the A7 / c_quic_openx.md numbers come from the old first-run QUIC model (source_2024-W41); on source_final openx is not
degraded (source-week F1 0.876, largest drop 0.089, BIC step 0.049 at W09). STALE: every results/anatomy/cases/quic_*.json and
c_quic_*.md (5 Nov) uses the old QUIC model; the paper's Google numbers come from QS2 A3 (source_final), not from these files.
eset-edtd APPROVE (W26, 0.74 -> 0.12; exposure 1.00; recall falls in the 22 Jun 10-11 UTC switch hour; frozen model on server
histograms rebuilt from the packet sequence: post-switch recall 0.086 -> 0.774 (n 3852) vs 0.783 before (n 3941)). opera-weather REJECT
as an artifact case: its client request changes on 21 Jun under the old measurement (new-request share 0.24, n 2402 -> 0.86, n 449;
recall 0.71 -> 0.18 -> 0.00 before the switch); rebuilt histograms do not restore it (0.02 -> 0.00, n 126); not counted because it has
13 eligible weeks (< 15). A9's "not application changes" is wrong for opera-weather. (p19_case_tls_eset-edtd_opera-weather.json, job 1203219)
`docs/drift_case_studies/README.md` (index) and `c_<dataset>_<app>.md`; evidence `results/anatomy/cases/*.json` from
`scripts/anatomy/c1_case_evidence.py`; every claim re-derived from raw data by separate code (6 Nov: ~300 confirmed, 3 wrong fixed,
3 not checkable). Paper-ready: QUIC google-calendar, google-ads (17 Feb), openx (collateral); TLS firefox-settings, xiaomi-tracking
(endpoint move), docker-registry, chrome-remotedesktop, adobe-updater (same client and endpoint), nvidiagfe (collateral dip);
eset-edtd with the narrow-test caveat; opera-weather descriptive only. No external source confirms a cause in any case.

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
STEP 3 final (2026-11-07): R1-R5 checked against their sources; rows below are paper-ready unless a note says otherwise.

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
  scratch +0.039 -> +0.013 (LAB_LABELS_PHASE3_TABLE.md). Shipped-BBSE values (~900 refit 0.769, ft 0.774;
  ~100k ft 0.851, scratch 0.871) used the clipped in-sample estimator: not for the paper; see R5 (frozen prior >= corrected BBSE).
- Beyond ~100k: scratch 0.880 (88%) at ~200k labels/wk (8-epoch fine-tune there; LAB_LABELS_SUMMARY.md item 4). K x sessions
  plateau for the refit head: ~0.82-0.83 (68-72%).
- Fig 10 (2026-11-06, user: compare lab labels only with label-free methods; scripts/anatomy/p10_report_figs.py fig_repair):
  lab-label repair heads vs no update 0.625 and label-free DANN 0.646 (recomputed on the same eval rows). The accumulating heads
  are capped near 250k labels/wk by the 10% recording pool (K=max S=1: refit 0.797, scratch 0.868 at 245k; more flows from the same
  sessions do not help); 4 sessions per app: scratch 0.880 (196k/wk, 88%), 0.879 (254k/wk). Gap closed is stated against weekly
  retraining with every flow labeled (0.916; not plotted, different labels). The same-week lab-session retrains (LABEL_INFLATION
  J-2/J-3: 170k/wk 0.625, 5.19M/wk 0.818 with the frozen prior) are a different protocol and stay out of the figure.
- Anchor sensitivity (LAB_LABELS_ANCHOR_PRIOR.md): re-weighting the anchor to the frozen source prior lowers it to 0.9046
  (gap closed at ~900 ft 56%, ~100k scratch 87%); the uniform-source version to 0.8807 (62% / 95%). Headline = raw 0.9161.
- Abstract check (2026-11-02): "about half of the gap ... at 900 labels a week" -> refit 49.99%, fine-tune 54.1%: OK.
  "up to 84% at ~100k labels/week" -> scratch 0.8692 = 83.9% (frozen prior, 3 seeds): OK (~200k/wk 88%).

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
- REVIEW 2026-11-03 (verified): the controlled pair holds the ∝BBSE allocation fixed, and under lab sessions that allocation records
  only 140.7 apps/wk vs 179.2 for the equal split (`apps_recorded_per_week`, points_dense_gpu all_bbse_K5 vs all_equal_K5). Against
  the recommended lab recipe (equal split) the looked-up arms are no better: predicted-class ∝BBSE minus lab-equal = +0.039 / -0.002
  / -0.010 and uniform-random minus lab-equal = +0.045 / +0.004 / -0.003 (none / frozen / BBSE); same for fine-tune (+0.028 / -0.008
  / -0.010). So looked-up labels overstate the PUBLISHED method (its allocation loses ~0.10 when the labels must come from a lab),
  not lab repair in general: an equal split over apps in the lab recovers it (0.770 frozen vs 0.768 looked-up).
- Per-method inflation (a) published/looked-up selection minus (b) lab sessions, equal labels/wk (LABEL_INFLATION.md J, J-2):

| method (head) | prior | (a) | (b) | inflation |
|---|---|---|---|---|
| all-apps, predicted-class ∝BBSE (GPU refit) | none / BBSE | 0.771 / 0.759 | 0.660 / 0.660 | +0.111 / +0.099 |
| uniform-random live flows (GPU refit) | none / BBSE | 0.777 / 0.766 | 0.660 / 0.660 | +0.117 / +0.106 |
| full fine-tune, uniform-random vs lab sessions with the SAME ∝BBSE allocation (network) | none / BBSE / frozen | 0.775 / 0.766 / 0.776 | 0.682 / 0.674 / 0.691 | +0.092 / +0.091 / +0.085 |
| (same, vs lab sessions with the equal split; review 2026-11-03; points_net ft__all_equal_K5..._s{0,1,2}) | none / BBSE / frozen | 0.775 / 0.766 / 0.776 | 0.746 / 0.776 / 0.785 | +0.028 / -0.010 / -0.008 |
| prototype few-shot (NCM), own flags | – | 0.623 | 0.618 | +0.005 |
| open-set triggered repair (NCM), own flags | – | 0.598 | 0.594 | +0.004 |
| weekly retrain, all flows vs lab sessions K=max (UNEQUAL labels: 6.1M vs 5.2M) | none | 0.916 | 0.810 | +0.106 |
| MFWDD retrain at week 22, all flows vs lab K=max (UNEQUAL) | none | 0.636 | 0.575 | +0.061 |

- Reading: uniform-random beats predicted-class selection, so the inflation is mostly label diversity (random live flows span
  every client and day), not targeting of the model's mistakes. Old degraded-apps also used true counts in its flag, shot size
  and threshold, and labeled 607 distinct flows/week, not 305 (audit F9).
- Paper status (D2, user 2026-11-03; STEP 3 final 2026-11-07): not a broad phenomenon and not in the abstract. Against the
  recommended lab recipe (equal split) looked-up labels are no better (REVIEW above); at most one sentence that the previous
  draft's allocation loses ~0.10 when its labels must come from a lab. The old "up to 0.13" abstract line is withdrawn.

## R3. Lab realism, one line each
- Realistic sessions: confining labels to client x ASN x day sessions costs 0.029-0.039 FQ vs unrestricted labels from the same
  dense pool (0.015-0.023 on the standard pool; LAB_LABELS_COMPARISONS.md E; corrected 2026-11-03, the old "0.014-0.026, table B"
  was the dense-vs-standard pool difference under sessions; without session limits the pools agree within 0.007).
- Label lag: recording in week t-1 instead of week t costs the label-free arms 0.006-0.009 FQ on the same eval set (COMPARISONS C).
- Sessions vs volume: at equal labels/wk, 8 sessions per app beat 1 by +0.013-0.017 (1.5k-13.5k labels/wk; LAB_LABELS_W16.md I-b);
  weekly re-recording beats every 2/4/8 weeks (-0.011 / -0.029 / -0.056 at K=5, frozen week-16 prior, LAB_LABELS_W16.md table L; the -0.015 / -0.035 / -0.064 in the skeleton, abstract v9 and LAB_LABELS_RECIPE.md are the BBSE-prior column, checked 2026-11-14); K=5 weekly (889/wk, 0.770) ~ K=100
  every 4 weeks (4,211/wk, 0.768).

- Lab-realism stress (2026-11-10; reviewer risk "lab captures simulated with ground-truth labels", STATUS WATCH; medic_target.py
  --stress [--fallback], points_medic/, jobs 1165323, 1165553; equal split, refit, frozen prior, 3 seeds; normal 0.770 / 0.776 / 0.791
  at K = 5 / 25 / 100):
  - fair: same lab device as week 16 (frozen client; 72% of sessions from that device, the rest from a replacement device):
    -0.019 / -0.005 / -0.008; lab served by another network whenever the app has one (>= 10% of its flows off the main network,
    43 of 180 apps; single-network apps unchanged): -0.008 / -0.008 / -0.012. All seeds, all budgets; still far above the best
    label-free method (0.646): 44-54% of the gap closed vs 50-57%.
  - strict (as first defined): frozen client without replacement 0.685 / 0.680 / 0.672; main network always excluded 0.605 / 0.590 /
    0.583 (below no update). Not a lab cost: 28% / 56% of sessions are missing (130 / 78 of 179 apps recorded, 325-589 labels/wk at
    K=5), because the emulation draws from real users who stop using an app or reach a single network; a lab can always run the app.

## R7. Lab cost model (N10 b9; 2026-11-15, N24)
Script scripts/anatomy/p23_lab_cost.py -> results/anatomy/paper/p23_lab_cost.json (CPU job 1205503). Replays the seed-0 recording
draws of the repair runs (TLS: exact weekly match to points_dense_gpu logs, 7 budgets x 36 weeks; QUIC: matches supply.json).
Pool = 10% of the test split = 3% of the released week (TLS 283,821 rows/wk, weeks 17-52; QUIC 80,667). Device rate: CESNET-TLS-Year22
weeks 20/30/40, all released flows, per app flows / (5 x active 5-min bins) pooled over client-days: median app 0.36 flows/min of use
(p10-p90 0.25-1.09); device-hours given at 1 flow/min and at the measured rate (an upper bound); QUIC uses the TLS rate (assumed).
| budget (K flows x S sessions/app) | labels/wk | share of pool | sessions one client one day | median clients / non-empty session | device-h/wk (1/min - measured) | bank at last scored week |
| TLS 5 x 1 | 890 | 0.3% | 74% | 1 | 15 - 39 | 58,168 |
| TLS 25 x 1 | 4,354 | 1.9% | 30% | 1 (7 client-days) | 73 - 189 | 179,842 |
| TLS 100 x 1 | 16,586 | 6.8% | 6% | 65 | 276 - 717 | 613,416 |
| TLS 1000 x 1 | 94,309 | 36% | 0.8% | 205 | 1,572 - 3,855 | 3,393,007 |
| TLS 1000 x 4 (88% headline) | 196,092 | 71% | 0.9% of non-empty | 317 | 3,268 - 7,629 | 7,053,224 |
| TLS max x 4 | 254,342 | 90% | 0.6% | 205 | 4,239 - 9,619 | 9,150,213 |
| QUIC 5 x 1 | 246 | 0.3% | 73% | 1 fingerprint | 4 - 11 | 14,634 |
| QUIC 100 x 1 | 3,819 | 5.2% | 23% | 3 | 64 - 177 | 118,517 |
| QUIC max x 1 | 77,121 | 96% | 0.4% | 43 | 1,285 - 3,582 | 2,260,669 |
- 1000 x 4: 56% of sessions empty (an earlier session took that server network's flows), 1.7 non-empty sessions per app, median
  729 flows each; 99% of sessions widened to any client; median app 452 labels/wk (p90 4,000). Five flows: median 14 device-minutes
  per session. In the full data the median app has 1 flow per client-day (p90 client-day: 5 flows).
- Paper use: five flows/app = a lab session (about half the gap); 84-88% budgets = upper bound of lab labels (sessions span hundreds
  of clients). fig_medic "a few flows each" and S7-6 "four sessions of up to a thousand flows" do not describe the 88% budget.

## R9. Destination-address weak-label baseline (N10 a9/b2; 2026-11-15, night task N19)
Script scripts/anatomy/p21_weak_labels.py -> results/anatomy/paper/p21_weak_labels.json (report results/reports/workbench/night/
N19_weak_labels.md; NOTE: shares the p21 number with p21_client_panel.py). Map learned on week 16 (destination -> majority app).
TLS final quarter: exact IP coverage 0.59, precision 0.98, apps with a correct label 172 (W17) -> 147 (of 180); /24 coverage 0.35,
precision 0.98, 133 -> 116 apps. QUIC (anonymized subnet code): coverage 0.27, precision 0.995, 24 of 50 apps. At the anatomy's steps,
IP labels go missing (recall drop > 0.10) for 19% of step apps and 33% of server-class step apps vs 8% placebo; rarely wrong.
Weekly retraining on weak labels (TLS, from scratch): exact IP closes 63% of the gap (macro-F1 0.808) vs MEDIC 88% (0.880) at matched
labels/week and DANN 0.646; /24 closes 12-25%; MEDIC's lead grows from +0.05 (W41) to +0.11 (W52). Control: same flows with SNI labels.
Not run: QUIC maintenance (half the apps unlabelable); >1 seed at the large budget.

## R4b. QUIC from scratch on the current rows (2026-11-15; jobs qscr_K*_s* of the stopped S7-F2 agent, collected by N36)
CESNET-QUICEXT-25, from scratch, repair-pool rows, source_final: K=5/25/100 (3 seeds) 0.463 / 0.495 / 0.532, below no update 0.655.
Full pool: seed 0 = 0.817 was scored on the OLD rows; seeds 1-2 on the current rows 0.819 / 0.821 (seed 0 to be rescored).

## R8. Client-disjoint MEDIC evaluation (N10 b1; 2026-11-15, night task N17)
Script scripts/analysis/medic_client_disjoint.py -> results/critics_repro/lab_labels/client_disjoint/medic_client_disjoint.json; no
checkpoints were stored, so every configuration was retrained (3 seeds; all-row FQ within 0.004 of the stored values; ~109 GPU-h).
Static model and weekly-retraining anchor scored on the same rows. Fine-tune at ~900 labels/week: gap closed 49.8% on client-disjoint
rows (n 156,407) vs 54.8% on all rows (n 314,601), -5.0 points (CI -6.4 to -4.3); placebo split attributes the drop to client overlap
(recorded clients 56%, unseen 48-49%). From scratch, four sessions/app (the 88% headline): 86.9% client-disjoint vs 87.1% all rows
(n 18,364 = 5.8% of rows), no measurable optimism, but 99% of its sessions widen past one client (45k of 60k clients per week).
Report: results/reports/workbench/night/N17_client_disjoint.md.

## R4. QUIC repair (CESNET-QUICEXT-25; ANATOMY_RESULTS.md "B1 repair", results/anatomy/quic/repair/)
QUIC numbers in this section: superseded 2026-11-13, see QS.
Source 2024-W41; final quarter = last 12 used weeks (2025-W10, W12-W22); 50-app macro-F1 on the repair-pool rows (1/10 of each
week's test split); lag 1; lab sessions = sorted TLS-extension fingerprint x DST_ASN x day (coarse: no client IPs, user agents
empty); bank = 150 source rows per app + recordings. One seed except refit K=5 (3). Uniform 1:100 sampling without per-app
rebalancing makes rare apps thin (b1_rare_apps.md).
Both final-quarter anchors trained without divergence (no NaN in 24 training logs) and the large-K repairs beat them, so, as
decided, QUIC is reported as absolute macro-F1 and gain over static, not gap closed.

| row | labels/wk | macro-F1, frozen source prior (uniform pi_s for class-balanced heads) | gain over static |
|---|---|---|---|
| static | 0 | 0.481 | – |
| last-layer refit, K=5 | 246 | 0.589 ± 0.002 (class-balanced head -> uniform pi_s, as K=max; corrected 2026-11-03 from the bank-count variant 0.596) | +0.108 |
| last-layer refit, K=25 (3 seeds, 2026-11-10) | 1,115 | 0.611 +- 0.002 | +0.130 |
| last-layer refit, K=100 (3 seeds, 2026-11-10) | 3,819 | 0.602 +- 0.002 | +0.121 |
| last-layer refit, K=max | 77,121 | 0.692 | +0.211 |
| full fine-tune, K=25 (seed 0, 2026-11-10) | 1,116 | 0.638 | +0.157 |
| full fine-tune, K=100 (seed 0, 2026-11-10) | 3,819 | 0.648 | +0.167 |
| full fine-tune, K=max, stop on accuracy | 77,121 | 0.820 | +0.339 |
| full fine-tune, K=max, stop on mean per-app recall | 77,121 | 0.810 | +0.328 |
| scratch, lr 1e-3 (DEVIATION from TLS lr 3e-3), stop on mean per-app recall | 77,121 | 0.802 | +0.321 |
| scratch, lr 1e-3, stop on accuracy | 77,121 | 0.817 (12/12 weeks; jobs 1110777 + 1115167) | +0.336 |
| weekly retrain, unbalanced, checkpoint on accuracy (raw) | all train flows | 0.654 | +0.173 |
| weekly retrain, class-balanced, checkpoint on mean per-app recall (raw / + frozen source prior) | all train flows | 0.624 / 0.770 | +0.143 / +0.288 |

- Fair no-label baseline (2026-11-10): the main QUIC model is under-trained (A1); trained 10 more epochs on its own rows (no target
  data, no new labels) it scores 0.566 final-quarter macro-F1 (full test rows; static 0.483 on the same rows). Against it the lab-label
  repairs gain: refit K=5 +0.02, K=25 +0.04, fine-tune K=25 +0.07, K=100 +0.08, K=max +0.25, scratch +0.25. Report both baselines.
- Scratch deviation: at lr 3e-3 (TLS recipe) the weights go NaN in epoch 2-3 in 12/12 weeks (control job 1110779). Cause:
  the GeM pooling's learnable exponent p grows (3.0 -> 6.9 in 2 epochs); at p >~ 7.5, eps^p underflows in float32 and d/dp is
  NaN. lr 1e-3 delays it: the stop-on-accuracy run went NaN in all 12 weeks, at epochs 17-26, 1-2 epochs after the selected
  checkpoint (every run then ended on patience); the stop-on-recall run had no NaN. All selected checkpoints are finite, so the
  reported models are the early-stopped pre-NaN checkpoints (corrected wording, review 2026-11-03). DECISION (user, 2026-11-02): keep lr 1e-3 with the pre-NaN checkpoint, labelled as a
  deviation with this GeM-exponent caveat; no exponent cap, no more reruns.
- Prior: frozen source prior vs BBSE: see R5 (corrected estimator, held-out rows; QUIC K=5 frozen 0.590 vs BBSE 0.560). The
  earlier "0.596 vs 0.521" here used the shipped (clipped, in-sample) BBSE.
- results/anatomy/quic/repair/summary.json and b1_repair_summary.md are stale (30 Oct, before b1_anchor.py's final version and the
  lr 1e-3 runs); no R4 row comes from them (rows: per-run JSONs + anchors.json).

## R5. BBSE vs the frozen source prior (held-out validation rows, corrected estimator; 2026-11-03, revised 2026-11-05)
QUIC numbers in this section: superseded 2026-11-13, see QS.
Script: `scripts/anatomy/p7_bbse_heldout.py` (refit: jobs 1127665 TLS, 1127666/1127667 QUIC; network heads: array 1118313)
-> `results/anatomy/paper/p7_bbse_heldout{,_net}.json`, `figs/anatomy/paper/tab_bbse_heldout.{md,tex}`. Same head for every prior.
- Validation rows: the shipped repairs drew BBSE's rows mostly from the head's own bank (TLS: 125 of 179 apps have <= 150 rows in the
  10% source sample, so the bank took all of them; QUIC 40% overlap). "Held out" = rows disjoint from bank, recordings and eval rows.
- Estimator (review 2026-11-05): the shipped BBSE (labelprior_repair.bbse_target_prior, b1_repair.bbse_prior, nettrain.f1_priors)
  clips the solution at 0, which removes those apps from every prediction (QUIC: 5-12 apps a week), and multiplies it by the
  validation class mix. "Corrected" = held-out rows, q = C^-1 mu used directly, floored at 1e-3 (p7.bbse_fixed, unit-tested).

| refit head (FQ macro-F1) | labels/wk | seeds | none | frozen source prior | BBSE corrected (held out) | corrected - frozen | oracle (true prior) |
|---|---|---|---|---|---|---|---|
| TLS | 889 | 3 | 0.732 | 0.770 | 0.762 | -0.008 | 0.780 |
| TLS | 16,585 | 3 | 0.750 | 0.791 | 0.786 | -0.004 | 0.802 |
| TLS | 94,330 | 3 | 0.802 | 0.823 | 0.818 | -0.005 | 0.834 |
| QUIC (pi_s uniform) | 246 | 3 | 0.491 | 0.590 | 0.560 | -0.030 | 0.591 |
| QUIC (pi_s uniform) | 77,121 | 1 | 0.567 | 0.691 | 0.672 | -0.019 | 0.688 |

- Verdict: the frozen prior is at least as good as the corrected BBSE in every seed of every setting; corrected BBSE wins 3-6 of
  36 seed-weeks on TLS and none on QUIC (0 of 36 at K=5, 0 of 12 at K=max). Clipping explained most of the earlier QUIC gap
  (clipped held-out BBSE 0.501 / 0.583). QUIC K=max frozen 0.6912 here vs 0.6916 in the first run (refit nondeterminism, n_jobs 3).
- Why the frozen prior suffices: prior correction matters (frozen vs none +0.02 to +0.13), its precision barely does (the true
  target prior adds only 0.001-0.014 over the frozen one). BBSE does estimate the target class mix better (L1 to the true prior,
  K=5 seed 0: QUIC 0.26-0.29 vs 0.37-0.45 for frozen; TLS 0.12-0.17 vs 0.38-0.62; reviewer check), but that does not raise macro-F1.
  NOT "because apps jump" (retracted 2026-11-05).
- Network heads (fine-tune, scratch; seed 0; array 1118313) were scored with the shipped estimator only: frozen beats held-out
  clipped BBSE by 0.006-0.035 in all 6; these BBSE values understate BBSE (clipping). A rerun with the corrected estimator goes with
  the extra seeds (later, user 2026-11-04).
- Checks: TLS refit reproduces the stored per-week frozen/BBSE values exactly (max |diff| 0.0, 3 seeds x 12 weeks).
- Paper consequence: report the frozen source prior only; at most one sentence: "a label-shift estimate (BBSE) is no better". R1's
  "BBSE 85%" note does not survive.

## W. Writing sheet: paper section -> files -> rows (2026-11-07; order = skeleton v7, measurements first, MEDIC last)
QUIC numbers in this section: superseded 2026-11-13, see QS.
Files: figures `figs/anatomy/paper/*.png`, case figures `figs/anatomy/cases/*.png`, tables `figs/anatomy/paper/tab_*.tex` (booktabs).

| section | figures / tables | numbers from |
|---|---|---|
| Abstract | – | A00, A00b |
| 1 Intro | fig_tls_jumps | A00, A4 |
| 3 Data and method | – | Protocol, A1 (rule, null, cluster CI) |
| 4.1 Decay is made of steps | fig_steps, tab_side_by_side, fig_quic_jumps | A1 (61% / 83%, 70% / 79%, width 1.7 wk, 24 weeks / 14%) |
| 4.2 Robustness | tab_robustness | A1 (FS-Net, week-1 source, THR 0.10-0.25, w/o 22 Jun) |
| 5.1 Own traffic | fig_causes, tab_taxonomy | A2 (47 / 25 / 15 TLS, 58 / 26 / 10 QUIC; w/o 22 Jun) |
| 5.2 Shared infrastructure | tab_cojump | A0 row "share serving infrastructure", A1 (15 of 19 in W08) |
| 5.3 17 Feb 2025 | fig_feb17_hourly, tab_feb17, tab_feb17_why | A3; MAWI regional check A3/A6 |
| 5.4 Case studies | cases/tls_firefox-settings, cases/tls_docker-registry (+ others in A7) | A7 -> docs/drift_case_studies/c_*.md only |
| 6.1 Adaptation | fig_adaptation, tab_a1 | A5 (best +0.02; never-changed share 12-34% FQ) |
| 6.2 Feature vs mix drift | fig_decomp (replaces fig_combined_penalties) | A8 (re-derived 7 Nov) |
| 7.1-7.2 Lab-label repair (MEDIC) | fig_repair | R6 (what MEDIC is; targeting no gain), R1 (50% / 54% at ~900, 84% at ~100k, 88% at 4 sessions), R3, R4 (QUIC) |
| 7.3 Frozen prior | fig_prior, tab_bbse_heldout | R5 (one sentence on BBSE) |
| 9 Limitations | – | A6 (MAWI), R5 (network-head BBSE single seed; seeds later) |
| Appendix A week-10 | (old fig_appendixE_week10) | A8 week-10 bullet (99% of apps lose F1; decomposition across the event) |

Not for the paper: R2 (D2), shipped-BBSE values, MEDIC's old 33-52%, fig_feature_fingerprint and the docker-packet figure (no producer).

## R6. What MEDIC consists of: targeted vs equal lab recording, and the head (2026-11-08; user: "what will MEDIC consist of?")
Script `scripts/analysis/medic_target.py` -> `results/critics_repro/lab_labels/points_medic/` (refit), `points_medic_net/` (ft, block),
`medic_target_summary.json`. TLS, R1 protocol (dense pool, sessions client x ASN x day, lag 1, frozen week-16 prior, FQ 41-52), same
nominal budget 180 x K per week; only the split over apps changes. Half the budget stays equal (beta 0.5), half goes to boosted apps:
oracle = apps whose gated step (A1 rule, 83 apps) happened by week u (hindsight upper bound); oracle_recent = only the step week + 3;
shift (label-free) = top 18 apps by |log ratio| of the frozen model's predicted share, week u vs weeks u-2..u-1, boosted 4 weeks;
drift (label-free) = top 36 by predicted share vs week 16. _ss = the extra labels come as extra sessions of K flows. Jobs 1149620,
1149621, 1149681, 1149989 (killable V100, 9.7 GPU-h).
Detector: shift flags 45 apps/wk; 13% of them stepped in the last 4 weeks (chance 5%), 63% of recent steps are flagged.

| macro-F1 minus equal split (3 seeds) | ~900/wk (K=5) | ~4.4k (K=25) | ~17k (K=100) |
|---|---|---|---|
| refit: oracle | -0.001 | -0.002 | -0.002 |
| refit: oracle_recent | -0.005 | -0.005 | -0.004 |
| refit: shift / drift | 0.000 / -0.001 | -0.001 / -0.002 | -0.003 / -0.006 |
| refit: oracle_ss / shift_ss (boost by sessions) | -0.001 / -0.002 | +0.000 / -0.000 | – |
| refit: all budget to boosted apps (beta 0): oracle / shift | -0.054 / -0.034 | -0.068 / -0.051 | – |
| full fine-tune: oracle | -0.001 | -0.004 | -0.005 |
| full fine-tune: shift | +0.002 (6 seeds: +0.007, -0.001, +0.003, 0.000, +0.001, +0.002) | -0.001 | -0.003 |
| block (post-fusion MLP + classifier) minus full fine-tune, equal | -0.003 | -0.010 | -0.010 (corrected 2026-11-14: -0.011 was seed 0 only, logged before s1/s2 finished; 3 seeds -0.0108/-0.0127/-0.0079 = -0.0105; = \TabMedic, p12) |

- Checks: the equal control reproduces points_dense_gpu within 0.0003 with identical labels (GPU refit nondeterminism); the ft
  wrapper reproduces the stored ft K5 seed 0 within 0.0006 (0.7835 vs 0.7829, same labels).
- Verdict: no targeting rule beats recording every app equally, even with hindsight; the only positive cell (ft shift K5 +0.002,
  paired t ~1.7 over 6 seeds) is within noise and turns negative at larger budgets. Taking labels from unchanged apps is costly
  (beta 0: -0.03 to -0.07). Interpretation (not tested): every app's decision boundary moves when others jump (collateral, A2), so
  macro-F1 needs fresh labels for all apps.
- MEDIC = (1) record every app in the lab every week, equal split, several sessions per app (R3); (2) retrain weekly from the
  source checkpoint on source rows + all recordings: full fine-tune up to ~20k labels/wk (0.785 at ~900, 0.823 at ~17k), retrain
  from scratch from ~100k (0.869; 0.880 with 4 sessions/app); partial heads (block, LoRA, LP-FT, last layer) never beat full ft;
  (3) correct with the frozen source prior (R5). The label-free shift detector is at most a monitoring signal, not an allocation rule.

## D. Detector: label-free signals of which applications changed and when (2026-11-14; user: "I do not want to give up on the detector yet")
Scripts: `scripts/anatomy/p16_detector.py` (CPU jobs 1200386/1200434/1200480/1200776) -> `results/anatomy/paper/p16_detector.json`;
`scripts/analysis/medic_target.py --schedule` (TLS, GPU jobs 1200494-1200506, 1200876, 1200877-1200896; --summary job 1201055 ->
`medic_target_summary.json` "schedules"); `scripts/anatomy/b1_repair.py --refit --schedule` (QUIC, CPU jobs 1200507-1200519,
1200874-1200875, 1200897-1200926; `--sched_summary` -> `results/anatomy/quic/repair/schedules_summary.json`). 9.0 GPU-h, ~15 CPU-job-h.
Validity (A5d rule): every detector uses only the static model's outputs on the week's unlabeled traffic (QUIC: all rows, incl. flows
of apps outside the 50); labels enter only the evaluation. Schedules: same start (static / source rows), same K=5 x 1 session per app
per recording week, same draws per week (a schedule keeps a subset of the weekly recordings), same eval rows as R1 (TLS, frozen
week-16 prior) / R4 (QUIC, src_frozen_unif_s); only the recording weeks differ; equal number of recording weeks within a row.
Ground truth = gated steps of A1 (TLS 83 events incl. the 22 June steps, 68 without; QUIC 28). Step week = first week at the new level.

### D1. Which apps changed: per-app operating points (p16 "ops"; chance = random flags at the same weekly count)
Scores, week v vs mean of the 2 previous weeks: shift = |log ratio| of the app's predicted share (the R6 detector); conf = drop of
the mean max-softmax on flows predicted as the app (>= 30 flows); rlls = old MEDIC entropy residual vs week 16 (TLS, level score).
Precision = share of flags on apps with a step in the last 4 weeks; recall = share of steps flagged in their own week / within 4 weeks;
lead = flagged in the 3 weeks before the step. Lag of the first flag: median 0 weeks at every operating point.
| dataset | detector (threshold) | flags/wk | precision (chance) | recall, step week (chance) | recall, 4 wk (chance) | lead, 3 wk before (chance) |
|---|---|---|---|---|---|---|
| TLS | shift, top 18/wk (R6) | 18.0 | 15% (5%) | 55% (10%) | 63% (34%) | 24% (27%) |
| TLS | shift > 0.3 / 0.5 / 1.0 | 34.2 / 15.3 / 4.4 | 11% / 17% / 28% (5%) | 65% (21%) / 55% (9%) / 29% (3%) | 77% (60%) / 61% (33%) / 34% (11%) | 45% (43%) / 19% (20%) / 4% (7%) |
| TLS | conf > 0.02 / 0.05 / 0.1 | 33.6 / 13.4 / 4.7 | 13% / 23% / 34% (5%) | 73% (24%) / 59% (12%) / 34% (4%) | 86% (61%) / 67% (32%) / 42% (13%) | 69% (45%) / 33% (21%) / 12% (8%) |
| TLS | rlls > 0.0094 (R1 detector) / > 0.22 | 138.7 / 71.6 | 6% / 9% (5%) | 89% (80%) / 76% (41%) | 89% (100%) / 82% (86%) | 87% (98%) / 58% (67%) |
| QUIC | shift, top 5/wk (10% of apps) | 5.0 | 17% (7%) | 29% (10%) | 46% (34%) | 29% (27%) |
| QUIC | shift > 0.3 / 0.5 / 1.0 | 6.2 / 3.0 / 0.9 | 24% / 28% / 41% (7%) | 64% (32%) / 50% (23%) / 18% (8%) | 82% (61%) / 54% (38%) / 21% (16%) | 39% (45%) / 21% (19%) / 0% (6%) |
| QUIC | conf > 0.02 / 0.05 / 0.1 | 7.0 / 2.9 / 1.0 | 22% / 40% / 67% (7%) | 68% (39%) / 61% (28%) / 39% (15%) | 75% (65%) / 64% (44%) / 46% (22%) | 36% (42%) / 14% (19%) / 0% (5%) |
- TLS without the 22 June steps (68 events), shift top 18: precision 12% (chance 4%), step-week recall 54% (10%). QUIC without 2025-W08
  (10 events), conf > 0.05: step-week recall 30% (5%).
- rlls as a degraded-STATE detector (TLS; 34% of present app-weeks degraded): tau 0.0094 flags 89% of degraded app-weeks and 76% of
  healthy ones; tau 0.22: 80% / 21%. It flags most apps every week (R1: loses to recording every app by 0.021-0.027).
- Reading: flags fall on changed apps 2-7x (TLS) / 2-9x (QUIC) more often than chance and come in the step week (lag 0); before the
  step they are at chance (shift: TLS 24% vs 27%, QUIC 39% vs 45%): no early warning.

### D2. When: weekly scores (p16 "when"; tv = total variation of the predicted app mix, conf = drop of mean max-softmax, all rows)
- QUIC: conf ranks 2025-W08 (18 of 28 steps) 1st of 30 weeks (W09 2nd); its top 5 weeks hold 19 of 28 steps (chance 4.7). tv ranks
  W08 3rd (top week 2024-W52, 0 steps); top 5 hold 21. Spearman vs steps per week: conf 0.23, tv 0.24.
- TLS: conf ranks the two largest step weeks (26: 12 steps, 25: 8; the weeks of the 22 June measurement artifact) 1st and 2nd; top 5
  weeks hold 38 of 83 steps (chance 11.5); week 34 (7 steps) ranks 23rd. tv: top weeks 52, 51 (0 steps); top 5 hold 14. Spearman
  conf 0.22, tv 0.23.
- Causal trigger (p16 "trigger"): record when the week's conf drop exceeds the largest drop over the pre-deployment weeks (static
  model on unlabeled weeks up to its training week; threshold TLS 0.0237 over weeks 1-16, QUIC 0.0066 over 2024-W25..W41).
  QUIC fires in 4 of 30 weeks: 2024-W46, 2025-W08, 2025-W09, 2025-W13. TLS fires in none.

### D3. When to record at equal labels (K=5, all apps, equal split; FQ = last 12 weeks; whole = every forward week; 3 seeds;
random = mean of 10 random sets of recording weeks, first week always recorded; tv/conf/oracle pick their weeks with the whole
year in view = upper bounds for a trigger on that score; oracle = weeks with most gated steps, uses labels)
| dataset | recording weeks (labels/wk) | even (every 36/n or 30/n wk) | random | tv top | conf top | oracle | causal trigger |
|---|---|---|---|---|---|---|---|
| TLS | 5 (~123) | FQ 0.714 / whole 0.761 | 0.703 / 0.755 | 0.711 / 0.760 | 0.657 / 0.749 | 0.692 / 0.759 | – |
| TLS | 9 (~222) | 0.741 / 0.782 | 0.738 / 0.775 | 0.722 / 0.778 | 0.700 / 0.766 | 0.730 / 0.783 | – |
| TLS | 18 (~444) | 0.759 / 0.798 | – | 0.751 / 0.797 | 0.749 / 0.796 | 0.758 / 0.797 | – |
| TLS | 1 (25; trigger never fires) | – | – | – | – | – | 0.590 / 0.694 |
| QUIC | 4 (33) | 0.673 / 0.748 | 0.648 / 0.735 | 0.663 / 0.744 | 0.688 / 0.753 | 0.677 / 0.749 | – |
| QUIC | 5 (41) | 0.675 / 0.747 | 0.657 / 0.740 | – | – | – | 0.689 / 0.754 |
| QUIC | 8 (~66) | 0.687 / 0.754 | 0.679 / 0.749 | 0.688 / 0.755 | 0.695 / 0.757 | 0.686 / 0.755 | – |
| QUIC | 15 (123) | 0.699 / 0.760 | – | 0.698 / 0.760 | 0.696 / 0.759 | 0.695 / 0.759 | – |
References: weekly recording (every week): TLS FQ 0.770 / whole 0.808 at 866 labels/wk (= R1 0.770); QUIC 0.701 / 0.762 at 238/wk
(= R4 0.701). Static: TLS FQ 0.625; QUIC FQ 0.655 / whole 0.755 (same rows).
- QUIC causal trigger vs even at 5 recordings: +0.015 FQ (seeds 0.687-0.692 vs 0.669-0.677), above all 10 random draws (max 0.677,
  mean 0.657); it reaches 0.689 of weekly 0.701 with 17% of the labels (41 vs 238/wk), 74% of weekly's FQ gain over static. QUIC even
  4/8/15 happen to record in 2025-W08 (phase luck: random 4 is 0.025 below even 4).
- TLS: no WHEN rule beats even spacing at equal labels, even with hindsight (tv -0.003 to -0.019 FQ, conf -0.010 to -0.057, oracle
  -0.001 to -0.022; whole year -0.017 to +0.001); the causal trigger never fires, so it records once (FQ 0.590, below static).
- Verdict: per-app flags find changed apps above chance but do not improve which apps to record (R6, R1); a weekly confidence-drop
  trigger tells WHEN on QUIC, where one shared event carries most steps, and not on TLS, where steps spread over many weeks (A1). Weekly
  recording of every app stays best on both at its higher label cost.

### D4. Stronger label-free scores (N32, reviewer b8; 2026-11-15)
Script: scripts/anatomy/p26_detector_baselines.py (extract: CPU 1207107/1207121 + TLS inputs 1207065-80 via
lab_labels_input_cache.py; QUIC GPU 1207104-06; analysis CPU 1207150) -> results/anatomy/paper/p26_detector_baselines.json.
Same protocol as D1-D3 (p16 functions imported; conf/shift rows reproduce D1 exactly). energy = rise of mean -logsumexp
(exact logits); cred = Transcend credibility drop (per-class calibration on source-week labeled held-out flows); ks = mean
per-position KS of signed packet size (30 positions), flows grouped by predicted app. Budgets matched to conf > 0.02/0.05/0.1.
| dataset (flags/wk) | conf | energy | cred | ks | chance |   (precision / step-week recall / 3-wk lead)
| TLS (13.4) | 23/59/33% | 20/53/31% | 17/51/30% | 13/34/13% | 5 / 12 / 21-23% |
| QUIC (2.9) | 40/61/14% | 33/54/7% | 39/61/7% | 30/39/7% | 7 / 18-28 / 15-22% |
Median lag 0 for all. Top-5 weeks hold TLS 38/25/32/27 (chance 11.5), QUIC 19/19/21/21 (4.7) steps.
Causal trigger (same rule): TLS energy fires 25,26,27,28,38,44,50,51,52; cred 25,26,27,45,50,51; ks none. QUIC energy =
conf weeks + 2025-W07; ks 2024-W52, 2025-W06,W07,W08,W12; cred 12 forward weeks.
Recording on the trigger (K=5, 3 seeds; FQ / whole): TLS energy 9 wk 0.733/0.776 (even9 0.741/0.782, random9 0.738/0.775);
TLS cred 7 wk 0.695/0.756 (even5 0.714/0.761) [GPU 1207198-99; points_medic/*_schp26*]. QUIC energy 6 wk 0.689/0.754
(= causal5 0.689/0.754; even6 0.666/0.742; random6 0.671/0.747, 30 runs); ks 6 wk 0.680/0.751; cred 13 wk 0.693/0.758
(even13 0.692/0.758; random13 0.688/0.754) [CPU 1207200-24; repair/schedules_summary.json].
Reading: no stronger score is more precise or earlier than the confidence drop; the TLS triggers fire on the two
collection changes and do not beat a calendar; the QUIC trigger is unchanged.

