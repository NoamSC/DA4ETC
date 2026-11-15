# N25: LAME, SAR, SHOT (reviewer item N10 b3)

Verdict: **confirms Sec. 6.** None of the three methods built to avoid Sec. 6's failure beats the static model in any week, on either
dataset. All three lower the F1 of apps that never changed. LAME, which leaves the features untouched, harms least. It is still
below static, and it gives nothing to the apps that jumped.

## What ran
- `scripts/anatomy/b12_robust_tta_quic.py`: LAME, SAR, SHOT, and a SHOT control on CESNET-QUICEXT-25. Start model `source_final`.
  Rows and order are the b5/b7 ones (all 50-app test rows, default_rng(42) order). Episodic per week. Paper defaults, nothing tuned:
  - LAME: frozen eval-mode model, kNN 5 on penultimate features, batch 64, 100 iterations.
  - SAR: BN affine, margin 0.4 ln C, SAM rho 0.05, SGD 2.5e-4 m 0.9, reset when EMA entropy < 0.2, batch 64. The parameters,
    batches and order are TENT's. SAR skips the top ResNet/ViT layers; this backbone has no counterpart, so every BN layer adapts.
  - SHOT: SHOT-IM + 0.3 cluster pseudo-label CE, classifier frozen, 15 epochs, batch 64, SGD 1e-2 (bottleneck) / 1e-3 (backbone),
    wd 1e-3. SHOT adapts on the week's repair-pool rows (the scored rows; transductive, as Proteus/CoTTA in b7).
  - SHOT control: the same optimizer, steps, schedule and train mode, with cross-entropy on 10% labeled source rows.
  - Output: `results/anatomy/quic/infer_{lame,sar,sar_o43,sar_o44,shot_s0,shot_s1,shot_s2,shot_ctrl_s0}/`.
- `scripts/anatomy/b13_robust_tta_tls.py`: LAME and SAR on CESNET-TLS-Year22. Start model `exps/cesnet_mm_repro_w16_nw2` week 16, with
  run_inference's loader: 10% sample, seed 42, batch 64. true_labels are identical to static/TENT; checked.
  Weeks 41-52 (final quarter) plus week 30; the budget did not allow the whole year.
  Output: `results/inference_repro/week_16_{lame,sar}/`.
- Summaries (CPU), with the same aggregation code as Sec. 6:
  - QUIC: `scripts/anatomy/p23_quic_robust_tta.py` -> `results/anatomy/paper/p23_quic_robust_tta.json`. Rows and metric are p14's;
    never-changed stats come from p15.main, run read-only. Job 1205977.
  - TLS: `scripts/anatomy/p24_tls_robust_tta.py` -> `results/anatomy/paper/p24_tls_robust_tta.json`. a1_adaptation_damage with p5's
    step rule. Job 1205711.
  - Reproduction check: AdaBN and TENT in both summaries match the existing numbers exactly: p14 0.642 / 0.399; p15 -0.023 / -0.170;
    all-rows p5 -0.034 / -0.244; TLS a1_tls_v2 +0.005 / -0.020.
- GPU jobs:
  - QUIC: 1205436 (LAME); 1205447, 1205527, 1205528 (SAR order 42); 1205438, 1205523 (SAR orders 43/44, last 12 weeks);
    1205448, 1205449 (SHOT seed 0); 1205524, 1205525 (seeds 1/2, last 12 weeks); 1205526 (SHOT control, last 12 weeks).
  - TLS: 1205381, 1205382, 1205464-1205467.
  - Cost: about 13 GPU-h allocated. That includes about 1.2 h lost on a node that hung at start-up (n-602; the jobs were requeued
    with the node excluded).

## Numbers

### CESNET-QUICEXT-25
Rows: the repair-pool rows, 24.6k-122k per week. Last 12 weeks = 2025-W10..W22. Static: last 12 weeks 0.655, year 0.759.

| method | last 12 wk | d vs static | d vs matched control | never changed, mean dF1 [95% CI] | harmed share | jumped, after the jump | year |
|---|---|---|---|---|---|---|---|
| LAME | 0.619 | -0.035 | -0.035 (control = static) | -0.020 [-0.034, -0.007] | 0.09 | -0.035 | 0.727 |
| SAR, order 42 | 0.597 | -0.058 | -0.045 vs AdaBN; +0.198 vs TENT | -0.051 [-0.106, -0.011] | 0.21 | +0.077 | 0.678 |
| SAR, 3 orders | 0.597 +- 0.003 | -0.058 | | -0.048 to -0.051 | | | |
| SHOT, seed 0 | 0.228 | -0.426 | -0.402 vs SHOT control (0.630) | -0.400 [-0.548, -0.257] | 0.76 | -0.359 | 0.287 |
| SHOT, 3 seeds | 0.230 +- 0.003 | -0.425 | | -0.389 to -0.402 | | | |
| SHOT control | 0.630 | -0.024 | | -0.020 [-0.034, -0.009] | 0.13 | | |
| existing: AdaBN / TENT | 0.642 / 0.399 | -0.013 / -0.256 | | -0.023 / -0.170 | | | |

Column notes:
- Never-changed mean dF1 and harmed share are FQ values: 16 apps, 172 app-weeks with Ntrue >= 30. Harmed = dF1 < -0.05.
- All 50-app test rows (p5 rows), never changed: LAME -0.021 [-0.034, -0.009]; SAR -0.101 [-0.209, -0.020]; SHOT -0.461.

Weekly results:
- No new method is above static in any of the 30 weeks. Best weeks: LAME -0.015, SAR -0.022, SHOT -0.381.
- Week of the Google jump (2025-W08): LAME -0.035, SAR -0.090, SHOT -0.431.

Per app, never-changed apps (FQ mean dF1):
- LAME lowers 2 of 16 apps by more than 0.05: microsoft-substrate -0.10, revolut -0.06.
- SAR lowers 4: revolut -0.77, google-conncheck -0.29, microsoft-substrate -0.14.
- SHOT lowers 13 of 16, three of them by more than 0.8.
- SAR resets 1-6 times per week on QUIC, 0 times on TLS.

### CESNET-TLS-Year22
Final quarter, weeks 41-52; dF1 vs static on the same rows (a1 protocol, 180 apps).

| method | FQ d macro-F1 | never changed, mean dF1 [95% CI] (37 apps) | harmed share | jumped, after the jump |
|---|---|---|---|---|
| LAME | -0.011 | -0.004 [-0.008, -0.001] | 0.00 | -0.020 |
| SAR | -0.004 (vs AdaBN -0.009) | -0.021 [-0.028, -0.014] | 0.12 | +0.011 |
| existing: AdaBN / TENT | +0.005 / -0.031 | -0.020 / -0.025 | 0.11 / 0.18 | +0.025 / -0.041 |

- Weekly: LAME and SAR are not above static in any final-quarter week. LAME ranges -0.014..-0.006 and SAR -0.017..+0.001.

## What it means for the paper
- **Confirm.** Sec. 6's conclusion is unchanged, and it now covers the methods a reviewer would name for this failure mode:
  - Output-only TTA (LAME) keeps the features, which yields the smallest harm on never-changed apps of any method tested. It is
    still significantly below zero on both datasets, and it does not help the apps that jumped.
  - Robust TTA (SAR) is far better than TENT on QUIC. Against its no-update control (AdaBN batch statistics), its updates still
    lower macro-F1. It gains on jumped apps (+0.08 QUIC) but loses on never-changed apps by more.
  - Source-free UDA (SHOT) collapses on QUIC; 3 seeds agree to within 0.003. Its matched control stays near static, so the loss
    comes from the adaptation. This is consistent with SHOT's diversity term, which pushes predictions toward a balanced class
    mix that the application mix does not have. That is not tested here; do not state it as the cause.
- S6-5's count ("five of the eight methods lower them beyond their controls") becomes "eight of the eleven" on QUIC if the three
  are added: LAME, SAR and SHOT all exceed their controls.
- Caveats:
  - TLS covers the final quarter only (no full-year TLS line in the figure).
  - SAR adapts every BN layer, not SAR's layer subset.
  - SHOT adapts on the scored rows (transductive, as SHOT is defined). It still collapses, so this can only flatter it.

## Proposed paper text (number-light; the author's style)
S6-1, method list. Add after "(DANN)":
> ... and three methods designed to leave unchanged classes alone or to adapt without the source data: output-only correction
> (LAME), robust test-time adaptation (SAR) and source-free adaptation (SHOT) \cite{boudiaf2022lame,niu2023sar,liang2020shot}.

Adding these changes "eight methods" to "eleven methods" in S6-1 and S6-F1. Alternative: keep the eight in the figure and add one
sentence at the end of S6-5:
> Methods designed to protect unchanged classes do not avoid this. Output-only correction (LAME), which leaves the model's features
> untouched, lowers them least of all methods, and robust test-time adaptation (SAR) lowers them less than TENT, but both stay
> below the static model in every week of both datasets, and source-free adaptation (SHOT) collapses
> \cite{boudiaf2022lame,niu2023sar,liang2020shot} (Appendix~\ref{app:neverchanged}).

Bib keys to add (new_refs.bib, verify):
- Boudiaf et al., "Parameter-free Online Test-time Adaptation", CVPR 2022.
- Niu et al., "Towards Stable Test-Time Adaptation in Dynamic Wild World", ICLR 2023.
- Liang et al., "Do We Really Need to Access the Source Data? Source Hypothesis Transfer for Unsupervised Domain Adaptation", ICML 2020.

## NUMBERS block (for the orchestrator)
```
- A5e (N25, 2026-11-15; b12_robust_tta_quic.py / b13_robust_tta_tls.py, paper defaults, no target labels; summaries
  p23_quic_robust_tta.json (job 1205977), p24_tls_robust_tta.json (job 1205711)). QUIC (source_final, p14 pool rows, last 12
  weeks; static 0.655): LAME 0.619 (-0.035; control = static), SAR 0.597 +- 0.003 over 3 stream orders (-0.058; vs AdaBN -0.045,
  vs TENT +0.198), SHOT 0.230 +- 0.003 over 3 seeds (-0.425; matched control, same steps on labeled source rows, 0.630, so
  adaptation -0.40). Never changed (p15 rule, FQ, 16 apps/172 app-weeks): LAME -0.020 [-0.034, -0.007], SAR -0.051
  [-0.106, -0.011], SHOT -0.400 [-0.548, -0.257], SHOT control -0.020; jumped after the jump: LAME -0.035, SAR +0.077, SHOT -0.359.
  No method above static in any of 30 weeks. Year means: LAME 0.727, SAR 0.678, SHOT 0.287 (static 0.759).
  TLS (wk16 MM, a1 rows, weeks 41-52 only): FQ dMacroF1 LAME -0.011, SAR -0.004 (vs AdaBN -0.009); never changed LAME
  -0.004 [-0.008, -0.001], SAR -0.021 [-0.028, -0.014]; no FQ week above static. Recipe deviations: SAR adapts every BN layer
  (no top-stage counterpart); SHOT adapts on the week's pool rows; TLS final quarter only.
```
