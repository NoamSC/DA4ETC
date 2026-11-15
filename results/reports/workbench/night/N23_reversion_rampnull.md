# N23: do steps revert, and does the step rule survive a ramp null and noise weights? (N10 a4(i), a7)

Ran: `scripts/anatomy/p22_reversion_rampnull.py` (new; SLURM cpu-killable job 1205316, rc 0, 3 min, NSIM 500, seed 0)
-> `results/anatomy/paper/p22_reversion_rampnull.json`. Same panels, fits and paper rule as p1_side_by_side (anat_common.fit_all +
gate_steps; THR 0.15; Ntrue >= 30): TLS = CESNET-TLS-Year22 week-16 source (figs_repro/isolation_scores_cache.npz), "TLS w/o" = minus
the 15 artifact steps of weeks 25-26 (A9); QUIC = CESNET-QUICEXT-25 `source_final` (QS2). Counts reproduce A1/QS2 exactly
(TLS 83/137, TLS w/o 68/122, QUIC 28/33, QUIC w/o W08 10/15). Not done: N10 a4(ii) embedding displacement and a7's
two-step / piecewise-linear alternative (not in this task).

## (1) Reversion (a4(i)): steps do not revert. CONFIRMS "and stays there"
Pre-step level = fitted pre-step mean. Post-step window: median 19 weeks (TLS), 14 (QUIC).

| | TLS w/o artifact (68 step apps) | TLS all (83) | QUIC (28) | QUIC w/o W08 (10) |
|---|---|---|---|---|
| last 4 weeks within 0.05 of pre-step level | 0 | 0 | 0 | 0 |
| last 4 weeks within 0.10 | 3 (4%) | 4 (5%) | 0 | 0 |
| 3-week mean ever within 0.05 (sustained) | 3 (4%), median run 2 wk | 3 | 0 | 0 |
| 3-week mean ever within 0.10 | 17 (25%), median run 3 wk | 19 | 0 | 0 |
| any single week within 0.05 | 10 (15%) | 12 | 2 (7%) | 2 |
| last 4 weeks win back >= 50% of the step | 3 (4%) | 3 | 0 | 0 |
| recovered fraction, median [IQR; p90] | 0.00 [-0.07, 0.05; 0.36] | 0.00 [-0.06, 0.07; 0.36] | -0.02 [-0.08, 0.01; 0.08] | -0.02 |

- Apps that come back (TLS): sumava-camdata (0.91 -> 0.25 at W20, back to 0.79 by year end; >= 75% recovered), obalky-knih
  (0.95 -> 0.75 at W30, 0.90 at the end), unpkg (0.71 -> 0.54 at W35, 0.65); bitdefender-nimbus (and bing in the full TLS set) end
  within 0.10 but recover < 15% of the step. snapchat touches the old level for 2 weeks, then falls back. QUIC: none
  (facebook-messenger and usercentrics touch it for a single week).
- The 0.10-tolerance rows mostly count noise around small steps (the gate is 0.10, so pre - 0.10 sits just above the post level);
  the relative row (>= 50% recovered) is the clean one.
- docker-registry (Reviewer A's example): 0.99 -> 0.04 at W27, last 4 weeks 0.105: recovered 7% of the step. It "climbs" but stays
  0.89 below its old level.

## (2) Ramp null (a7): false-step rate well below the observed share. CONFIRMS
Each degraded app replaced by its fitted ramp + noise; the paper rule (BIC + loss >= 0.10) applied; drop recomputed against the real
source F1 (86-99% of synthetic series stay degraded). Rate = steps among still-degraded synthetic series. p = share of 500 null
replicates with a step fraction >= observed (all at the floor, 0.002).

| null noise (paper rule; BIC only in brackets) | TLS w/o artifact | TLS all | QUIC | QUIC w/o W08 |
|---|---|---|---|---|
| observed step fraction | **56%** (70%) | 61% (73%) | **85%** (91%) | 67% (80%) |
| ramp + permuted residuals (block 1) | 6% (11%) | 7% (12%) | 6% (10%) | 10% (17%) |
| ramp + residuals permuted in 4-week blocks | 23% (34%) | 26% (37%) | 32% (37%) | 29% (40%) |
| ramp + AR(1) residuals | 21% (30%) | 23% (32%) | 22% (27%) | 27% (38%) |
| ramp + 4-week blocks of the better model's residuals | 9% (15%) | 9% (16%) | 8% (13%) | 14% (24%) |
| ramp + AR(1) of the better model's residuals | 10% (16%) | 10% (16%) | 8% (11%) | 14% (20%) |
| ramp-classified apps only, worst of the five (n 37 TLS / 3 QUIC) | 9% (12%) | same | 3% (3%) | same |
| null p95 of the step fraction, worst case | 29% | 32% | 42% | 47% |

- The block-4 and AR(1) rows with ramp residuals are upper bounds: for a real step app the ramp residual is itself step-shaped
  (a sawtooth), and blocks/AR(1) keep part of it. Using the better model's residuals removes that and gives 8-14%.
- Old note in A1 (14.5% TLS / 8.6% QUIC, BIC only, old QUIC model) is in line with the block-1 BIC row (12% / 10%).
- Even the most conservative null (TLS 23%, QUIC 32%) is less than half the observed share, and no null replicate reaches it.

## (3) Heteroscedastic refit (a7): step share and lost-F1 share move by <= 4 points. CONFIRMS
Weighted step (weighted means) and weighted ramp (WLS), weights 1 / [p(1-p)/Ntrue], p = 3-week rolling median F1 clipped to
[0.05, 0.95] (same weights for both models); degraded set unchanged; gate on the weighted levels. Also weights = Ntrue only.

| | TLS w/o artifact | TLS all | QUIC | QUIC w/o W08 |
|---|---|---|---|---|
| unweighted (paper): step apps / fraction / lost F1 in steps | 68 / 56% / 66% | 83 / 61% / 70% | 28 / 85% / 85% | 10 / 67% / 69% |
| binomial weights | 65 / 53% / 64% | 78 / 57% / 68% | 29 / 88% / 87% | 11 / 73% / 72% |
| Ntrue weights | 66 / 54% / 63% | 79 / 58% / 67% | 29 / 88% / 87% | 11 / 73% / 72% |
| same verdict as unweighted (binomial) | 103 of 122 | 116 of 137 | 32 of 33 | 14 of 15 |

- TLS w/o, binomial: 11 steps lost (accuweather, facebook-graph, facebook-web, github, google-translate, hicloud-conncheck,
  obalky-knih, opera-autoupdate, seznam-email, snapchat, unpkg), 8 gained (adobe-cloud, google-ads, npm-registry,
  nvidiagfe-services, owncloud, slack, vimeo, visualstudio-insights); of the 57 kept, 46 keep the same step week. QUIC: + connectad.
- BIC-only rule under binomial weights: TLS w/o 70% / 73%, QUIC 94% / 93% (up from 70% / 91%).
- F1 is not a binomial proportion (precision enters too); the weights are an approximation, and the Ntrue-only variant agrees.

## Meaning for the paper
- "stays there" / "non-reverting": supported. On CESNET-TLS-Year22 3 of 68 step applications win back half their step by the end
  of the year (none returns within 0.05); on CESNET-QUICEXT-25 none of 28 does. Keep the claim; name the exceptions in the appendix.
- Steps vs ramps: the rule rarely calls a ramp a step (6-10% with realistic noise, at most 23% TLS / 32% QUIC with the most
  conservative noise), against 56% / 85% observed. Weighting weeks by their sampling noise changes the shares by at most 4 points.
  Reviewer A's W4 ("the null is weak") is answered; the 9-11% shuffled control can stay in the text with the ramp null beside it.

## Proposed paper text (number-light; numbers go to a footnote / appendix)
Sec. 4, after the shuffled-week footnote sentence (proposal, not applied):
> Steps are also not an artifact of fitting a gradual decline: when each degraded application's fitted ramp is given back its own
> week-to-week noise, the rule finds far fewer steps than in the data, and weighting each week by its sampling noise leaves the
> shares nearly unchanged.\footnote{False-step rate under a ramp null (fitted ramp plus the application's residuals, permuted in
> 4-week blocks or as AR(1) noise): 9-10\% for CESNET-TLS-Year22 and 8\% for CESNET-QUICEXT-25 (at most 23\% and 32\% when the
> residuals keep the step's own shape), against 56\% and 85\% observed. With weights from the binomial variance of each week's
> F1: 53\% and 88\% of degraded applications step, carrying 64\% and 87\% of the lost F1.}

Sec. 4 (or App.), for "stays there":
> Once an application steps, it rarely comes back: by the end of the observation window, almost none of the applications that
> stepped has regained half of what it lost.\footnote{3 of 68 on CESNET-TLS-Year22 (sumava-camdata, obalky-knih, unpkg) and none of
> 28 on CESNET-QUICEXT-25; none returns within 0.05 F1 of its level before the step.}

## NUMBERS block (for the orchestrator; A1 notes, replacing the "Specificity against ramps" bullet)
- Reversion, ramp null, heteroscedastic fit (N23; `scripts/anatomy/p22_reversion_rampnull.py`, job 1205316, 2026-11-15, NSIM 500,
  QUIC source_final -> `results/anatomy/paper/p22_reversion_rampnull.json`; paper rule, same apps as A1/QS2):
  - Reversion (pre = fitted pre-step level): TLS w/o artifact 68 step apps: last-4-week mean within 0.05 of pre 0 (within 0.10:
    3); >= 50% of the step won back 3 (4%: sumava-camdata, obalky-knih, unpkg); sustained 3-week return within 0.05 3 apps, median
    2 weeks; median recovered fraction 0.00 [IQR -0.07, 0.05]. QUIC 28: 0 on every criterion (median -0.02). Full TLS (83): same 3
    apps >= 50%. docker-registry recovers 7% (0.99 -> 0.04 -> 0.105).
  - Ramp null, paper rule (BIC only), false-step rate among still-degraded synthetic series, TLS w/o / QUIC: permuted residuals 6% /
    6% (11% / 10%); 4-week blocks of the better model's residuals 9% / 8%; AR(1) of the better model's residuals 10% / 8%; upper
    bound with ramp residuals (step-shaped for step apps): 4-week blocks 23% / 32%, AR(1) 21% / 22%. Observed 56% / 85%; p 0.002
    (floor at 500) in every variant. Supersedes "14.5% / 8.6%".
  - Heteroscedastic (weights 1 / [p(1-p)/Ntrue]): TLS w/o 65 of 122 = 53%, 64% of lost F1 (paper 56% / 66%); TLS all 57% / 68%;
    QUIC 29 of 33 = 88%, 87% (paper 85% / 85%); QUIC w/o W08 11 of 15. Ntrue-only weights: TLS w/o 54% / 63%, QUIC 88% / 87%.
