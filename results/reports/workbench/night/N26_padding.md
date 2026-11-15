# N26: padding robustness of the static models (N10 items b7, d5)

Status: done. Verdict: **partial**. The static models are very brittle to small server-side size changes (this confirms reviewer C's
premise, W3/W4). But the brittleness is spread over almost every application and **does not predict which applications later step**
(AUC 0.44-0.58, all n.s.). So the steps reflect *which servers changed*, not which applications the model represents fragilely.

## What ran
- Script `scripts/anatomy/p22_padding_robustness.py` (new). It reuses p18's `Model`, `flight`, and `reshape_flight`, and p1's step rule
  (`fit_all` + `gate_steps`). Output: `results/anatomy/paper/p22_padding_robustness.json` (one file).
- Jobs: 1205485 (killable GPU, main, about 6 min, rc 0); 1205511 (killable GPU, `--client` control merged into the same JSON, about 5 min,
  rc 0). Total under 0.25 GPU-h. A CPU smoke test on the login node ran too long and was killed; it wrote nothing.
- Models and rows, same as the panels' source-week reference:
  - CESNET-TLS-Year22 static week-16 model (`cesnet_mm_repro_w16_nw2`) on the week-16 10% test sample: 354,166 flows, 180 apps.
    The model inputs come from the normalized input cache, de-normalized. Predictions equal the stored ones on 0.9998 of flows.
  - CESNET-QUICEXT-25 `source_final` on every labelled 2024-W41 test row: 1,074,538 flows, 50 apps. Predictions equal
    `infer_source_final` on 1.000 of flows.
- Step outcomes reproduce p1 exactly: TLS 174 eligible / 137 degraded / 83 step (68 without the 22 June cluster); QUIC 50 / 33 / 28.
  Here an app also needs at least 30 source-week rows, which leaves 172 TLS apps (81 step).
- Perturbations act on server packets only, at +16, +64, +144 and +256 B. Sizes stay valid: a full-size packet stays full.
  - (a) `tail`: the first server flight grows by d. When the last partial packet overflows, an extra full packet is inserted, as real
    segmentation would do (flight length mod packet size). An extra -144 B condition matches Google's direction.
  - (b) `first10`: every server packet among the first 10 grows by d.
  - (c) `random`: one offset per flow, uniform in [-d, +d], applied to the server packets among the first 10.
  - Main variant: the flow statistics are updated to match (BYTES_REV, PACKETS_REV, PPI_LEN, PHIST_DST_SIZES).
  - `ppi_only` variant: the packet sequence changes and the flow statistics do not.
  - Control: the same (b) and (c) changes applied to client packets.

## Findings
- **Global brittleness.** Base macro-F1 is 0.933 on TLS and 0.886 on QUIC. Macro-F1 drop at +16 / +64 / +144 / +256 B:

  | | TLS | QUIC |
  |---|---|---|
  | (a) end of server first flight | 0.04 / 0.15 / 0.29 / 0.44 | 0.11 / 0.21 / 0.28 / 0.34 |
  | (a) -144 B | 0.28 | 0.31 |
  | (b) every server packet in the first 10 | 0.06 / 0.30 / 0.65 / 0.76 | 0.14 / 0.31 / 0.41 / 0.48 |
  | (c) random +-d per flow | 0.03 / 0.20 / 0.41 / 0.53 | 0.08 / 0.26 / 0.38 / 0.45 |
  | control: (b) on client packets | 0.03 / 0.12 / 0.23 / 0.31 | 0.01 / 0.09 / 0.15 / 0.18 |
  | control: (c) on client packets | 0.02 / 0.06 / 0.12 / 0.17 | 0.01 / 0.07 / 0.13 / 0.18 |

  - The same change costs 2-3x more on server packets than on client packets, even though client packets gain more bytes (fewer of
    them are already at full size).
  - `ppi_only` is within 0.01-0.02 of the main variant (TLS (a) +144: 0.285 vs 0.293; QUIC: 0.278 vs 0.282). The brittleness lives in
    the packet-size sequence, not in the flow statistics.
- **Per application.** Share of apps that lose at least 0.10 recall:

  | | TLS (172 apps) | QUIC (50 apps) |
  |---|---|---|
  | (a) +144 | 77% | 70% |
  | (b) +144 | 98% | 94% |
  | (c) +144 | 100% | 100% |
  | (a) +16 | 15% | 32% |

  - Most sensitive: TLS (a) +144: google-conncheck 0.89, sukl-erecept 0.88, google-fonts 0.87, gitlab 0.84. QUIC (a) +144: whatsapp
    0.96, discord 0.81, firebase-crashlytics 0.79.
- **Sensitivity does not predict later steps.** AUC (Mann-Whitney) of per-app recall loss for step apps vs all other eligible apps:

  | | mean sensitivity over the 12 conditions | (a) +144 | best single scheme |
  |---|---|---|---|
  | TLS, 172 apps / 81 step | 0.56 (p 0.16) | 0.55 (p 0.26) | (a) mean 0.58, p 0.08 |
  | TLS without the 22 June cluster | 0.56 (p 0.19) | | |
  | QUIC, 50 / 28 | 0.47 (p 0.70) | 0.44 (p 0.45) | |
  | QUIC without the Google 2025-W08 cluster, 32 / 10 | 0.55 (p 0.67) | | |

  - QUIC (b) +144 even runs the other way: AUC 0.37 (p 0.12).
  - Step vs ramp among degraded apps: TLS 0.56, QUIC 0.43.
  - Spearman with the size of the drop: TLS 0.08, QUIC 0.02.
  - Partial Spearman given base recall: TLS 0.09 (p 0.24), QUIC -0.11.
  - The client-side control does no better (AUC 0.56 / 0.58).
  - Controls that do carry signal: low source-week recall predicts QUIC steps (AUC 0.74, p 0.004; 0.80 without the cluster), and small
    support predicts TLS steps (-log n: 0.59, p 0.035). Rare or already-weak apps step more; fragile apps do not.
- **Observed events reproduced in size, not in which apps.**
  - Google 2025-W08 cluster (18 apps): synthetic -144 B at the end of the source-week flight costs 17 of 18 apps at least 0.10 recall
    (median 0.30). The observed F1 loss at the step has median 0.34. The rank agreement across apps is weak (Spearman 0.33). Caveat:
    the observed event also removed one full datagram.
  - adobe-updater (observed +82 B at the end of the first flight): synthetic +64 / +144 B cost it 0.36 / 0.79 recall (n 229).
  - docker-registry: robust to + changes (0.03 at +144) but loses 0.43 at -144 B. Its real change (first server packet 1,448 to 96 B) is
    larger than anything simulated here.

## Meaning for the paper (d5 / C-W3)
- Supports the reading "the models key on server-side sizes". Any server reconfiguration of a few dozen bytes can cause a step. This is
  consistent with the case studies (Google, adobe-updater) and with A3c.
- Rebuts "the anatomy is an artifact of which apps the model represents fragilely". Fragility is near-universal and unrelated to step
  occurrence. The step set is decided by which servers changed, i.e. by events in the traffic.
- Not answered here: whether a model on other features (b6) would step on the same events.
- Ethics / evasion (d1): trivial padding of tens of bytes would degrade these models on purpose. Worth one clause in the ethics or
  limitations text.

## Proposed paper text (Limitations or Discussion; number-light)
> The static models are fragile to small changes in server packet sizes. Adding a few dozen bytes to the end of the server's first
> flight, the kind of change behind the case studies, removes a large part of the source week's macro-$F_1$, and the same change on client
> packets costs far less (Appendix~X). This fragility is spread over almost every application and does not predict which applications
> later step, so the steps follow the servers that changed rather than the applications the model represents poorly. The same fragility
> means that padding, such as TLS record padding or QUIC PADDING frames, can degrade these models on purpose.

Appendix table: the macro-F1 table above (TLS and QUIC rows, server vs client), plus one line for the AUCs.

## NUMBERS block (for the orchestrator)
```
## A3d. Padding robustness of the static models (p22; N26)
Script: scripts/anatomy/p22_padding_robustness.py (jobs 1205485 main, 1205511 --client control; killable GPU)
-> results/anatomy/paper/p22_padding_robustness.json. Rows = the panels' source-week reference rows:
TLS static week-16 model on the week-16 10% test sample (354,166 flows, 180 apps; preds = stored 0.9998);
QUIC source_final on all labelled 2024-W41 test rows (1,074,538, 50 apps; = infer_source_final 1.000).
Base macro-F1 TLS 0.933, QUIC 0.886. Server packets only, sizes kept valid (full-size packets stay full); flow stats updated.
Macro-F1 drop at +16/+64/+144/+256 B:
  end of server first flight (overflow inserts a full packet): TLS 0.04/0.15/0.29/0.44; QUIC 0.11/0.21/0.28/0.34 (-144 B: 0.28 / 0.31)
  every server packet in first 10: TLS 0.06/0.30/0.65/0.76; QUIC 0.14/0.31/0.41/0.48
  random per-flow offset in [-d,+d], first 10: TLS 0.03/0.20/0.41/0.53; QUIC 0.08/0.26/0.38/0.45
  control, same on CLIENT packets (first 10): TLS 0.03/0.12/0.23/0.31; QUIC 0.01/0.09/0.15/0.18 (random: TLS 0.02-0.17, QUIC 0.01-0.18)
  packet sequence only (flow stats unchanged): within 0.02 of the above.
Apps losing >= 0.10 recall at +144 B: TLS 77% (flight end) / 98% (first 10) / 100% (random) of 172; QUIC 70% / 94% / 100% of 50.
Does per-app sensitivity predict later steps (p1 gated rule)? No. AUC step vs rest, mean sensitivity over 12 conditions:
TLS 0.56 (p 0.16; 81 step of 172; w/o 22 June cluster 0.56), QUIC 0.47 (p 0.70; 28 of 50; w/o Google W08 cluster 0.55, 10 of 32);
step vs ramp TLS 0.56, QUIC 0.43; Spearman with drop 0.08 / 0.02. Controls: 1 - base recall QUIC 0.74 (p 0.004), TLS 0.55;
-log n TLS 0.59 (p 0.035).
Google W08 cluster (18 apps): synthetic -144 B at the source-week flight end costs >= 0.10 recall in 17/18 (median 0.30; observed step
F1 loss median 0.34; Spearman across apps 0.33). adobe-updater (+82 B observed): +64 / +144 B cost 0.36 / 0.79 recall (n 229).
```

## Needs the author's decision
- Whether to add the evasion clause (padding degrades the model on purpose) to Limitations or to the ethics appendix (d1).
- Whether the appendix gets the table or only the one-sentence summary.
