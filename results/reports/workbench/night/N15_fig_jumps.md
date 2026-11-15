# N15: fig_jumps QUIC panel (N10 item c1)

Verdict: **confirm c1 and fix it.** openx is not a gated step on source_final. It is replaced by **uber** (gated step in 2025-W14).
All 8 apps now shown pass the paper step rule. The redrawn figure matches the approved caption without any change.

## What was run
- `scripts/anatomy/p4_fig_jumps.py` (edited): `QUIC_APPS` openx -> uber, listed in step order. A new `gated()` (= p1 'gated' rule:
  drop > 0.15, BIC step, fitted loss >= GATE 0.10) and an assert in `main()` stop the script if a shown app is not a gated step.
  The docstring now names the model (quic_data.SRC_RUN = source_final). Run on the login node (about 1 min, no job).
- Outputs: `figs/anatomy/paper/fig_jumps.png` (redrawn) and `results/anatomy/paper/p4_fig_jumps.json` (values and fits).
- Archived first (cp, logged in archive/MOVES.tsv): `archive/figs/anatomy/paper/fig_jumps.2026-11-15_with_openx.png` and
  `archive/results/anatomy/paper/p4_fig_jumps.2026-11-15_with_openx.json`. paper/figs/ was not touched.
- Check script (scratch, not repo): it refit all 50 QUIC apps on source_final. It finds 28 gated steps (= QS2 A1: 28, 18 in W08).

## Gated-step check (fit = anat_common.fit_all, same rows as p1/QS2 A1; TLS = week-16 MM cache, weeks 17-52)
| dataset | app | step week | fitted F1 pre -> post | drop | gated | note |
|---|---|---|---|---|---|---|
| TLS | adobe-notifications | 2022-W22 | 0.91 -> 0.08 | 0.98 | yes | not exposed (A9) |
| TLS | docker-registry | 2022-W27 | 0.99 -> 0.04 | 1.00 | yes | not exposed |
| TLS | adobe-updater | 2022-W35 | 0.94 -> 0.31 | 0.74 | yes | exposed 0.145, step outside W25-26: kept by the A9-corrected rule |
| TLS | firefox-settings | 2022-W44 | 0.86 -> 0.01 | 0.96 | yes | exposed 0.11, step outside W25-26: kept |
| QUIC | google-pay | 2024-W51 | 0.86 -> 0.53 | 0.41 | yes | |
| QUIC | google-hangouts | 2025-W06 | 0.88 -> 0.31 | 0.85 | yes | |
| QUIC | google-calendar | 2025-W08 | 0.92 -> 0.04 | 0.90 | yes | 17 Feb |
| QUIC | **uber** (new) | 2025-W14 | 0.62 -> 0.26 | 0.55 | yes | 30 weeks present; taxonomy class "client" (b1_quic_taxonomy: n 282 / 336 flows, F1 0.57 -> 0.27, recall 0.41 -> 0.17) |
| QUIC | openx (removed) | 2025-W09 | 0.87 -> 0.83 | 0.09 | **no** | not degraded (= A7b) |

The QUIC numbers for google-pay, google-hangouts and google-calendar changed from A4 because A4 is from the old model (e.g. google-pay was 0.50 -> 0.01).

Why uber: the non-Google, non-W08 gated steps on source_final are facebook-messenger and facebook-media (W45), joinhoney (W09),
cloudflare-cdnjs and google-colab (W12), uber (W14), and usercentrics and chrome-remotedesktop (W20).
- facebook-messenger recovers in W48-49 and then falls again (transition width 17 weeks), so it is not a single step.
- joinhoney is missing in W07-W08 (fewer than 30 flows) and steps in W09, so it would look like part of 17 Feb. Its taxonomy is "insufficient".
- cloudflare-cdnjs loses only 0.18.
- usercentrics has the cleanest step, but it is in W20 with only 3 weeks after it, and its loss is precision only (collateral).
- uber steps mid-panel (April), has 9 weeks after the step, and loses recall on its own flows.
- The coordinator's N1 suggestion (uber) agrees with this choice. I checked it independently above.

## Visual check (PNG read)
- Nothing is clipped. The legends (3 rows, above each panel), the titles, the y-label, the "17 Feb" label and the Jan 2023 / May 2025 tick labels are all inside the canvas.
- Caption ("Weekly F1 of a static model on four applications per dataset (colored; dashed: fitted step) and its macro-F1 over
  all applications (gray) ... Each application loses F1 in a single step in its own week.") still describes the figure. The 4 QUIC steps fall in 4 different weeks (W51, W06, W08, W14).
- Sec. 4 text (`04 - anatomy.tex` l.49, 52) is still correct: on QUIC the gray macro-F1 drops in the 17 Feb week.
- Weakness: uber's weekly F1 before the step is noisy (0.53-0.76), so its step is less crisp than the others. The right panel is also busier around Feb-Apr. If the author prefers a crisper but late step, swap uber for usercentrics (one line in `QUIC_APPS`).

## Not changed (other items, flag only)
- y-label "F1 of the frozen model" and titles "trained on week 16 / 2024-W41" are still there (N10 c6: "static model", no shorthand).
- `results/reports/workbench/drafts/05_why.tex` S5-11 plan still lists openx as a collateral case, which A7b rejected.

## Proposed paper text
None needed. The caption and the Sec. 4 sentences stay as approved.

## NUMBERS block (replace the A4 table's QUIC rows and header lines)
```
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
```
