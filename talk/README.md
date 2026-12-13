# ETC degradation talk: Beamer deck

Talk on the IMC '27 paper, given Sun 29 Nov 2026. Imported on 13 Dec 2026 from the final Overleaf zip
(`da4etc_seminar_talk.zip`). `etc_talk_v3.pdf` is the compile of this `main.tex` (13 Dec): 41 frames, 46 pages. The 25 Nov
compile is `../archive/talk/etc_talk_v2.pdf`.

## Build
- pdflatex, biber, pdflatex, pdflatex. Overleaf runs this automatically.
- Local build: TinyTeX (`env/tinytex_root/.TinyTeX/bin/x86_64-linux`). On 13 Dec, `tlmgr` added beamer, biblatex, biber,
  textpos, courier, palatino and helvetic. Build in a scratch copy, not in `talk/`.
- 16:9 (`aspectratio=169`), to match the opening video. Delete the option for 4:3.

## Slides
Frame numbers match the footer. PDF page = frame (1-9), +1 (10-16), +2 (17-18), +3 (19), +4 (20), +5 (21-41).
Frames 9, 16, 18, 19 and 20 have two steps.

| section | frames |
|---|---|
| Introduction | 1 title, 2 ETC, 3 decay in the wild, 4 the question, 5 SNI and ECH, 6 contributions |
| Data | 7 datasets, 8 what the model sees, 9 observed degradation (then: "with ECH, nobody sees it") |
| Domain Adaptation | 10 "So what can we do?", 11 MNIST-M, 12 DANN, 13 what was tested, 14 adaptation = static |
| Anatomy of the Drift | 15 feature vs. label-mix drift, 16 the degradation (gray line, then `fig_hero`), 17 jumps add up to a slope |
| Case Studies | 18 where the loss comes from (client x host, then own change vs. collateral), 19 Google 17 Feb, 20 docker-registry (size violins), 21 firefox-settings, 22 why alignment can't fix a jump, 23 week-10 DANN |
| Lab Labels | 24 "Solutions, revisited", 25 lab loop, 26 app-mix correction, 27 lab labels close half the gap, 28 limitations |
| Conclusion | 29 take-home, 30 references (one page) |
| Backup | 31 adaptation hurts stable apps, 32 step or ramp, 33 week 10, 34 new vs. prior CESNET studies, 35 were the methods tuned, 36 measurement artifacts, 37 robustness, 38 label-free detection, 39 lab budget cost, 40 can a lab script every label, 41 server IPs or DNS |

## Open items
Every result below is in `../talk_assets/v3/REPORT.md` (25 Nov), data in `../talk_assets/v3/data/`.

| frame | in the deck now | result ready |
|---|---|---|
| 1 | `\date{November 29, 2026}` | set the next talk's date |
| 14 | red `\todo{weekly oracle}`; TLS oracle only for the last weeks, none on QUIC | A: TLS weekly retraining, every flow labeled: 0.89-0.94 every week through week 51, 0.916 over weeks 41-52 (= paper). QUIC same-week retraining only ties static (0.654 vs 0.655); use fine-tuning on every labeled flow: 0.847 over the last 12 weeks (= paper). `maint_tls.csv`, `maint_quic.csv`. Redraw `fig_maintenance_wide.png` (`scripts/slide_figs2.py`). |
| 35 | red `\todo{running}` for DANN λ 0.3, 1.0 | D: λ 0.3 = 0.639, λ 1.0 = 0.643 (rerun; the paper's run 0.638), all below static 0.655. The rerun noise (0.005) is as large as the λ differences. |
| 35 | QUIC only | F: TLS at batch 256: TENT 0.595 -> 0.618, CoTTA 0.557 -> 0.614 (static 0.625). |
| 19, notes | "~800 B less in the first 10 server packets" | C: Google full handshakes -759 B (6,163 -> 5,404 B, paper window); the 18 apps -536 B; resumed handshakes unchanged. G: CT shows the same certificates and intermediates on 10 and 17 Feb; serving WE2 instead of WR2 (831 B shorter) would fit, but CT cannot show it. |
| 33, notes | "with λ = 0, +0.058 of +0.064 remains" (old backbone, accuracy) | E: current backbone, macro-F1, 5 of 19 weeks: after week 10 DANN is +0.068 over static; alignment +0.083, retraining alone -0.015. |

Not on any slide yet: H, the solution ladder (TLS gap closed: -6% naive -> 50% from the static model -> 88%), and I, what does not work.

## Causes (frame 18)
`scripts/causes_split.py` -> `data/causes_split.json`. Same step apps and weights as the paper's Fig. causes; no refit.
- Own change vs. collateral: each app's F1 drop = recall part (its own flows missed) + precision part (others' flows called
  this app), an exact Shapley split.
- Client x host, of the recall part: a post-step flow has a new client (host) if its TLS fingerprint (server AS) is at least
  3x more common among the app's flows after the step. The recall drop splits exactly over the four groups.

| share of the F1 lost in steps | same client & host | new client, same host | same client, new host | both new | collateral | too few flows |
|---|---|---|---|---|---|---|
| TLS w/o artifacts (62 apps) | 45% | 9% | 5% | 2% | 37% | 3% |
| TLS, all steps (83) | 46% | 8% | 4% | 2% | 35% | 5% |
| QUIC (28) | 47% | 10% | 0% | 0% | 30% | 13% |

These differ from the paper's classes (47% same client & network, 25% collateral). The paper also requires a server-side test
and a 60% precision share for "collateral"; these splits use no such rules.

## Figures (`media/`, 42 PNGs, 25 used)
- **Paper figures** (identical to `../figs/anatomy/paper/` on 13 Dec): `fig_adaptation`, `cases`, `causes`, `decomp`,
  `detector`, `examples`, `feb17_hourly`, `hero`, `june22`, `maintenance`, `prior`, `repair`, `stepmap`, `week10`.
- **`../talk_assets/media/`** (25 Nov run): the `*_slide.png` re-exports, `fig_hook_macro`, `fig_flow_example(_after)`,
  `fig_mnistm`, `fig_week10_dann`.
- **`scripts/slide_figs.py`** -> `fig_intuition_flow`, `fig_static_decay`
  (`python scripts/slide_figs.py media talk_assets_report/weekly_macro_f1_tls_static.csv`).
- **`scripts/slide_figs2.py`** -> `fig_maintenance_oracle`, `fig_maintenance_wide`, `fig_google_f1`, `fig_docker_f1`,
  `fig_docker_flows`, `fig_causes_nolegend` (`python scripts/slide_figs2.py media ../talk_assets/data/a3_flow_example.json`).
- **`scripts/slide_figs3.py`** (13 Dec) -> `fig_causes_2x2`, `fig_causes_self` (from `data/causes_split.json`) and
  `fig_docker_violins` (from `data/docker_sizes.npz`, made by `scripts/docker_sizes.py`, SLURM job 1440193: every
  docker-registry test flow of weeks 24-29, 18,070 before and 19,414 after).
- **`scripts/toy_dann.py`** -> `fig_toy_dann`: synthetic points, an illustration, not data.
- **No script:** `fig_case_firefox`, `fig_case_docker` (crops of `fig_cases`), `fig_examples_tls` (TLS row of
  `fig_examples`), `fig_lab_loop`.
- **Unused** (sources of the crops and slide versions, or replaced on 13 Dec): `fig_case_docker`, `cases`, `causes`,
  `causes_slide`, `causes_nolegend`, `decomp`, `docker_flows`, `examples`, `flow_example(_after)`, `hero`, `hook_macro`,
  `maintenance`, `maintenance_oracle`, `maintenance_slide`, `repair`, `stepmap`.

## Opening video
- `scripts/opener.py` (Manim Community): 47.5 s, 1080p30, silent.
  - Render: `manim -r 1920,1080 --fps 30 opener.py S1Wire S2Decay S3Labels S4Title`.
  - Join: `ffmpeg -f concat -safe 0 -i list.txt -c copy etc_opener_v3.mp4`. The mp4 is not in this folder.
- `WEEKLY_F1` = the paper's Fig. 8 static line (`talk_assets_report/weekly_macro_f1_tls_static.csv`).
- The steepest drop, in weeks 25-26, coincides with the 22 June measurement artifact.
- It ends on two questions, then white: cut to the title slide.

## Data
`data/` (13 Dec): `causes_split.json`, `docker_sizes.npz`.

`talk_assets_report/`:
- `REPORT.md`: copy of `../talk_assets/REPORT.md`, synced 13 Dec. The 11:00 snapshot is in `../talk_assets/dist/talk_assets_25Nov_1100.zip`.
- `labels.csv`: reviewed label kinds (frame 40). This is the only copy.
- `labels_firstpass.csv`: equals `../talk_assets/labels.csv`.
- `weekly_macro_f1_tls_static.csv`: the opener's values.

## History
- **v1 -> v2 (25 Nov):**
  - Moved to 16:9 and removed the navigation symbols.
  - The cliff reveal became one two-step frame.
  - Spoilers cut: the prior-work "on our year" column and the client-update question.
  - Fact-check fixes:
    - DANN +0.02 on TLS;
    - "about half of degraded apps";
    - "largest share";
    - "in emulation" wherever the lab result appears;
    - DNS marked as our view;
    - FS-Net vs. the all-steps row.
  - New refs: Trevisan TOIT'23 and Hajda IFIP Networking'26, both cited. Nawrocki CoNEXT'22 is in `references.bib` but not cited.
- **After v2:**
  - firefox-settings is back in the main talk (21).
  - The navigation bar has seven sections (v2 had six).
  - `TODO_agent.md` was the 25 Nov brief for `talk_assets/v3`; all of it was delivered.
- **13 Dec:**
  - Frame 18: the four paper classes are replaced by two exact partitions, client x host and own change vs. collateral
    (see Causes).
  - Frame 20: per-packet size violins over all flows, instead of the median flow.
  - Silent decay made explicit:
    - frame 4: "ECH encrypts the SNI" in bold;
    - frame 5: "No labels: the decay is silent";
    - frame 9, step 2: "With ECH, nobody sees it";
    - take-home: a separate item.
  - Frame 21 notes: firefox-settings is the "same client, new host" cell.
