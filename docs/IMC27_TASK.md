# IMC '27 task (verbatim instructions from Noam, 2026-11-02)

This file is the durable copy of the task (frozen). PATH UPDATE (user, 2026-11-02, single source of truth): the live state, plan
and TODO are in `docs/STATUS.md` (replaces docs/results/IMC27_STATE.md and IMC27_PLAN.md); all paper numbers are in
`docs/NUMBERS.md` (replaces ANATOMY_PAPER_NUMBERS.md and REPAIR_CASE_STUDY.md); this brief moved to `docs/IMC27_TASK.md`.
Wherever the text below names the old paths, use the new ones.

You replace two Claude Code agents that worked on this repo and died mid-task. Everything you need is below and in the repo's docs. Follow CLAUDE.md (run from repo root, SLURM rules, partitions, reference weeks).

=====================================================================
1. THE SITUATION
=====================================================================
- Old paper: "MEDIC: Temporal Domain Adaptation for Encrypted Traffic Classification", NDSS '27 Fall #2164, rejected in round 1.
  - Review A, weak reject: the detector adds almost nothing (0.757 vs 0.753 labeling uniformly); unclear how representative labels would be collected; drift claims rest on one dataset.
  - Review B, reject: no security angle or threat model.
- Decision with my advisor (2 Nov 2026): submit to IMC '27 Cycle 1.
  - Register title + abstract: Tue 10 Nov 2026, 23:59 AoE.
  - Submit: Tue 17 Nov 2026, 23:59 AoE.
  - Full paper: up to 13 pages of text and figures; references and appendix unlimited.
  - Artifact availability must be declared; add an "Open Science" section if not fully available.
  - Rebuttal 26 Jan-2 Feb 2027. A Cycle 1 reject can't go to Cycle 2.
- New paper: the anatomy of drift in encrypted traffic classification is the spotlight, on CESNET-TLS-Year22 AND CESNET-QUICEXT-25.
  - The repair method (MEDIC) becomes a short case study.
  - Lab-realism questions go in as open questions, not new experiments.
- Draft title: "Apps Don't Drift, They Jump: The Anatomy of Encrypted Traffic Classifier Decay".
- Draft abstract (its numbers must be confirmed, see STEP 1-C):
  "Encrypted traffic classifiers lose accuracy after deployment, and the loss is usually treated as gradual drift, to be absorbed by periodic retraining or domain adaptation. We dissect this decay one application at a time, over a year of TLS traffic from a national backbone (180 applications, 2022) and a year of QUIC traffic from the same network (50 applications, 2024-25). The aggregate decline is smooth, but it is made of jumps: 73% of degraded applications on TLS and 91% on QUIC lose accuracy in an abrupt step, typically within two weeks, and on TLS these steps carry 76% of the lost F1. Client updates and server moves explain only 15% of the lost F1. In 47%, the same clients reach the same servers but the traffic itself changes; another 25% is collateral, as one application's changed flows start landing in another. Applications that share serving infrastructure jump together: on QUIC, one change to Google's and Cloudflare's handshakes accounts for 15 of 21 jumps, all in one week. This structure explains why unsupervised adaptation fails: no method we test helps applications that never changed, and the best gains only 0.02 macro-F1. Repair needs labels, and their source matters. Recording applications in a lab and retraining closes about half of the gap to full weekly retraining at 900 labels a week, and up to 85% with more. Evaluations that instead look up labels per flow, which is impossible once the server name is encrypted, overstate repair by up to 0.13."
- Planned open-questions section:
  1. How should a lab record traffic? (clients, OSes, vantage points, script upkeep; our sessions are real users' flows limited to one client/network/day, not a testbed)
  2. What drives the unexplained jumps? (incl. the 22 June 2022 change)
  3. Do other networks look the same? (both datasets come from one backbone)
  4. Can infrastructure-level jumps be anticipated?
  5. New and disappearing apps (we study a fixed set)
  6. How should repair be evaluated? (a shared protocol)

=====================================================================
2. DATA, MODELS, PROTOCOL
=====================================================================
- CESNET-TLS-Year22: /home/anatbr/dataset/CESNET-TLS-Year22/. 180 apps, weeks WEEK-2022-00..52, train/test parquet per week. The schema includes SRC_IP, TLS_JA3, DST_ASN, TIME_FIRST, TLS_SNI.
  - Main source week: 16. Week 1 is secondary. Week 10 is a sensor artifact.
- CESNET-QUICEXT-25: QUIC, Jun 2024-May 2025, 50 apps, Zenodo 10.5281/zenodo.17249078, downloaded and split into 53 weeks.
  - Labels rebuilt with CESNET's servicemap; they match the official labels on 100% of a 4.1M-flow sample.
  - Source week: 2024-W41. Exclude the first two weeks (collection ramp-up) and the outage weeks.
  - Flag a candidate collection change on 27-28 March 2025.
  - User agents are almost always empty, so the lab-session "client" is the sorted TLS-extension fingerprint (~213 values/week). It is coarse; say so.
  - Sampling is a uniform 1:100 with no per-app rebalancing, so rare apps are thin in any one week.
  - Trainer: scripts/anatomy/b1_train_source.py. It mirrors the TLS recipe, but checkpoints are chosen on a validation split from the training data, never on test rows.
  - Cite Mücke et al., "Waiting for QUIC", CoNEXT '25 (there is no dataset paper yet).
- Tor website fingerprinting (third dataset): only 6 snapshots, too few for step-vs-ramp. Report onset timing only: 52 of 102 sites drop (0.15 cutoff), with first drops spread over days 30-270.
- Allot (private ISP): NOT used.
- Backbones:
  - Multimodal_CESNET is the main one. Numbers from an older backbone differ; never mix them.
  - FS-Net is the second backbone, used in the appendix only.
- Metric: FQ = macro-F1 over all apps on the final-quarter weeks (41-52), on the eval rows.
  - Anchors on the same eval rows: static 0.6246; corrected weekly retrain 0.9161 (old 0.935 was on all rows: fix F10).
  - Gap closed = (x - static) / (retrain - static).
- Label rule, the core of the audit: a labeled flow may only be chosen by its TRUE app, the way a lab records a known app. Never by the model's prediction, never as a random live flow.
  - Lab sessions: one client (SRC_IP, else JA3) x one DST_ASN x one day. If a cell has too few flows, widen day -> week, then drop the client limit.
  - Labels from week t-1 repair week t (one-week lag).
  - Recordings come from the "dense pool" (the full 10% embedding dump).
- GPU logistic-regression head: validated against sklearn (max |dF1| 0.0013, agreement >= 99.59%, +/-0.0004 FQ at the default point). Running 200 vs 2000 iterations makes no difference.
  - Rule: one head per comparison, and name the head in every table.
- Step-vs-ramp rule (scripts/analysis/e4_step_vs_ramp_sweep.py):
  - drop = f1_ref - min over present forward weeks (N >= 30); "degraded" = drop > 0.15
  - step = piecewise-constant with a free changepoint (k=3) vs an OLS ramp (k=2), compared by BIC = n ln(SSE/n) + k ln(n)
  - transition width comes from a 4-parameter logistic and does not enter the step-vs-ramp decision
  - the shuffled-week control gives about 29% steps

=====================================================================
3. WHAT THE AUDIT FOUND (docs/audits/LABEL_PROTOCOL_AUDIT.md)
=====================================================================
- Old all-apps (0.786) selected flows by PREDICTED class (flat_bbse_pred, scripts/analysis/flat_bbse_repair.py:118). With lab labels, the same allocation scores 0.660.
- "Uniform" (0.753) and full fine-tune (0.698) bought random live flows.
- Old degraded-apps used true counts in its flag, shot size and threshold. It labeled 607 distinct flows/week, not 305 (F9).
- Leaks with no effect:
  - the DANN checkpoint chosen on scored rows (label-free 0.646 vs 0.641 as run);
  - the weekly-retrain checkpoint chosen on scored rows (0.9196 -> 0.9161 on eval rows).
- F10: the old gap-closed formula mixed row sets (static on eval rows, retrain on all rows), understating every value by ~6% relative.
- Other items: FS-Net degraded-apps used an oracle prior; FS-Net MFWDD grouped by true label; Tor all-apps used random labels with no prior; MM MFWDD and MM Proteus ran on the old backbone; FS-Net rows mixed runs; the FS-Net static row was scored on different rows; the windowed ablation ran at K=10.

=====================================================================
4. RESULTS SO FAR. Do not re-derive; check the docs for exact values.
=====================================================================
Repair (docs/results/LAB_LABELS_SUMMARY.md, LAB_LABELS_PHASE3_TABLE.md, LAB_LABELS_COMPARISONS.md, LABEL_INFLATION.md):
- Detector DROPPED. On the dense pool with the same head, all-apps beats label-free degraded-apps (tau 0.0094, ~138 apps flagged/week) at every K from 5 to 1000, by 0.021-0.032 in 15/15 seed pairs (table G).
- Prior: the frozen week-16 prior beat BBSE on weeks 17-40 (0.8296 vs 0.8234, 21 of 25 combinations). Frozen is the headline; BBSE is a sensitivity row.
- Prior-correction gain:
  - last-layer refit: +0.037 to +0.045 at small budgets, +0.018 at ~100k
  - fine-tune: +0.027 to +0.040, falling to +0.006
  - scratch: +0.038 to +0.043, falling to +0.015
- Five-budget table, BBSE version (FQ, gap closed):
  - ~900/wk: refit 0.769 (49%), LP-FT 0.755, LoRA 0.772, fine-tune 0.774 (51%), scratch 0.643
  - ~4k/wk: refit 0.778, fine-tune 0.798 (60%), scratch 0.727
  - ~17k/wk: refit 0.793, fine-tune 0.811 (64%), scratch 0.791
  - ~54k/wk: fine-tune 0.837, scratch 0.853 (78%)
  - ~100k/wk: fine-tune 0.851, scratch 0.871 (85%)
  Under the frozen prior: fine-tune and scratch tie at ~54k (0.849 vs 0.852); scratch leads at ~100k (0.869 vs 0.857). The three largest grid points use the 8-epoch fine-tune.
- Lab realism costs: realistic sessions -0.014 to -0.026 FQ; a one-week lag -0.006 to -0.009 (label-free arms).
- Fresh weekly recordings and more sessions per app beat extra volume. The K x sessions plateau is 0.827 (69%).
- Recipe ablations and the re-recording interval sweep: done (see the docs).
- Phase 2b package approved before the crash (~42 GPU-h):
  - P3: Proteus on the main backbone, the 13 missing weeks
  - P4: FS-Net static scored on the baselines' rows
  - P8: prototype and open-set rows with label-free flags
  - P6 trigger: a label-free MFWDD trigger count
  P2 (FS-Net DANN) is skipped; report it as run, with a caveat. Also requested: the TLS anchor scored with the same frozen source-prior correction as QUIC's. Status of all of these is unknown; check.

Anatomy (docs/results/ANATOMY_RESULTS.md, ANATOMY_A2_PREREG.md, ANATOMY_PHASEB_PLAN.md):
- A1, unsupervised adaptation (TLS, both backbones):
  - Apps that never changed lose F1 under every method, from about -0.02 (AdaBN) to -0.17 (Proteus) and -0.69 (DroidEvolver++), and are essentially never helped.
  - Unchanged apps carry 9-34% of the total damage. The mechanism is precision loss.
  - Label-free DANN (main backbone) is the only method with a net gain: +0.020 FQ, all of it on apps after their jump, and -0.013 on unchanged apps.
- A2, causes (pre-registered thresholds). Of 83 step apps:
  - "same client and endpoint" (app or server behavior change): 32 apps, 47% of lost F1
  - collateral (other apps' flows land in the app): 31 apps, 25%
  - client update, endpoint/CDN move or mixed: 9 apps, 15%
  - 61% of apps keep their class across 13 threshold variants; 5 of 9 known cases match
  - collateral is NOT label shift: volume explains only 13-14%; an oracle prior lifts collateral precision only from 0.58 to 0.63
- A3, robustness:
  - main backbone: 73% of degraded apps step, carrying 76% of lost F1; median width 1.7 weeks among step apps (4.1 weeks over all degraded apps, which is bimodal)
  - FS-Net: 69% / 71%
  - week-1 source: 68% / 71% excluding the week-10 break
- 22 June 2022: a network-wide shift in packet sizes and size histograms, dated to the day. Flags, end reasons, directions and timestamp resolution are unchanged. CESNET (Jan) knows of no probe change.
  - 24 of 100 step apps fall in weeks 25-26 (p ~ 2e-6). Most are ordinary app changes; 3-5 of 11 testable follow the size shift, including eset-edtd and teamviewer-client (caveat both).
  - Without those 24: 67% / 71%.
- QUIC anatomy:
  - 91% of degraded apps step; median width 0.12 weeks.
  - 15 of 21 steps fall on 17 Feb 2025. Only full TLS handshakes to Google and Cloudflare servers are affected; resumed sessions are untouched. The server's handshake reply got shorter (a shorter certificate chain fits but is unconfirmed).
  - Without those 15: 8 degraded apps remain, 6 of them steps.
  - Decision: report 17 Feb as a dated server-side jump, plus all numbers without those 15. Frame it as apps sharing serving infrastructure jumping together.
- QUIC repair so far:
  - static 0.481
  - weekly retrain anchor 0.654; class-balanced anchor 0.624 raw, 0.770 with the same prior correction
  - refit K=5 0.596 (40% vs 0.770); refit at the largest K 0.692 (73%)
  - full fine-tune at the largest K 0.820 (114-118%)
  - scratch 0.750 is BROKEN: weights went NaN at lr 3e-3. A rerun at lr 1e-3 was approved, justified by stability and validation loss, and labelled as a deviation.
  - Also approved: check the anchors' training logs for the same divergence and rerun at 1e-3 if needed. If the anchors trained fine and the repair still beats them, report QUIC as absolute macro-F1 and gain over static, not gap closed.
  - Stopping on mean per-app recall costs fine-tune 0.010.
  - GPU use was 36.8 of 80 GPU-h.
- Requested of agent 2 before it died (status unknown): the ASN breakdown of the 15 apps; whether any app on those servers didn't jump; the first-flight size change in bytes; whether TLS jumps co-occur among apps sharing a DST_ASN more than chance; the QUIC cause taxonomy with a full vs resumed split; QUIC repair; the final-quarter retrain anchor.

Where things live:
- Code: scripts/anatomy/ and the lab-labels module (path in docs/results/LAB_LABELS_STATE.md).
- Results: results/anatomy/, results/critics_repro/lab_labels/ (points/, points_gpu/, points_dense/, points_dense_gpu/).
- Figures: figs/anatomy/, figs/lab_labels/.
- Old state files: docs/results/ANATOMY_STATE.md, ANATOMY_TASK.md, LAB_LABELS_STATE.md, LAB_LABELS_TASK.md.
- Watchdog scripts (not installed): scripts/ops/claude_watchdog.sh, scripts/ops/claude_watchdog_anatomy.sh.

=====================================================================
5. WHAT TO DO
=====================================================================
STEP 0: reconstruct the state. Read only, no jobs.
- Read the state and result docs above.
- Run squeue -u $USER and sacct for the last 4 days. List every job the dead agents left running, finished or failed, and where each one's outputs went.
- Never resubmit a job that is running or whose outputs exist.
- Mark which items in section 4 are done, in flight or not started.

STEP 1: replan. Write docs/results/IMC27_PLAN.md with a day-by-day schedule to 17 Nov:
A. Anatomy, paper-ready, both datasets (STEP 2): the main work.
B. Repair case study, frozen, mostly from existing results (STEP 3).
C. Abstract numbers, needed by Sun 8 Nov:
   - Are all 15 QUIC jump apps behind Google or Cloudflare (ASN)?
   - QUIC: the share of lost F1 carried by steps.
   - Frozen-prior FQ and gap closed at ~900 and ~100k labels/week.
   - Is it still true that no unsupervised method helps apps that never changed?
D. Writing support from 9 Nov: figure and table files, plus a numbers sheet I can write from.
Show me the plan in chat, then start STEP 2 right away; don't wait for my reply.

STEP 2: anatomy with QUIC added. Done by Sat 7 Nov. Tables and figures go in figs/anatomy/paper/; every number, with its source script, goes in docs/results/ANATOMY_PAPER_NUMBERS.md.
1. TLS vs QUIC side by side: step fraction, share of lost F1 in steps, step-only median width, shuffled-week control. QUIC with and without the 17 Feb cluster.
2. The QUIC cause taxonomy, split into full vs resumed handshakes, next to the TLS taxonomy.
3. The 17 Feb event: the ASN breakdown of the 15; whether any app on those servers did not jump; the first-flight size change in bytes (median before/after, full handshakes only).
4. One figure per dataset: several apps' F1 over time, with jumps in different weeks.
5. Only if it fits in under ~5 GPU-h: AdaBN and TENT on QUIC for A1. Otherwise A1 stays TLS-only.

STEP 3: repair case study. Done by Sun 8 Nov. Write docs/results/REPAIR_CASE_STUDY.md:
1. One compact table, frozen prior as headline: static; best unsupervised method; detector vs recording all apps at one budget; last layer / fine-tune / scratch at ~900, ~17k and ~100k labels/week; weekly-retrain anchor; gap closed for each row.
2. The inflation result (0.786 with looked-up labels vs 0.660 with lab labels), plus the per-method inflation table.
3. One line each: the cost of realistic sessions, the cost of label lag, and sessions vs volume.
4. QUIC repair numbers, if the in-flight runs have landed.
Finish in-flight Phase 2b and QUIC jobs only if they land by 8 Nov; otherwise park them. No other new experiments.

=====================================================================
6. RULES
=====================================================================
- Budgets: QUIC has about 43 of its 80 GPU-h left. Ask me before any new job over 20 GPU-h or any new CPU job over ~100 CPU-h.
- Don't edit paper/ or existing results; add new files only. Don't commit or push. Ask before deleting anything.
- Privacy: aggregate only. Never list client IPs or per-client data.
- If anything can't be ready by its date, tell me as soon as you know.
- Surviving crashes and usage limits. The last two agents died because nothing outside their sessions restarted them. Set up both layers:
  1. State: save these instructions to docs/results/IMC27_TASK.md first. Keep docs/results/IMC27_STATE.md current after every step:
     - status (RUNNING / WAITING_FOR_APPROVAL / DONE), current step, finished items, SLURM job IDs, next action
     - your Claude Code session ID
     - last_heartbeat (UTC timestamp), updated on every turn and every wake-up
  2. Inside the session: schedule a recurring wake-up every 5 hours that reads the state file and continues. Recurring tasks expire after 7 days, so recreate it on day 6, and write the expiry date into the state file.
  3. Outside the session: write scripts/ops/claude_watchdog_imc27.sh, based on scripts/ops/claude_watchdog_anatomy.sh. It must:
     - exit unless status is RUNNING
     - exit if last_heartbeat is less than 6 hours old, so it never runs alongside a live session
     - use its own lock file (flock) so only one copy runs
     - resume the exact session: CLAUDE_CODE_RESUME_INTERRUPTED_TURN=1 claude -p "Resume the IMC27 task. Read docs/results/IMC27_STATE.md and docs/results/IMC27_TASK.md, then continue from the next action under the same rules." --resume <session ID from the state file>
     - never use --continue, and never move past a WAITING_FOR_APPROVAL point
     - permissions: --permission-mode acceptEdits --permission-prompts none, with an allowlist (Read, Glob, Grep, Edit, Write, the ml2 python by absolute path, sbatch, squeue, sacct). Never bypassPermissions.
     - append a timestamped line and the run's output to logs/claude_watchdog_imc27.log
     Install it yourself, without waiting for me, and show me what you installed:
     - if crontab works on this node: 30 */5 * * * <full path>/scripts/ops/claude_watchdog_imc27.sh
     - if cron isn't allowed or the login node can change: a small SLURM job on cpu-killable that runs the watchdog, then resubmits itself with --begin=now+5hours. Check first that the claude binary and the network work from that node.
     Test it once with a dry run (status forced to WAITING_FOR_APPROVAL) and show me the log line.
  4. Every step must be safe to repeat: skip outputs that exist, check squeue/sacct before submitting. Don't babysit SLURM: submit, record the job IDs, end the turn.
  5. Keep token use low: long outputs go to files, chat gets short summaries, read logs with tail or grep.
