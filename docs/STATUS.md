# STATUS — the single live file (status, TODO, decisions, jobs)

status: RUNNING
session_id: bceca310-2dfb-5faa-b359-ed30cc05abff   (local Claude Code session UUID; CCR id session_015L9noHjr4Apw1ARNEvYDDi)
last_heartbeat: 2026-11-14T21:54:26Z
current_step: 14 Nov: section-by-section review on https://claude.ai/artifact/QgiFftiHVvENeiB6XgqWZZ; Secs 1-4 in paper; Sec. 5 in review (see last CHECKPOINT log line).

Deadlines: register title + abstract Tue 10 Nov 2026, submit Tue 17 Nov 2026 (23:59 AoE). 13 pages + unlimited refs/appendix.
Brief (frozen, never edited): docs/IMC27_TASK.md. Numbers: docs/NUMBERS.md. Repo map: docs/REPO_MAP.md.
Update rule: this file is edited in place; every change gets a dated line in "Log". No other status/plan/todo files.

## HANDOFF 2026-11-14 (read this first in a new session)
Deadline: full submission Wed 18 Nov 13:59 IST (= 17 Nov 23:59 AoE), HotCRP #289 (https://imc2027-cycle1.hotcrp.com/).
Title: "Understanding Model Degradation in Encrypted Traffic Classification: A Year-Long Empirical Study".
User = Noam (Master's student, TAU). Goal today: complete first draft of the paper.

RULES (user, binding): (1) no character of paper/ tex is written without the user's explicit approval: propose on the review page,
apply only what the user OKs (they reply per paragraph/note, e.g. "B3-2 ok"); (2) blitz mode: run all relevant experiments, speed
first, but every comparison must be valid (same start model, matched controls, same rows); (3) captions only describe what is seen;
(4) writing prefs: plan first, short, chain not list, cite in passing as one group, critique the field not works, no overclaimed
mechanism, no examples, no takeaway sentences, NEVER em dashes. Full prefs (readable on disk even from another account):
/home/anatbr/students/noamshakedc/env/claude/config/projects/-home-anatbr-students-noamshakedc-da4etc/memory/ (MEMORY.md index;
paper-paragraph-writing-prefs.md, paper-terminology-conventions.md, lean-deliverables.md, use-slurm-for-long-jobs.md, ...).
Repo rules: CLAUDE.md (SLURM for anything > few min; no commits; never delete outputs, archive/<path>; one script -> one output).

PAPER STATE (paper/ = what goes to Overleaf; the user uploads a zip):
- Template: switched to IMC acmart today (paper/main.tex; acmart.cls = IMC template version, \PaperNumber 289;
  ACM-Reference-Format.bst). Compiles, 17 pp. Old IEEEtran main saved in archive/paper/2026-11-05_with_review_comments/.
  Zip for Overleaf: results/reports/overleaf/NOAM_IMC_acmart_14Nov.zip (rebuild + test compile + review-page staging: python
  results/reports/workbench/build_overleaf.py -> results/reports/overleaf/NOAM_IMC_<DDMon>.zip).
- Abstract: v10 applied (198 words, NUMBERS A00b). Its "56--83%" QUIC end must be updated after the QUIC v3 rerun (user OK needed).
- Intro (sections/B): all paragraphs approved and applied; hero figure fig_jumps (paper/figs/fig_jumps.png). \ref{sec:why} is
  undefined until section 5 exists.
- Background (sections/C): B1, B2, title approved+applied; B3 (DA: what/where it works/why natural/we find little benefit) and B4
  (labels must come from a lab: cost, datasets that did it, correct labels but artifacts [zhao2025sugar], so a good lab works)
  rewritten to the user's outline and applied, awaiting the user's check.
- Sections 3-10: three drafting agents were writing PROPOSALS (not in paper/) per results/reports/workbench/drafts/BRIEF.md into
  drafts/03_data.tex, 04_anatomy.tex, 05_why.tex, 06_adaptation.tex, 07_medic.tex, 08_limitations.tex, 09_related.tex,
  10_conclusion.tex. If a file is missing or incomplete, re-run that part with the same brief. paper/main.tex still \input's the old
  NDSS sections D/E/F/G; replace them with the approved drafts (new files per section) as the user approves.
- Review page ("workbench"): results/reports/workbench/build_workbench.py renders intro_slots.py, background_slots.py and drafts/*.tex
  (plan | current/proposed text with numbered highlights | notes; figures inline). The published page
  https://claude.ai/artifact/KmN8qJmDepuS3gGVpGKSRK belongs to the OLD account: from a new account publish a new artifact from
  results/reports/workbench/index.html (files: figs/<name>.png <- figs/anatomy/paper/<name>.png for every name in figs_used.json).
- Skeleton with per-section claims and figure plan: results/reports/skeleton_acmart/skeleton.tex (+ .pdf).
- Submission kit: results/reports/submission_kit/ (appendices_draft.tex: Ethics / Open Science / Generative AI with [CHECK]s;
  bbl2txt.py for the plain-text references field; CHECKLIST.md).
TODO before submission: mandatory appendix sections titled exactly Ethics, Open Science, Generative AI (move the old "Use of AI
Disclosure" there); artifact link as an intro footnote + Open Science; Related Work must cite mfwdd2024 and gama2014conceptdrift
(cut from the intro); upload .bbl + plain-text refs; prior-rejection bullets (needs the user's NDSS reviews); update the anonymous repo
(user); final page budget 13 pp + refs/appendices.

EXPERIMENTS / NUMBERS:
- All numbers: docs/NUMBERS.md. TLS final. Model-level macro-F1 = last 12 weeks on the real test split's evaluation rows, all-app
  macro (A5b): TLS static 0.625, DANN 0.646, weekly retraining 0.916; MEDIC up to 88% of the gap (R1).
- QUIC: source was under-trained twice. quic_data.SRC_RUN = 'source_final' (14 Nov; b10_converge_source.py and agent extensions).
  The QUIC v3 agent was rerunning the whole QUIC chain + all 8 unsupervised methods + matched controls (UniAlign alpha 0, DANN lambda 0 /
  no_target, same-budget source-only controls) from source_final, and writing a validity table NUMBERS A5d (both datasets). Check
  squeue/sacct and NUMBERS QS / A5c / A5d. When complete: python scripts/anatomy/p10_report_figs.py (all figures), p12_paper_tables.py,
  recopy to the skeleton and paper/figs as needed, replace every \pend{} QUIC number in the drafts, and ask the user to update the
  abstract's QUIC number.
- Known caveats: "one full-size datagram fewer" on 17 Feb 2025 no longer explains the failure on the better-trained source (do not
  claim it; timing, resumed/Cloudflare controls, google-ads hostname test, MAWI still hold); TLS full-year weekly-retraining line is
  infeasible (~240 GPU-h), the upper line exists for weeks 41-52 only.
- UPDATE 14 Nov 16:30Z: QUIC v3 FINISHED (agent). Source = source_final (source_converged + 3 rounds of the UniAlign no-alignment
  recipe, picked on source validation only); QUIC static last-12 0.655. Numbers in NUMBERS QS2 (QUIC) and A5d (validity table, both
  datasets). Headline QUIC: 85% (28/33) of degraded apps step, 85% of lost F1; W08 18 of 28 steps, all Google; causes 49/23/15/13;
  co-jump 1.59x p<0.001 (now informative); decomposition 0.226 / 0.220 / 0.011; repair no update 0.655, upper bound 0.847.
  All 8 QUIC methods <= static (best AdaBN -0.013, DANN -0.017; matched controls ~0); never-changed apps <= 0 for all.
  Abstract QUIC end "56--83%" -> "56--85%" needs the user's OK. Drafts' \pend{} QUIC numbers must be replaced from QS2/A5c/A5d.
  A5d flags (TLS): UniAlign starts from scratch (its alpha-0 control 0.591 vs 0.559, static 0.625); DANN starts from scratch, 50 epochs,
  last epoch, NO lambda-0 control (~70 GPU-h; ask the user, > 20 GPU-h rule); Proteus has no source-only control. Self-training
  control done (0.622 ~ static). Skeleton page republished (old account).
- The 5-hourly wake-up cron (26ab974a) was session-only and ends with this session.

## Next actions
000000. PAPER WRITING (user, 10 Nov, writes in ~8 h): digest PDF results/reports/paper_digest/DIGEST.pdf (+ page
   https://claude.ai/artifact/LyQa8jN8iNUqg1snKjJFmr; QUIC page https://claude.ai/artifact/BBpBaAfBTzNQuyYPnJyk77). When the jobs land:
   (a) QUIC 2024-W33 source (1168758 + infer 1168759-62): python scripts/anatomy/p9_robustness.py (CPU job) -> p10 steps;
   (b) QUIC DANN (1168908): python scripts/anatomy/b6_dann_quic.py --collect; python scripts/anatomy/p5_a1_paper.py --skip_tls -> p10 adaptation;
   (c) update NUMBERS A1/A5 + digest 4.2/6, rebuild PDF (scratchpad md2pdf.py) + republish page (md2html.py).
   DONE 10 Nov ~11:50 IST (a)-(c); new: QUIC model under-trained (A1), DANN vs trained-longer +0.009 (A5), fair repair baseline 0.566 (R4).
   lambda-0 control DONE 13:15 IST: = DANN within 0.001 (adversarial loss adds ~0); NUMBERS A5, digest 6.
00000. 22 June artifact (dataset author, 9 Nov; NUMBERS A9): headline holds in unexposed apps (57% / 67% vs 61% / 70%);
   eset-edtd + opera-weather cases are artifact-coincident. DONE 9 Nov: p1/p2/p6 "w/o 22 Jun artifact steps" (56% / 66%; 45/28/18;
   co-jump 3.18x) + unexposed column. Open: abstract numbers (user), paper text
   (protocol, limitations, week-10 appendix "one documented artifact"), reply to the author (dates 19 Jan / 11 Apr / 13 May, PHIST
   mismatch signature, per-app exposure).
0000. MEDIC as a method (user 8 Nov: "what will it consist of?"; experiments approved, first signals in ~10 h). Two candidate cores:
   (A) weekly lab recording of all apps + head by budget (refit / full ft / scratch; new: "block" = post-fusion MLP +
   classifier) + frozen source prior; (B) label-free jump flags from week-over-week change of the predicted app share,
   half the budget boosted onto flagged apps. scripts/analysis/medic_target.py (refit: points_medic/, nets: points_medic_net/,
   --summary -> medic_target_summary.json). Jobs: 1149620 (refit, 4 tasks), 1149621 (block equal; ft oracle / shift; ft equal
   sanity), 1149681 (boost by sessions), 1149989 (ft seeds 3-5); all done, 9.7 GPU-h. VERDICT (NUMBERS R6): no targeting gain, even oracle;
   MEDIC = weekly lab recording of all apps + full ft (scratch at ~100k) + frozen prior.
000. Fig 10 DONE (6 Nov, user: lab labels compared only with label-free methods): repair heads + 4-sessions points vs no update and
   label-free DANN; all-flows retrain and same-week lab-session retrains removed (different labels / protocol); remaining f10 jobs
   cancelled (selections kept). Skeleton v6, findings v10.
00. Paper (user 5 Nov): paper/ updated to Noam_8 (previous WIP saved in session scratchpad paper_prev_wip/); 46 "% [CLAUDE 5 Nov]"
   comments only (no text changes; zip for Overleaf in scratchpad paper_noam8_commented.zip). Direction: measurements first, MEDIC last;
   more manual case studies, super-validated. Case-study agent running: scripts/anatomy/c1_case_evidence.py -> results/anatomy/cases/,
   figs/anatomy/cases/, docs/drift_case_studies/c_<dataset>_<app>.md. DONE: 10 write-ups (google-pay too weak); many old 0x_*.md claims
   contradicted (listed in each c_*.md). Independent re-derivation DONE 6 Nov (~300 confirmed, 3 wrong fixed); old write-ups archived;
   index docs/drift_case_studies/README.md; NUMBERS A7. Note: the verifier edited 4 write-ups itself (despite read-only); edits checked.
0. Review pass 2 (5 Nov): all 7 findings fixed. Corrected BBSE (p7.bbse_fixed, held-out rows): frozen >= BBSE in every seed and
   setting (TLS -0.004..-0.008; QUIC -0.030 / -0.019); NUMBERS R5/A00/R4/A3 rewritten; fig_prior + findings page updated.
1. MAWI (B): DONE (NUMBERS A6; report https://claude.ai/artifact/9Cr9rFbaqzK9QZU42fnjbE): 16 steps / 3 ramps of 19 changed series, 12 steps
   = one routing event (5 Mar 2025, Google-like QUIC leaves the link); before it gradual drift; 4 of 5 validation tests pass (prefix
   vs full fails 1 of 3 criteria). Paper: MAWI only for the 17 Feb regional check, + at most a limitations sentence.
2. Lean report: published 4 Nov, https://claude.ai/artifact/1oRywJhGN8FdkbW5iP2Ntj (source: session scratchpad report/imc27_findings.html;
   figures: scripts/anatomy/p10_report_figs.py). Republish the same file when numbers change; add the MAWI (B) result when it lands.
3. Abstract: v8 CURRENT (9 Nov; user edits of v7 + fixes, "up to 88%") in NUMBERS A00b; register 10 Nov.
4. Later (user 4 Nov: "not now, but write that we will do it later"): seeds 1-2 for the R5 network rows (~54 GPU-h).
5. Git: work is on branch `imc27` (2 commits on top of master 575d12be: 579c9b43 archive moves, f614331b docs + live code).
   To put it on master: `git switch master && git merge --ff-only imc27`. Uncommitted on purpose: the user's earlier WIP
   (paper/ edits, figs_repro re-renders, notebook deletions, docs/drift_case_studies/03 edit) and untracked tool/output files.
   This file changes every turn: commit it only at milestones.

## TODO (day by day; [x] done, [ ] open)
OPEN, first-draft session (14 Nov, new account; review page https://claude.ai/artifact/QgiFftiHVvENeiB6XgqWZZ; drafts in
results/reports/workbench/drafts/, approved blocks carry "status: approved"):
- [ ] CRITICAL: S5-6 Google 2025-W08 input change (the max-size datagram count is back at its training-week value, so it is not the cause); p18 subagent running; S5-F2 pulled until resolved; S5-7 depends.
- [ ] S5-11 case audits (6 subagents, p19_case_*.json): consolidate verdicts into NUMBERS A7b; S5-11 approved only if all APPROVE.
- [x] Sec. 3 approved + applied to paper/sections/03 - data.tex (14 Nov).
      Malekghaini wording: unchanged (user). Apply Sec. 3 to paper/ when complete.
- [ ] Sec. 4-10 review (drafts 04-10), then apply each to paper/sections/ (new files) + \input list in paper/main.tex; recompile.
- [x] Abstract 56--85% applied.  [x] Background B4 applied (14 Nov).
- [ ] Undefined labels used by drafts: app:measurement, app:robustness, app:cases, app:neverchanged, app:classmix (write appendices).
- [x] \needcite resolved in 09 draft (4 verified refs in drafts/new_refs.bib; to bib on Sec. 9 approval).
- [x] (resolved 2026-11-14, see Log) Number conflicts to resolve before Sec. 7: R6 block -0.010 (TabMedic) vs -0.011; fig_repair QUIC 0.846 vs R4 0.847; QUIC K=5
      0.701 (R4) vs 0.710 (R5); recording every 2/4/8 wk R3 -0.011/-0.029/-0.056 vs skeleton -0.015/-0.035/-0.064.
- [ ] Detector agent (running): evidence + missing exps -> NUMBERS "D. Detector" + PARA blocks.
- [ ] Second backbone agent: XGBoost rejected (user: needs UDA -> deep); revised deep-backbone plan pending -> user approval -> run (NUMBERS "B").
- [x] Review page download button live (v10, downloads capability; rebuild: build_overleaf.py then build_workbench.py, republish with ov/ files).
- [ ] Submission kit: Ethics / Open Science / Generative AI appendices; artifact link footnote; prior-review bullets (needs NDSS reviews);
      .bbl + plain-text refs; final 13-pp budget; verify-citations; full number audit.
- Mon 2 Nov: [x] state reconstruction, plan, watchdog + 5-h wake-up; [x] side-by-side table (TLS vs QUIC, +/- clusters, 1000-perm
  control); [x] taxonomy table (full vs resumed); [x] 17 Feb table (ASN of all 15, non-jumpers, flight bytes); [x] F1-over-time
  figures; [x] abstract check (all OK); [x] repair case study draft; [x] QUIC scratch acc rule (0.817); [x] AdaBN + TENT on QUIC
  (rerun 1116796/7); [x] repo reorg + single-source docs.
- Tue 3 Nov: [x] A1 TLS with Proteus 35/36; [x] NUMBERS.md A5 (TLS); [x] p3 recheck after dataset move; [x] A1 QUIC rows.
- Wed 4 Nov: [x] abstract numbers final check vs NUMBERS.md (done 3 Nov); [-] QUIC repair figure dropped (not in the brief; R4 table).
- Thu 5 - Fri 6 Nov: [x] research-review pass (done 3 Nov); [x] fixes not needing decisions; [x] D1 applied; [x] D3 result -> R5 (5 Nov); [x] D2 wording (R2 paper status, 7 Nov).
- Sat 7 Nov: [x] STEP 2 done 6 Nov (anatomy tables/figures final in figs/anatomy/paper/: 8 figs + 8 tables, each with its producer). [x] robustness panels + taxonomy w/o 22 Jun (3 Nov). [x] .tex for every paper table (4 Nov; all 8 compile).
- Sun 8 Nov: [x] STEP 3 done 7 Nov (R1-R5 final; shipped-BBSE notes and the inflation abstract line withdrawn); [x] no job pending; [x] wake-up recreated 8 Nov: b0985fd4 (expires ~15 Nov; recreate 14 Nov).
- Mon 9 Nov: [x] writing support done 7 Nov (table .tex exist; skeleton v7 = figure list with captions; NUMBERS W = numbers per section); [x] paper figures legible without
  color (6 Nov: markers / line styles / hatches; checked in grayscale); [x] checked 7 Nov: IMC asks "previously rejected papers" (any venue, not limited to IMC) for an anonymized bullet list of prior reviewer issues + how addressed, shown to reviewers after they review; NDSS reviews are not in the repo -> USER: send them, or decide that the new paper is a different submission.
- Tue 10 Nov: [x] registration: every abstract v8 number re-checked from the outputs (5:50 IST; p1, p2, points_net, A5). [x] REGISTERED as #289 on imc2027-cycle1.hotcrp.com (user, 10 Nov evening; user's final title + abstract). Still required by Wed 18 Nov 13:59 IST (= 17 Nov 23:59 AoE): PDF, references in plain text, best-student-paper eligibility, Ethics / Open Science / Generative AI appendix checkboxes, other conflicts (advisory), prior-reviews list (NDSS = yes).
- Wed 11 - Fri 13 Nov: [ ] appendix tables (FS-Net, week-1 source, threshold sweep, Tor onset), open-science/artifact inventory.
- Sat 14 - Sun 15 Nov: [ ] full number audit of the draft; verify-citations; [ ] RECREATE the 5-h wake-up on 14 Nov (b0985fd4 expires ~15 Nov).
- Mon 16 - Tue 17 Nov: [ ] buffer, submission.

## Open flags for the paper text
- WATCH (user 9 Nov): expected reviewer critique "lab recordings are meant to replace ground-truth labels, yet the lab captures are
  simulated with ground-truth labels". Answer: labels are free in a lab (the app is known); the real question is whether lab flows
  look like users' flows. Realistic already: one client x network x day sessions (-0.03..-0.04), 1-week lag (-0.006..-0.009).
  Optimistic: emulated "lab" clients are real users on the same network (vantage, server sites, app versions, usage). To do: stress
  runs DONE 10 Nov (NUMBERS R3: fair lab device / other network cost -0.005..-0.019; strict versions confounded by unrecorded apps); paper says "emulated lab recordings" everywhere + threats-to-validity
  paragraph (what the emulation captures / cannot); real-lab check needs same-network captures (future work); MEDIC stays last.
- 17 Feb: only Google's front end (AS15169) changed; of the 15 W08 jumpers 12 are Google services (11 with measurable flight
  shrinkage; google-usercontent is at the 10-packet window ceiling); cloudflare-cdnjs is collateral (discord flows); connectad and
  usercentrics are small and unexplained.
- "The aggregate decline is smooth" holds for TLS only; QUIC's aggregate macro-F1 itself steps on 17 Feb.
- Inflation: out of the paper (D2; NUMBERS R2 paper status); at most one sentence on the previous draft's allocation.
- QUIC scratch: lr 1e-3 (deviation from TLS 3e-3), pre-NaN checkpoint; GeM exponent caveat.
- Docker-packet and feature-fingerprint paper figures: their producer scripts are not in the repo. Docker: use the validated case figure figs/anatomy/cases/tls_docker-registry.png (c1; shows the 2nd-packet change). Fingerprint (appendix "a jump is low-dimensional"): USER choice: drop, or re-derive from the A2 window cache (20 of the 25 features; no TCP flags / idle-end), or a full 25-feature rebuild (CPU job over test.parquet).

## Decisions (user, dated)
- 2026-11-08: define MEDIC as a method: periodic lab-label training (+ prior / head choice) and/or label-free jump flags to
  focus label gathering; all experiments approved; first signals in ~10 h.
- 2026-11-05: paper focus = measurements and drift characteristics, MEDIC last; more manual case studies, super-validated
  (LLM hallucination risk); comment the paper, do not change its text.
- 2026-11-04: abstract as bullets only (NUMBERS A00), inflation claim out; MAWI (B) yes, self-validated, report with figs;
  extra network seeds later; lean report of main points + evidence; keep repo and memories lean.
- 2026-11-03: network-head BBSE reruns approved (~81 GPU-h max; running seed 0 = ~27 GPU-h first); speed is the priority; killable OK.
- 2026-11-03: new asks: MAWI external check; why 17 Feb.
- 2026-11-03: D1 step rule = BIC step AND fitted loss >= 0.10 (anat_common.GATE) in every table (p1, p5, p6; A2 already).
- 2026-11-03: D2 user view: the inflation result is specific to the previous draft's setup, not a broad phenomenon (evidence agrees).
- 2026-11-03: D3 user wants to know whether BBSE beats the frozen source prior -> held-out rescoring (p7).
- 2026-11-02: IMC '27 plan; anatomy is the spotlight, repair a short case study; lab-realism questions as open questions.
- 2026-11-02: QUIC scratch = lr 1e-3 + pre-NaN checkpoint, labelled deviation + GeM caveat; no cap, no more reruns.
- 2026-11-02: abstract: 12 of 15 co-timed QUIC jumps are Google services; "up to 84%" at ~100k labels/wk; steps carry 76% (TLS) /
  89% (QUIC). Checked: all OK (NUMBERS.md section 0).
- 2026-11-02: repo reorg: all now; archive (never delete outputs) with git history; TLS v1 + zip removed; tracked files stay
  tracked; datasets together under /home/anatbr/dataset; single source of truth for docs; minimal CLAUDE.md.
- Earlier rules still in force (brief section 6): ask before any new job > 20 GPU-h or CPU job > ~100 CPU-h; no edits to paper/ or
  existing results; no commit/push; ask before deleting; aggregate data only (no client IPs).

## Jobs
| job | what | state | output |
|---|---|---|---|
| 1118313 (array 0-71) | p7 --part net: TLS ft/scratch BBSE held out, seed 0, per week | done (72/72) | results/anatomy/paper/p7_bbse_heldout_net.json |
| 1118332..1118572 | p8_feb17_why (CPU, 6 reruns as sections were added) | done | results/anatomy/paper/p8_feb17_why.json, tab_feb17_why.md, fig_feb17_hourly.png |
| 1118187 / 1118188 / 1118189 | p7 BBSE held out: TLS refit (H100) / QUIC K=5 / QUIC K=max | done | results/anatomy/paper/p7_bbse_heldout.json |
| 1118176 / 1118177 / 1118178 | p1 / p5 / p6 with the gated step rule (D1) | done | tab_side_by_side, tab_a1, tab_cojump |
| 1117678 | p1 rerun: both step rules + cluster CI | done | results/anatomy/paper/p1_side_by_side.json, tab_side_by_side.* |
| 1117686 | p6_cojump (co-jump robustness; 1117685 failed: pandas agg) | done | results/anatomy/paper/p6_cojump.json, figs/anatomy/paper/tab_cojump.md |
| 1117710 | p3 rerun (non-jumper status fix) | done (only status labels changed; 9 apps -> 'cannot degrade') | results/anatomy/paper/p3_feb17.json, tab_feb17.* |
| 1116796 / 1116797 | QUIC AdaBN / TENT, 28 weeks (reset bug fixed) | done (30/30 wk each) | results/anatomy/quic/infer_tta_{bnstats_bs256,tent_bs64}/ |
| 1117240 | p5 --skip_tls (QUIC A1 rows) | done | results/anatomy/paper/p5_a1_quic.json, figs/anatomy/paper/tab_a1.* |
| 1116295 | p3_feb17 rerun after the QUIC move (cpu) | done | md5 identical to the pre-move output |
| 1116296 / 1116793 | p5_a1_paper (TLS A1 refresh; 1116793 = label fix) | done | results/anatomy/paper/a1_tls_v2.*, figs/anatomy/paper/tab_a1.* |
| 1115168_4 | Proteus TLS week 29 (Phase 2b P3) | done 15:25 IST | results/inference_repro/proteus_w16/WEEK-2022-29.npz (0.6741) |
| 1115298 | QUIC dataset copy + verify + remove source | done 15:03 IST | /home/anatbr/dataset/CESNET-QUICEXT-25 (297 files, 60.3 GB, verified) |
| 1115167 | QUIC scratch lr 1e-3, stop acc, W21-W22 | done | quic/repair/scratch_K1000000_S1_seed0_lr1e-3.json (0.817) |
| 1115205 / 1115207 | QUIC AdaBN / TENT, 30 weeks | FAILED after week 1 (BN reset bug); earlier log line "done" was wrong | 2 valid weeks kept |
| 1115174 / 1115182 | side-by-side (1000 perms) / 17 Feb table | done | results/anatomy/paper/ |
GPU ledger QUIC: ~36.8 (before 2 Nov) + 1.5 (scratch) + 0.2 (TTA timing + failed runs) + 1.3 (TTA rerun: 0.15 + 1.1) = ~39.8 of 80 GPU-h.

## Resume mechanism
- In-session wake-up: CronCreate, every 5 h at :17 local; id and expiry in Log. Current b0985fd4 (created 8 Nov, expires ~15 Nov); recreate on 14 Nov.
- Outside: crontab on c-001 `30 */5 * * * /home/anatbr/students/noamshakedc/da4etc/scripts/ops/claude_watchdog_imc27.sh`
  (resumes THIS session_id only if status is RUNNING and last_heartbeat >= 6 h old; own flock; log logs/claude_watchdog_imc27.log).

## Log
- 2026-11-14 19:54Z Dataset/model names (author 14 Nov): paper/ sentences changed. 03 - data.tex (4): "CESNET-TLS-Year22 (TLS) labels" -> "CESNET-TLS-Year22 labels"; "CESNET-QUICEXT-25 (QUIC) covers" -> "CESNET-QUICEXT-25 covers"; "The QUIC release carries no labels" -> "The CESNET-QUICEXT-25 release ..."; "one QUIC event also reached" -> "one CESNET-QUICEXT-25 event ...". 04 - anatomy.tex (6): footnote "9% of TLS and 11% of QUIC applications" -> "9% of CESNET-TLS-Year22 and 11% of CESNET-QUICEXT-25 applications"; tab:anatomy caption "TLS without the steps" -> "CESNET-TLS-Year22 without the steps"; "On TLS the steps are spread" -> "On CESNET-TLS-Year22 ..."; "On QUIC most steps fall" -> "On CESNET-QUICEXT-25 ..."; footnote "volume-weighted F1 on TLS" -> "... on CESNET-TLS-Year22"; \TabAnatomy header "TLS 2022 / QUIC 2024--25" -> two-line "CESNET-TLS-Year22 / CESNET-QUICEXT-25" (re-expanded inline). Intro, background, abstract unchanged (all TLS/QUIC there are protocol uses; mm-CESNET-v2 and app:measurement pointers already in place). Mirrored in drafts 03_data/04_anatomy. Scripts: p10_report_figs.py (all panel titles/labels/legends -> full names; fig_prior/fig_detector legends reworked to fit), p4_fig_jumps.py, p12_paper_tables.py (TabAnatomy/TabCauses headers; TabMedic rows: "apps with a step", "drift detector"). Regenerated; fig_jumps/examples/stepmap/decomp copied to paper/figs/. build_overleaf: 17 pp, 0 errors (4 undefined refs as before); build_workbench OK.
- 2026-11-14 18:32Z A2r ramp apps, long window (job 1201091, cpu-killable; a2b_posthoc.py --ramp_long -> results/anatomy/paper/p2_ramp_long.json; NUMBERS A2r): TLS 54 ramps (52 with enough flows), same clients+servers 22% / collateral 39% / client+endpoint+mixed 34% (steps 45 / 28 / 18); QUIC 5 ramps, 52% / 48% / 0. One sentence added to 05_why.tex (PARA S5-2r).
- 2026-11-14 18:09Z Second backbone (phase 1, plan only; XGBoost rejected by the author): new models/transformer_cesnet.py (Transformer_CESNET = Multimodal_CESNET with the PPI CNN replaced by a 4-layer Transformer over packet tokens; BN in stem, flow-stats MLP, shared MLP; same forward()/embedding 600/DANN head; make_backbone + env ETC_BACKBONE). Backbone flag added (default mm, byte-identical) to train_per_week_cesnet.py (--backbone), temporal_generalization.load_model_from_checkpoint (config BACKBONE), unialign_train.py (--backbone, --init_ckpt), QUIC b1_train_source/b1_infer/b1_repair/b5/b6/b7/b8/b10/b11 (make_backbone). Smoke job 1200533 (0.85 GPU-h): trains on week-16 rows (3 ep x 5%: val acc 0.891) and all 8 TLS method scripts run on it (week 30, 1% rows): outputs results/smoke_tf/, exps/smoke_tf*/. Awaiting the author's go for phase 2.
- 2026-11-02 11:15Z STEP 0: queue empty; reconstructed jobs since 29 Oct (dead agents): all outputs present except QUIC scratch acc
  (10/12) and Proteus weeks 17 (NaN twice -> reported failure) and 29 (timeout). Phase 2b P4/P8/P6/anchor-prior done; A1-A3, QUIC
  anatomy, 17 Feb ASN/flight, TLS ASN co-jump, QUIC taxonomy, both QUIC anchors done (no NaN in anchor logs).
- 2026-11-02 STEP 1: plan + watchdog (dry run OK) + wake-up 8e2fbe51.
- 2026-11-02 STEP 2.1-2.4 done (p1-p4); abstract C1/C2/C3 answered; repair case study drafted; abstract check OK.
- 2026-11-02 reorg: 1,696 items to archive/ (archive/MOVES.tsv), 28.9k old logs archived, TLS v1 + zip removed, QUIC paths moved to
  /home/anatbr/dataset/CESNET-QUICEXT-25; 134 kept .py compile, 0 unresolved imports, p2/p4 outputs byte-identical.
- 2026-11-02 docs: single source of truth = this file + NUMBERS.md + REPO_MAP.md + IMC27_TASK.md; IMC27_STATE/PLAN,
  ANATOMY_PAPER_NUMBERS, REPAIR_CASE_STUDY merged here / into NUMBERS.md and archived.
- 2026-11-02 12:10Z wake-ups recreated for the new paths: recurring 9007eae7 (every 5 h at :17 local, expires ~2026-11-09; recreate 8 Nov), one-shot cdca8675 (14:47 IST). Old 8e2fbe51 / b3f00c3a cancelled. Watchdog now reads docs/STATUS.md (dry run OK).
- 2026-11-02 extra archive pass: 10 .py reached only through comments, 2 superseded QUIC one-offs (b0 probe, b1_sni_map), 5 one-off slurm files, results/anatomy/quicext_probe; 134 .py remain, all compile, 0 unresolved imports.
- 2026-11-02 paper/ MEDIC notes (BRIEFING, PAPER_MASTER, README, REWRITE_TODO, sota_benchmark_section, UPDATE_NOTES, WRITING_RULES)
  -> archive/paper/ (user OK); research-review skill now points to docs/NUMBERS.md. 25 MEDIC-era memories -> memory/archive/.
- 2026-11-02 committed on new branch imc27 (user OK): 579c9b43 (3,176 renames), f614331b (157 files: docs, live code, paper tables).
- 2026-11-02 16:20Z 1115298 done (297 files / 60,338,413,837 B verified, source removed); move_quic_dataset.slurm -> archive/scripts/ops/.
  1115168_4 done (Proteus wk 29 adapted macro-F1 0.6741). Submitted 1116295 (p3 recheck) and 1116296 (p5 A1).
- 2026-11-02 18:50Z p3 rerun on the moved data: md5 identical (QUIC move verified). p5 TLS A1 done (Proteus MM 35/36 wk); fixed the
  Proteus week-count label (path bug, numbers unaffected; job 1116793). Found QUIC AdaBN/TENT 1115205/1115207 had FAILED after
  week 1 (load_state_dict on BN without running stats); fixed the reset in b5_tta_quic.py (tested), resubmitted 1116796/1116797.
  NUMBERS A5 TLS part + C4 check (TLS: OK; "-0.17 Proteus" -> -0.18; "9-34%" is the year range, FQ 12-34%).
- 2026-11-03 TTA reruns done (30/30 weeks each, per-class rows = static panel). p5 --skip_tls (1117240): QUIC AdaBN FQ +0.0005,
  never changed -0.004 [CI incl. 0]; TENT -0.071 / -0.042. C4 holds on both datasets (NUMBERS A5). STEP 2.5 done.
- 2026-11-03 abstract final sweep (NUMBERS A0): all claims OK except "overstate by up to 0.13" (flag; controlled max +0.117).
  Dropped the self-added QUIC repair figure (not in the brief; R4 table covers it; can make it on request).
- 2026-11-03 03:50Z research-review pass started early: two read-only reviewer agents (anatomy; A1 + repair).
- 2026-11-03 review done (two read-only reviewers; every finding verified before acting). Fixed without decisions: p1 reports both
  step rules + changepoint-week cluster CIs (1117678); p6_cojump.py with +1 p, boundary-pinned and gated variants (1117686);
  p3 "cannot degrade" status (1117710); NUMBERS: A2 shares are "of the F1 lost in steps", A3 non-jumper list, QUIC width "< 1 week",
  R3 session cost 0.029-0.039 (table E), R2 fine-tune row relabelled + equal-split row, R4 K=5 0.589 (+0.108), +0.328/+0.288,
  scratch NaN wording, BBSE in-sample caveat, stale summary.json note, A5 DANN-as-run note. Open: D1 step rule, D2 inflation
  framing, D3 BBSE (asked the user).
- 2026-11-03 p3 rerun 1117710: only the status of 9 apps with source F1 <= 0.15 changed (incl. 4 on AS15169); all values identical.

- 2026-11-03 09:00Z D1 (user: stricter step rule OK) applied: anat_common.GATE/gate_steps; p1 headline = gated (61% / 83% step, 70% /
  79% of lost F1, shuffled control 9-11%), per-rule cluster exclusion; p5 jumped group gated (never-changed unchanged; DANN after jump
  +0.053); p6 gated co-jump 1.98-3.28x (all p <= 0.006); p4's 8 apps all pass (steps >= 0.31). NUMBERS A0/A1/A5 updated.
- 2026-11-03 D3: BBSE rows overlap the bank because the repair used only the 10% source sample (125 of 179 TLS apps <= 150 rows there);
  the full source week has 10x more (median 613/app), so it is not a data shortage. p7_bbse_heldout.py rescoring submitted (above).
- 2026-11-03 10:15Z BBSE held out: QUIC K=5 frozen 0.590 = oracle 0.591 >> BBSE 0.50 (shipped and held out); TLS K=5 frozen 0.770 >
  BBSE held out 0.761 (shipped 0.769; check = 0, shipped values reproduced). Network array 1118313 submitted (killable).
- 2026-11-03 17 Feb: Google resumed handshakes unchanged while full ones shrank -> certificate flight; p8 submitted; MAWI agent started.
- 2026-11-03 p8 (jobs 1118332/339/351/361/369, CPU, ~1 min each): 17 Feb switch at 09:00 UTC on Google SNIs; full-handshake server flight
  one datagram shorter (packet 7 server 94% -> 58%; dir7 SMD +0.95); resumed/Cloudflare/client unchanged; NUMBERS A3 updated.
- 2026-11-03 10:16Z one-shot wake-up 76d5560b at 13:47 IST to collect the p7 BBSE results (R5).
- 2026-11-03 13:47Z R5 written: frozen source prior >= held-out BBSE in all 11 settings; p7 table regenerated from both JSONs (the
  TLS job's old code had overwritten the network section). MAWI agent done: no 17 Feb step in Japan (files: scripts/anatomy/m1_mawi_*,
  results/anatomy/mawi/, figs/anatomy/mawi/, data /home/anatbr/dataset/mawi/samplepoint-F/ 24 GiB prefixes). p8 section 7: server-only
  sequence confirms one full-size datagram fewer (not client interleaving).
- 2026-11-03 18:50Z p2: TLS w/o 22 Jun taxonomy column (48% / 26% / 16%: robust). p9_robustness.py (job 1121078): gated rule FS-Net 60% /
  68%, week-1 source (no break) 60% / 66%; BIC rule reproduces A3's 68% / 71%. NUMBERS A1/A2 updated.
- 2026-11-04 09:00Z anat_common.md_to_tex (booktabs, ASCII-safe); p6/p7/p8/p9 now also write .tex (jobs 1122763-65, 1122772-74; md
  outputs byte-identical); all 8 figs/anatomy/paper/*.tex compile in a pdflatex test (scratchpad textest/). Still waiting on the user:
  D2 abstract wording, MAWI (B), network extra seeds.
- 2026-11-04 13:50Z user answers (see Decisions). Abstract bullets -> NUMBERS A00. MAWI agent resumed for (B).
- 2026-11-04 p10_report_figs.py (5 figures from existing JSONs) + lean report artifact published. Housekeeping: REPO_MAP lists p6-p10 and
  the MAWI pipeline/data; 3 stale memories archived (FQ window, QUIC repair, MEDIC pack checkpoint), Overleaf memory updated, new
  lean-deliverables memory. NUMBERS A2: TLS w/o 22 Jun client+endpoint+mixed = 16.7% exact.
- 2026-11-04 19:30Z MAWI (B) done (job 1124477): verified counts against m2_mawi_steps.md; NUMBERS A6; MAWI report artifact published;
  findings page linked to it. Repo: m2_mawi_steps.py added (agent extended m1_* instead of adding more files); scratch drafts deleted.
- 2026-11-05 08:50Z review pass 2 started: independent read-only reviewer on p7 (BBSE held out) and p8 (17 Feb mechanism).
- 2026-11-05 review pass 2 done (7 findings, all verified in code); p8 fixed + rerun; p7 corrected BBSE added, refit parts resubmitted.
- 2026-11-05 13:50Z corrected BBSE: TLS refit -0.004..-0.008 vs frozen (all 9 seeds), QUIC K=5 -0.030 (3/3 seeds); R5/A00/R4 rewritten; K=max pending.
- 2026-11-05 14:00Z fig_prior redrawn (refit heads, corrected BBSE); findings page point 5 updated (v5).
- 2026-11-05 18:50Z QUIC K=max corrected BBSE 0.672 vs frozen 0.691 (0/12 weeks better); R5 complete; p10 rerun.
- 2026-11-05 19:10Z paper/ synced to Noam_8 + 46 comments (only comment lines added, verified by diff); case-study agent started.
- 2026-11-05 case-study agent done (c1_case_evidence.py, 13 evidence JSONs, 10 write-ups, no external cause confirmed); paper comments on Firefox/Docker/cases corrected to the verified evidence; verifier started.
- 2026-11-06 independent re-derivation of all 10 case write-ups from raw data: ~300 claims, 3 wrong (eset-edtd same-ASN control is
  one app; google-calendar control SMD wording; chrome external-source sentence), all fixed in the c_*.md; xiaomi second fingerprint
  added. Paper-ready: google-ads, openx, firefox, docker, chrome-remotedesktop, adobe-updater, nvidiagfe, xiaomi, google-calendar;
  opera-weather descriptive only; eset-edtd weak (shift test AUC 0.66 vs 0.65 threshold). External sources: none confirms a cause.
- 2026-11-06 03:50Z verifier stopped on the usage limit; resumed (scratch verify_cases/).
- 2026-11-06 case studies verified + fixed; 42 old case files archived (archive/MOVES.tsv); README index; NUMBERS A7.
- 2026-11-06 08:50Z STEP 2 final check: every figs/anatomy/paper file has a producer script and is current; all tables have .tex.
- 2026-11-06 paper skeleton published (https://claude.ai/artifact/VmeFfywTePce7i3kdJFT2w; source scratchpad skeleton/build.py): 10 sections, 3 bullets per subsection, 13 figs + 8 tables.
- 2026-11-06 fig_repair widened (1 label/app = 179/wk up to the session cap ~245k/wk + weekly retrain at ~6.1M/wk; refit drops at the
  cap); case figures simplified to 3 panels (F1 + step, server network share, median packet size before/after), drawn from the JSON
  (c1 --fig_only); skeleton (v2) and findings page (v8) republished.
- 2026-11-06 abstract notes -> NUMBERS A00b + skeleton page (IMC: abstract <= 200 words, Ethics appendix, GenAI disclosure). Fig 10 jobs submitted (50).
- 2026-11-06 11:50Z one-shot wake-up 5ce0b365 at 16:53 IST to collect the Fig 10 runs.
- 2026-11-06 IMC '27 CFP is posted (user correction): rules updated in NUMBERS A00b and the skeleton (mandatory Ethics / Open Science /
  Generative AI appendices, acmart template, .bbl upload, grayscale-legible figures, prior-review list for rejected papers).
- 2026-11-06 13:50Z Fig 10: 6 K=10000 retrains failed (DataLoader shared memory); resubmitted 1139447-52 with TMPDIR=/dev/shm per job; K10000 eval -> 1139455.
- 2026-11-06 15:00Z Fig 10: S=4 points + lab-session weekly-retrain line (reproduces J-2/J-3) added; NUMBERS R1; skeleton v5, findings v9.
- 2026-11-06 user: lab-session retrain (J-2) and all-flows retrain do not belong on the lab-label axis; Fig 10 = lab-label repair vs label-free baselines. Cancelled the remaining f10 jobs (K=10000/100000; selections kept in train_select/).
- 2026-11-06 figures made legible without color (p10, p8 [job 1140706, tables unchanged], c1 --fig_only); p4 already used markers.
- 2026-11-07 STEP 3 done early: NUMBERS R1 shipped-BBSE notes replaced by a pointer to R5; R2 paper-status line (D2) replaces the old 'up to 0.13' abstract check; TODO boxes D2/D3/Sun 8 ticked.
- 2026-11-07 prior-reviews rule checked (IMC 2027 submission instructions): applies to previously rejected papers, venue not limited; asked the user for the NDSS reviews / decision.
- 2026-11-07 03:55Z writing sheet NUMBERS W (section -> files -> rows); STATUS inflation flag aligned with D2.
- 2026-11-07 08:50Z decomposition re-derived (p11_decomp.py -> p11_decomp.json; fig_decomp.png via p10 decomp): paper's 0.005 / 0.19 / x1e4 claims hold (acc, vol-F1); mix-only macro-F1 within 0.015; old figure's real curve up to 0.017 low (absent apps as 0). NUMBERS A8 + W, REPO_MAP.
- 2026-11-07 13:49Z week-10 claim backed: p11 now also scores the week-1 model (JSON w1): 99% of 175 apps lose F1 at week 10 (62% >= 0.10) vs median 7% (>= 0.10) at the 41 non-overlapping boundaries; feature-only 0.208 of the 0.215 drop. w16 results and fig_decomp unchanged (byte-identical). NUMBERS A8 + W, REPO_MAP.
- 2026-11-07 16:58Z abstract v1 (198 words) written on request; saved in NUMBERS (A00b end).
- 2026-11-07 17:11Z abstract v2 (196 words) from the user's edits of v1; NUMBERS A00b.
- 2026-11-07 17:20Z abstract v3 (196 words) from the user's edits of v2; NUMBERS A00b.
- 2026-11-07 17:33Z abstract v4 from the user's edits of v3; NUMBERS A00b.
- 2026-11-07 17:37Z title options offered in chat (abstract v4 wording: abrupt, not gradual; no 'jump'); user to pick before the 10 Nov registration.
- 2026-11-07 22:47Z recurring wake-up recreated: b0985fd4 (every 5 h at :17 local, expires ~2026-11-15; its prompt says recreate on/after 14 Nov); old 9007eae7 deleted.
- 2026-11-08 07:27Z MEDIC-method study started: medic_target.py (targeting rules equal / oracle / oracle_recent / shift / drift; block head); jobs 1149620, 1149621 on killable V100. Detector check: shift flags precision 0.13 vs chance 0.05, recall 0.63 of recent steps.
- 2026-11-08 08:04Z MEDIC targeting, first signal (refit head, frozen prior, 3 seeds; equal control reproduces points_dense_gpu within 0.0003): targeting does not help, even with hindsight. vs equal: oracle -0.001/-0.002/-0.002 (K5/25/100), oracle_recent -0.005/-0.005/-0.004, shift 0.000/-0.001, drift -0.001, pure oracle (beta 0) K5 -0.054. Follow-up: boost by extra sessions (job 1149681, tasks 4-6); nets 1149621 waiting (3-GPU user limit on killable).
- 2026-11-08 08:47Z MEDIC: refit targeting complete (no gain at any K; drift K100 -0.006; beta 0 -0.034..-0.068). Block head (post-fusion MLP + classifier) vs full ft, equal: -0.003 / -0.010 / -0.011 (K5/25/100) -> full ft stays. ft + targeting so far: oracle K5 -0.001 (3 seeds), K25 -0.003 (1 seed); shift K5 +0.003 (+0.007/-0.001/+0.003). Waiting: 1149621 rest, 1149681 (sessions).
- 2026-11-08 09:03Z MEDIC check: no new results since 10:47; queued ft equal+shift K5 seeds 3-5 (net task 4) to test the only positive signal (ft shift K5 +0.003).
- 2026-11-08 11:34Z MEDIC study done (9.7 GPU-h): no targeting rule beats equal (oracle -0.001..-0.005; shift ft K5 +0.002 over 6 seeds, noise; session boost ~0); block -0.003..-0.011 vs full ft. NUMBERS R6 written.
- 2026-11-09 07:17Z dataset author's note (22 June = histogram export re-enabled on 3 peering links + curation rules; 18 Jan + unknown Feb-Jun dates): a11_link_artifact.py (job 1159492 done, 1159548 exposure). Our data: PPI_LEN=30 share jumps 09->11 UTC on 22 Jun; drops 19 Jan, 11 Apr, 13 May (candidates for the unknown dates; 13 May is inside weeks 17-52); exact histogram=PPI match 0.80 -> 0.48 overnight (eset-edtd 1.00 -> 0.00): PHIST inputs change for all flows on those links. eset-edtd case = artifact.
- 2026-11-09 07:22Z A9 written: exposure-stratified anatomy (unexposed 57%/67%); case README flags eset-edtd, opera-weather.
- 2026-11-09 08:55Z p1/p2/p6 rerun with the artifact-based exclusion (jobs 1160211, 1160212; anat_common.exposed_apps): TLS w/o artifact steps 56% [39,67] / 66% [50,77]; taxonomy 45/28/18; co-jump 3.18x. NUMBERS A1/A2/A9 updated.
- 2026-11-09 18:47Z abstract v4c (corrected TLS numbers, 198 words) prepared in NUMBERS A00b for the 10 Nov registration.
- 2026-11-09 20:56Z MEDIC-variant abstract v5 (198 words) in NUMBERS A00b on request.
- 2026-11-09 21:18Z abstract v6 (user text + MEDIC expansion 'Maintenance of Encrypted-traffic classifiers by Dedicated In-lab Capture', 199 words) validated against the IMC 2027 submission instructions; NUMBERS A00b.
- 2026-11-09 21:22Z abstract v7 (corrected TLS numbers re-verified from p1/p2 JSON; 84% budget from points_net scratch K1000) saved; NUMBERS A00b.
- 2026-11-09 21:32Z user title + abstract reviewed; v8 proposed (NUMBERS A00b); FLAG: paper/main.tex is \documentclass[conference]{IEEEtran} (NDSS) -> IMC requires acmart sigconf anonymous nonacm (desk reject).
- 2026-11-09 21:35Z reviewer-risk check (lab labels simulated from dataset labels): lab-realism stress runs never existed -> job 1165323 (frozen_client, other_asn; equal split, K 5/25/100, 3 seeds, refit).
- 2026-11-09 21:39Z logged WATCH flag (open flags): reviewer critique on simulated lab captures; mitigation plan + stress job 1165323.
- 2026-11-09 22:48Z stress 1165323 done: strict frozen_client 0.685/0.680/0.672 (K5/25/100; 28% sessions missing, 130 apps recorded), strict other_asn 0.605/0.590/0.583 (56% missing, 78 apps) vs normal 0.770/0.776/0.791: confounded by apps left unrecorded (a real lab can always run the app). Fair variants (--fallback) job 1165553.
- 2026-11-09 23:15Z fair lab-realism stress (1165553): frozen client -0.019/-0.005/-0.008, other network -0.008/-0.008/-0.012 (K5/25/100); NUMBERS R3; WATCH flag updated.
- 2026-11-10 03:47Z final registration check of abstract v8: 55.7/82.6, 65.9/78.6, 18.2/10.2, 44.8/58.5, collateral 28.3/25.6, MEDIC 87.7%, DANN +0.020: all match.
- 2026-11-10 06:32Z QUIC findings MD (scratchpad quic25/); fig_steps + fig_causes regenerated with the 22 June artifact correction (p10).
- 2026-11-10 06:36Z QUIC findings PDF (4 pages) at results/reports/quic25/QUIC25_FINDINGS.pdf (gitignored; SendUserFile unavailable: no project thread).
- 2026-11-10 06:46Z QUIC repeats: decomposition (p11 quic: traffic 0.143 of 0.149, mix 0.023) and same-ASN co-jump (p6: 1.03x, p 0.41, uninformative) -> NUMBERS A8/A2. Figures simplified (p10 steps/causes/adaptation/repair/prior/decomp + new week10, june22; p8 --fig_only). Jobs: 1168758 QUIC source 2024-W33 (+ infer 1168759-62), 1168763-66 QUIC repair K25/K100.
- 2026-11-10 06:57Z QUIC DANN (label-free, fine-tune variant of the TLS per-week protocol; b6_dann_quic.py; smoke 1168854 OK) submitted, ~25 min/week + inference, ~6 GPU-h.
- 2026-11-10 08:58Z QUIC DANN landed (1168908, 12/12 weeks, 10 epochs, domain loss at chance): never-changed apps +0.10, jumped after +0.09 (p5). Suspected confound (extra low-lr fine-tuning, cf. TLS lambda-0 control) -> controls submitted (b6_dann_ctrl.slurm: lambda 0 per week, source-only). QUIC-W33 robustness: 74% [39,89] step, 82% lost F1, shuffled 7% (p9).
- 2026-11-10 09:14Z FINDING: QUIC source model under-trained: source-only fine-tune (10 ep, lr 1e-4, no target) raises W41 test macro-F1 0.632 -> 0.745 (acc 0.856 -> 0.902); DANN over it +0.008/+0.009 (W10/W22). DANN's +0.10 is mostly continued training. Inference of the fine-tuned source on all weeks submitted (anatomy robustness).
- 2026-11-10 11:14Z QUIC DANN lambda-0 control (1169782): +0.091 vs frozen, +0.008 vs source-only (DANN +0.092 / +0.009): adversarial loss adds ~0. NUMBERS A5, digest 6, PDF + page refreshed.
- 2026-11-10 17:22Z abstract v9 (user's new structure, 199 words) in NUMBERS A00b; user draft's targeted-MEDIC claims flagged as contradicted (R1, R6).
- 2026-11-10 17:27Z abstract last two paragraphs compressed (<80 words) on request: user's targeted-MEDIC version with its true number (R1 detector row 41% at 691/wk) + a data-consistent alternative; saved in session scratchpad p_v1b.txt / p_v2.txt.
- 2026-11-10 17:30Z abstract MEDIC paragraph (user's choice, version 2 + expansion + max): 5 flows/app/wk = 50.0% (889/wk), max 87.7% (196k/wk, scratch, 4 sessions/app); scratchpad p_v3.txt.
- 2026-11-10 20:53Z registration form: 'not rejected from IMC 2026 Cycle 2' = Yes; 'previous version rejected at IMC or other conferences' = Yes (NDSS '27) -> the prior-reviews list (issues + how addressed) is needed by 17 Nov; NDSS reviews not in repo, ask the user.
- 2026-11-10 22:49Z submission kit (gitignored) results/reports/submission_kit/: frontmatter_acmart.tex (acmart preamble + registered abstract + appendix headings), appendices_draft.tex (Ethics / Open Science / Generative AI drafts with [CHECK]s), bbl2txt.py (plain-text refs; tested on main.bbl, 56 refs, clean), CHECKLIST.md (HotCRP fields).
- 2026-11-12 22:17Z user: first draft tomorrow (14 Nov), anatomy before MEDIC and expanded; skeleton v8 given in chat (13 pages budget).
- 2026-11-12 23:42Z user (13 Nov): latest paper = NOAM_IMC.zip (= repo paper/ + registered title/abstract, minus comments); no character of tex without explicit approval; skeleton with figs + mapping first. Done: IMC template (imc-template, acmart) + TinyTeX packages installed; all figures redrawn at printed size with >= 9 pt text, RGB (p10, p4 -> fig_jumps, p8, c1; new fig_stepweeks, fig_medic); condensed tables p12_paper_tables.py -> tabp_paper_tables.tex; skeleton.pdf 12 pp in acmart with claims, figures, tables and the mapping. Status -> WAITING_FOR_APPROVAL.
- 2026-11-13 skeleton feedback round: new figures fig_examples (step vs ramp, TLS+QUIC), fig_stepmap (drift map on F1),
  fig_maintenance (static + 8 UDA + weekly retraining; NUMBERS A5b), fig_cases (one column), fig_google_weekly (p13, CPU job
  1188316); fig_repair gets upper bounds (TLS 0.916; QUIC every-flow-labeled 0.820) and 'source trained to convergence';
  TabAnatomy -> 2 columns; TabCauses/TabFeb out of the skeleton; fig_prior + fig_adaptation -> appendix.
- 2026-11-13 user: QUIC source -> converged model (dann_srconly) everywhere (background agent: reruns + docs + skeleton);
  one evaluation per model (real test eval rows, all-app macro; NUMBERS A5b): TLS maintenance curve now 0.625 / 0.646 / 0.916.
  Writing starts with the abstract notes.
- 2026-11-13 abstract v10 applied to paper/main.tex (paper/ synced to the 13 Nov Overleaf upload; 5 Nov version in archive/paper/2026-11-05_with_review_comments/); writing workbench page https://claude.ai/artifact/KmN8qJmDepuS3gGVpGKSRK (results/reports/workbench/build_workbench.py).
- 2026-11-13 intro: P4 removed (own section, ref sec:why added in P3), P5 'a variety of' + mismatch sentence, P6 rewritten (new MEDIC); workbench v3.
- 2026-11-13 intro: P2 merged sentence + detector/DA sentence cut (DA/TTA cites -> P5; detector cites -> Related Work TODO), P3 'unless they share infrastructure'; agent launched: all UDA methods on QUIC full year (new scripts, p14_quic_uda.json, NUMBERS A5c; stops if > 20 GPU-h).
- 2026-11-13 intro: P6 simplified (88% only), P7 = 3 contributions (anatomy+causes merged). TODO ablation section must cover: steering labels (R6), partial retraining (R1 block), class-mix estimation (R5); Related Work must cite mfwdd2024, gama2014conceptdrift.
- 2026-11-13 intro: P7 novelty wording ('first' x3), hero -> fig_jumps (figure*, new caption, label fig:jumps; fig copied to paper/figs). Both background agents stopped on a session rate limit (resets 13:20 IST); their SLURM jobs keep running.
- 2026-11-13 QUIC source switched to the converged model (quic_data.SRC_RUN = dann_srconly; user "do it or retrain"): anatomy,
  causes, 17 Feb, decomposition, adaptation (TTA rerun: jobs 1188416/7), repair (pool rebuilt; refit/ft jobs 1188431-37), BBSE K5
  regenerated; old outputs in archive/ (MOVES.tsv). NUMBERS QS has old -> new. PENDING: refit K=max (1188434) and p7 QUIC K=max
  (1188443); when done rerun `p10_report_figs.py repair prior` + recopy to the skeleton. QUIC W08 step set 15 -> 19 apps (17 Google).
- 2026-11-13 converged QUIC source done (agent; NUMBERS QS block): 81% of 31 degraded step, 19/25 in W08 (17 Google). Abstract '56--83%' -> '56--81%' awaits user OK. 17 Feb: leading full-size datagram count no longer explains the failure (median 5->5; mean back to training-week level) -> section 5.4 claim to rework. Waiting job 1188434/1188443 -> auto redraw repair/prior + skeleton rebuild (bg). UDA-on-QUIC agent still running.
- 2026-11-13 13:50Z jobs 1188434 (QUIC refit K=max) + 1188443 (QUIC BBSE K=max) done; fig_repair + fig_prior redrawn, skeleton rebuilt (14 pp) + page republished. UDA-on-QUIC agent hit a rate limit again (q7/q9 jobs ended); resumed.
- 2026-11-13 QUIC unsupervised methods, full year (b7/b8/b9 + p14 -> results/anatomy/paper/p14_quic_uda.json, NUMBERS A5c; jobs 1188674-90, 18.9 GPU-h): last-12 macro-F1 static 0.559, AdaBN 0.574, TENT 0.496, CoTTA 0.484, self-training 0.515, UniAlign 0.592, DE++ 0.258, Proteus 0.389 (21/30 weeks, ~4 GPU-h to finish), DANN 0.569 (30 weeks).
- 2026-11-13 QUIC UDA port done (agent; NUMBERS A5c, p14_quic_uda.json; 18.9 GPU-h): fig_maintenance QUIC panel = all 8 methods. Proteus 9 missing weeks (~4 GPU-h) launched via the agent; then rebuild skeleton + republish.
- 2026-11-13 BLITZ MODE (user): run all relevant experiments. Rule from user: captions only describe what is seen. Hero caption cut; P7 approved; fig_repair redesigned (shared y, refs in legend, values at right). Jobs: QUIC ft seeds 1-2 K25/K100 (1192461-64); UDA agent resumed (Proteus 9 wks, UniAlign matched control, never-changed all 8 QUIC methods). Not run: TLS full-year corrected weekly retrain (~240 GPU-h, ~80 h wall) - infeasible before 18 Nov.
- 2026-11-13 QUIC methods round 2 (jobs 1190518-20 Proteus fill, 1192459 UniAlign control, p14 1192545, p15 1192546; NUMBERS A5c): Proteus 30/30 weeks (last-12 0.389, year 0.536); UniAlign 0.592 vs no-alignment control 0.635 (alignment -0.043; the source still gains +0.075 from more source training); never-changed FQ dF1 < 0 for every method except UniAlign (+0.021, CI spans 0; control +0.043).
- 2026-11-13 ~19:10Z QUIC UDA agent done (22.5 GPU-h; NUMBERS A5c; p14, p15 never-changed): Proteus 30/30 (last-12 0.389); UniAlign 0.592 vs its no-alignment control 0.635 -> the 'converged' QUIC source (dann_srconly, 0.559) is STILL under-trained. Launched b10_converge_source.py (job 1192564: continue the original source, lr 1e-4, val-acc selection on its own held-out rows, patience 30) + inference 1192565-67 (afterok). Next: if the new source beats 0.559 clearly, switch Q.SRC_RUN again and rerun the QUIC chain.
- 2026-11-13 intro DONE (P3-2 applied). Background section on the workbench (background_slots.py). Agent (resumed) running QUIC v3: converged source (b10, job 1192564) -> switch SRC_RUN, rerun chain + all 8 methods from the same source with matched controls; validity table NUMBERS A5d (both datasets).
- 2026-11-13 background: B1, B2-1/2, B3-2/3/4 applied (B3 start kept; detector cites mfwdd2024, gama2014conceptdrift -> Related Work TODO). Pending: 'several' -> 'most' (B3), B4, title.
- 2026-11-14 ~23:45Z(13th) wake-up recreated: 26ab974a (every 5 h at :17, session-only, expires ~2026-11-21; old b0985fd4 deleted). Background B3 rewritten (DA: what, where it works, why natural here, we find little benefit -> sec 6) and B4 rewritten (need labels -> costly -> datasets that did it -> correct labels but artifacts [zhao2025sugar; akbari dropped: weak fit] -> a good lab is a practical source); title 'Background'. Overleaf zip: results/reports/overleaf/NOAM_IMC_14Nov.zip (compiles, 15 pp, only ?? = sec:why). QUIC v3 agent resumed (b10 converged source done).
- 2026-11-14 workbench v15: Background B3/B4 rows updated; 'Download the Overleaf zip' button (downloads capability; page rebuilds NOAM_IMC_14Nov.zip from published files via JSZip; manifest results/reports/workbench/overleaf_manifest.json).
- 2026-11-14 04:45Z b10 source_converged: val acc 0.936 (orig 0.856), best epoch 308/339 (patience stop). QUIC v3 agent resumed after rate limit (pick source, switch SRC_RUN, rerun chain + 8 methods + controls, A5d).
- 2026-11-14 09:45Z QUIC v3: SRC_RUN -> source_final (agent); inference shard 1195289 failed -> agent resumed to resubmit and continue (chain + 8 methods + controls + A5d). tls_ua_noalign 1192625 done.
- 2026-11-14 15:10Z FIRST DRAFT TODAY (user). 3 drafting agents launched (brief results/reports/workbench/drafts/BRIEF.md): sections 3-4, 5-6, 7-10 -> drafts/NN_*.tex (proposals only; paper/ untouched until approved); workbench renders drafts (draft_rows). QUIC v3 agent resumed. Open: acmart conversion of main.tex (needs user OK).
- 2026-11-14 16:10Z acmart switch applied to paper/main.tex (user OK), compiles 17 pp; zip results/reports/overleaf/NOAM_IMC_acmart_14Nov.zip. HANDOFF section written (user switching accounts).
- 2026-11-14 QUIC v3: source = source_final (source-only, chosen on source validation: b10 converge + 3 rounds of the UniAlign
  no-alignment recipe; val macro-F1 0.887; NUMBERS QS2). Whole QUIC chain + all 8 UDA methods + matched controls rerun from it
  (jobs 1197365-1197453, aggregation 1199871-73); TLS UniAlign alpha-0 (1192625) and self-training controls (1197560) run;
  A5d validity table (both datasets). Old outputs: archive/<path>__srconly. Remaining flags: TLS DANN and Proteus have no matched control.
- 2026-11-14 16:21Z new account/session: drafts/ held only BRIEF.md (all 8 section drafts missing) -> 3 drafting agents relaunched (BRIEF updated: QUIC final from QS2/A5d, no \pend). QUIC v3 confirmed complete (sacct); p10 (all figs) + p12 rerun, values = QS2. Review page republished from this account: https://claude.ai/artifact/QgiFftiHVvENeiB6XgqWZZ (old KmN8qJ... belongs to the old account).
- 2026-11-14 16:25Z user: B3 ok (already applied text confirmed). B4 still awaiting the user's check. Waiting on Sec. 3 draft.
- 2026-11-14 16:27Z all 8 drafts in (03-10; open: 
eedcite CESNET-QUICEXT-25 x2, 
eedcite hosting/fingerprint studies, undefined app:measurement/robustness/cases/neverchanged/classmix; R3 vs skeleton recording-interval conflict, R6 -0.010/-0.011, fig_repair 0.846/0.847, QUIC K5 0.701 (R4) vs 0.710 (R5)). Workbench v2 republished (11 figs). Sec. 3 presented for approval.
- 2026-11-14 17:07Z S3-1/S3-2 redrafted to the author's text; QUIC citation = mucke2025waiting (Zenodo record 10.5281/zenodo.17249078 asks to cite it; bib entry added to paper/refs_downloaded.bib on the author's link). Workbench renders draft tables as PNG (build_workbench.render_table -> results/reports/workbench/tables/); page v3. Agents: detector evidence + missing exps (NUMBERS D); second-backbone plan (phase 1, awaits author approval; NUMBERS B).
- 2026-11-14 17:19Z user: S3-2, S3-1, S3-T1 approved (S3-2 as is; Malekghaini snapshot wording proposed separately, CONFIRMED not released: Computer Networks 2023 'do not have permission to share data'). S3-3 v3 redrafted to the author's three points.
- 2026-11-14 17:21Z user: S3-3 approved. Consolidated open list added under TODO.
- 2026-11-14 17:24Z user: abstract 56--83% -> 56--85% APPLIED to paper/main.tex (QS2 QUIC 85%). Malekghaini wording: keep as is (user). B4: 'hides'->? and 'must' rephrase proposed.
- 2026-11-14 17:26Z user: B4 approved with 'encrypts' + option (b) + 'our experiments show' (Sec. ref sec:results); APPLIED to paper/sections/C - background.tex.
- 2026-11-14 17:27Z 
eedcite (09_related) resolved in the draft: zembruzki2022hosting, doan2022consolidation, kotzias2018coming, frolov2019tls (verified; entries in drafts/new_refs.bib, added to paper bib only with Sec. 9 approval); wording narrowed to hosting concentration.
- 2026-11-14 18:20Z results/reports/workbench/build_overleaf.py: Overleaf zip from current paper/ (only \input'ed sections + referenced PNGs) -> results/reports/overleaf/NOAM_IMC_14Nov.zip (29 files: 4 + 6 sections + 19 figs; the 01:43 zip of the same name moved to archive/results/reports/overleaf/). TinyTeX: 17 pp, undefined ref sec:why only, 0 undefined cites, 0 errors. Staged 29 files (9.3 MB) in workbench/ov/ + overleaf_manifest.json, ov/manifest.json; build_workbench.py reads the zip name from overleaf_zip.txt.
- 2026-11-14 17:35Z Number conflicts resolved: (1) R6 block K100 -0.010 (3 seeds; -0.011 was seed 0 only) = TabMedic, NUMBERS fixed; (2) QUIC every-flow bound 0.847 (3-seed mean); p10 plotted seed 0 (0.846) -> p10 fixed + fig_repair rerun; (3) QUIC K=5 R4 0.701 vs p7 0.712: different heads (p7 refits on a disjoint source split); QS2 R5 had quoted bank-count pi_s keys (0.710/0.673) -> uniform pi_s 0.712/0.683 (NUMBERS + 07_medic draft); (4) recording every 2/4/8 wk -0.011/-0.029/-0.056 (frozen prior, table L) correct; -0.015/-0.035/-0.064 = BBSE column -> skeleton.tex + NUMBERS v9 note fixed.
- 2026-11-14 17:31Z appendix draft 11_appendix.tex (5 sections, 25 blocks; \missing QUIC no-correction / true-mix). Flags for review: S6-5 QUIC 'six of eight' -> DANN never-changed loss (-0.040) = its controls (-0.033/-0.042), so five beyond controls; S7-10 '0.012 to 0.039' (R1 refit/ft) vs R5 0.041 (held-out rows) to reconcile in wording.
- 2026-11-14 17:32Z user: S3-4 moved to appendix (content already in 11_appendix A-M; block removed from 03), S3-5 removed, S3-6 approved + BIC cite schwarz1978estimating (added to paper/refs_downloaded.bib). Open: 'degraded' and training weeks now undefined in Sec. 3 (proposal pending); Sec. 4 needs a pointer to app:measurement for the 22 June exclusion. Pre-removal copy in session scratchpad.
- 2026-11-14 17:34Z user: gap1 (degraded definition clause in S3-6) applied; gap2 (training weeks) not needed in main text, appendix app:measurement elaborates week 10 / week-16 training.
- 2026-11-14 17:36Z user: S3-7 approved; S3-8 approved minus 'We fixed these rules before computing any result.'
- 2026-11-14 17:37Z user: S3-8 moved to Sec. 5 (merged into S5-1 with S5-1's opening and roadmap; S5-2 self-ref to sec:setting dropped). Pre-merge copy in scratchpad.
- 2026-11-14 17:39Z SEC. 3 APPLIED: paper/sections/03 - data.tex (S3-2, S3-1, S3-T1, S3-3, S3-6, S3-7, S3-9; S3-4 -> appendix draft, S3-5 removed, S3-8 -> Sec. 5); \input after background in main.tex; replaced old E 'Datasets' subsection + tab:datasets removed from E (pre-edit copy archive/paper/sections/E - anatomy.2026-11-14_before_sec3.tex). Compile 18 pp, 0 errors; undefined: sec:why, sec:robust (future sections), tab:features (old NDSS appendix table float not output; resolves when old sections are replaced). Zip NOAM_IMC_14Nov.zip rebuilt.
- 2026-11-14 17:42Z workbench: per-block Minimize/Expand (approved blocks start minimized, one-line preview; remembered per browser) + Minimize approved / all / Expand all; one-line 'what this section is about' under every section title; finished sections show 'approved, in paper' and fold. Page v18.
- 2026-11-14 17:56Z user: 'model' not 'classifier' paper-wide. Replaced in paper (intro 11, background 6, Sec. 3 2, abstract 2) and all drafts; kept only the MEDIC expansion 'Maintenance of Encrypted-traffic classifiers by Direct In-lab Capture' (registered acronym; user to decide). Pre-change copies in session scratchpad pre_model_rename/.
- 2026-11-14 18:00Z workbench: figures/tables referenced by a paragraph shown under it; footnotes rendered. S4-2 v2 (artifact named, step as noun only, shuffle control -> footnote, clearer shapes sentence); S4-3 '(70% including the artifact's steps)'. Style rules (user): 'step' only as a noun; the 22 June artifact named by what it is, not its date (main text). Open: same fixes in S3-7 (paper, needs OK) and drafts 05/07/08/10/11.
- 2026-11-14 18:11Z user: S4.H1 ('Most Degradation Comes in Steps'), S4-2, S4.H2 ('Asynchronous Steps Form the Gradual Decline') approved; S4-3 merged into S4-2 and dropped; S4-F1 approved ('the fit the rule selects'). CIs removed from \TabAnatomy (p12) and caption (user: not convincing). S4-4 rewritten with almost no numbers (ref -> fig:jumps). Pending: S3-7 bootstrap-CI sentence in paper (now unused) + step-verb fix; backbone plan v2 (Transformer, ~55 GPU-h) awaits user go.
- 2026-11-14 18:14Z user: S4-T1, S4-4 approved; S4-5 rewritten number-light. RULE (user): words carry the message, figures/tables the specifics, no or almost no numbers in prose, paper-wide (memory + BRIEF).
- 2026-11-14 18:19Z user: S4-5 approved; S4.H3 -> 'Robustness Across Models, Training Weeks and Cutoffs' (proposed). Number-light rewrite fanned out (4 agents: 04+05, 06+07 incl. S6-5 five-of-eight + S7-10 difference fixes, 08+09, 10+11). Ramp apps: only a TLS post-hoc long-window check exists (a2b_posthoc: 18 ramp apps collateral by donor check), not in NUMBERS/paper; QUIC ramps (5) not analyzed -> asked user.
- 2026-11-14 18:23Z number-light rewrites done for 04 (S4-6..8; S4-F2, S4.H3 approved), 05 (S5-2..12), 06, 07 (not S7-8), 08, 09, 10, 11 (both \missing resolved). Page v31. Ramp + detector agents running.
- 2026-11-14 18:25Z DETECTOR (user: "do not give up on the detector"): new p16_detector.py (CPU) + medic_target.py / b1_repair.py --schedule
  (+ lab_labels_grid optional rec_weeks/sched keys); 9.0 GPU-h, ~15 CPU-job-h; NUMBERS D. Per-app confidence drop / share change flag apps with
  a step 2-9x chance, in the step week, no early warning; old entropy residual ~chance. WHEN: QUIC causal trigger (conf drop > max
  pre-deployment drop; fires W46, W08, W09, W13) 0.689 vs fixed 0.675 vs random 0.657 at 41 labels/wk (weekly 0.701 at 238); TLS trigger never
  fires, no WHEN rule beats fixed intervals even in hindsight. Drafts: 07 S7.H1b, S7-8a, S7-8c, S7-F3 (fig_detector.png, p10 detector, FIGS),
  S7-8b replaces S7-8; 10 S10-2b (alternative to S10-2). Abstract "without ... a signal for when to retrain" now holds for TLS only (user).
- 2026-11-14 18:26Z detector agent done (NUMBERS D; 9.0 GPU-h + ~15 CPU-h): flags changed apps 2-9x chance, no early warning; QUIC causal confidence-drop trigger beats even spacing at equal labels (+0.015 FQ, 41 vs 238 labels/wk); TLS no timing gain. Drafts: S7.H1b, S7-8a/b/c, S7-F3 (fig_detector), S10-2b alt. FLAG: abstract 'no signal for when to retrain' now holds for TLS only (user decision). Page v32.
- 2026-11-14 18:36Z old session: drafting agents stopped by the user; drafts/03-11 + new_refs.bib exist (written by them or the new session). Another session now works on the repo (BRIEF.md, b10 changed on disk), so the old session's 5-hourly wake-up 26ab974a was deleted to avoid duplicate work. Old session idle.
- 2026-11-14 19:30Z user: S4-6 clarified (artifact ref, 'our model' sentence, QUIC models); S4.H4 -> 'Feature Drift Drives the Decline'; S4-7 rewritten ('isolating each drift alone'); RULE drift not shift (feature drift / label-distribution drift) applied to drafts 04/06/09; background 'shifted target distribution' (DA definition, in paper) flagged.
- 2026-11-14 19:34Z S4-6 v3 (FS-Net cite + same apps/weeks; week-1 model and fewer-epochs QUIC model dropped; 'across a range of cutoffs'); S4.H4 -> 'Disentangling Feature Drift and Label-Distribution Drift'. FS-Net vs MM step overlap (scratch check: 62 of 83 MM step apps also FS-Net steps, 46 of 62 within +-1 week) -> added to p9_robustness.py (key FS-w16.overlap_with_MM), job 1201626; NUMBERS when it lands.
- 2026-11-14 19:38Z user: S4-7, S4.H4 approved. S4-6 v4 (names, artifact -> app:measurement, QUIC line -> 'The same holds on CESNET-QUICEXT-25'). FOUND: our model = mm-CESNET-v2 (cesnet-models), introduced in Luxemburk et al. TMA 2023 'Encrypted traffic classification: the QUIC case' (doi 10.23919/tma58422.2023.10199052); paper S3-3 cites luxemburk2023tls (= v1) -> fix pending user OK. Global renames pending OK: 'our model' -> mm-CESNET-v2; TLS/QUIC (as datasets) -> dataset names; every artifact mention -> app:measurement.
- 2026-11-14 19:38Z S4-8: 'both datasets'; footnote on TLS collection-time flattening vs the 10^4 amplification + QUIC uniform sampling; S4-9 (same point) folded into that footnote and removed (copy in scratchpad).
- 2026-11-14 19:39Z S4-8 approved; S4-6 cites luxemburk2023encrypted for mm-CESNET-v2 (bib entry added to paper/refs_downloaded.bib).
- 2026-11-14 19:40Z S4-6 approved. S4-F3: legend + caption now 'feature drift only' / 'label-distribution drift only' / 'x10^4' (p10 decomp redrawn); panel titles still TLS 2022 / QUIC 2024-25 pending dataset-name decision. Sec. 4: all blocks approved except S4-F3.
- 2026-11-14 19:42Z SEC. 4 APPLIED: paper/sections/04 - anatomy.tex (\TabAnatomy expanded inline; figs fig_examples/stepmap/decomp copied to paper/figs); old E reduced to its Case Studies subsection (input right after 04 until Sec. 5 replaces it; pre-edit copy archive/paper/sections/E - anatomy.2026-11-14_before_sec4.tex). Compile 17 pp, 0 errors; undefined: app:measurement, app:robustness (appendix not yet applied), fig:fingerprint, sec:anatomy (old D/E/F refs), sec:why. Workbench: abstract section added (current text from main.tex + open points). Page v41, zip rebuilt.
- 2026-11-14 19:45Z user: abstract 'Maintaining model performance is hard' APPLIED, abstract otherwise approved as is (when-to-retrain wording + MEDIC expansion kept). B3 'shifted target distribution' kept.
- 2026-11-14 19:48Z user: dataset names FULL everywhere; S3-3 fix APPLIED in paper (mm-CESNET-v2 - 2026-11-14 19:56Z checklist passes done (05-11; flags: S5-2r merge, S5-12 cut, S6-6 merge S7-11, S7-8b merge S7-8a, S8-1 merge S7-11, S8-4 cut, A-C-6 cut, A-N-T1 merge). Paper rename done (03: 4, 04: 6 changes; intro/background/abstract unchanged = protocol uses); figs/tables regenerated with full dataset names. 'class mix' -> 'application mix' in drafts, p10, p12. PAGE BUDGET: full draft (approved 1-4 + drafts 5-10, appendix after refs) compiles 19 pp, 0 errors, 0 undefined refs; body ends on p.13 (incl. old 'Use of AI Disclosure', which moves to the appendix) -> at the 13-page limit, ~0.3 p spare. Scratch build: session scratchpad fulldraft/. Page v43.
- 2026-11-14 20:33Z user: S5.H0, S5-1 approved; S5.H1 header options on the page (workbench now shows 'options' and 'flag' header keys in the notes column). Adversarial agent launched: alternative cause categories for the steps (dev/confirm split, placebo weeks; NUMBERS A2x; p17_alt_causes.json).
- 2026-11-14 20:37Z user: S5.H1 option 1 ('Most Steps Occur Without a Client or Server Change'); S5-2 approved (QUIC client caveat -> footnote with 'similar share on TLS'); S5-2r fused into S5-2 ('In contrast, ...'); S5-3 now defines full vs resumed handshake first.
- 2026-11-14 20:42Z CHECKPOINT (before context compaction). Applied in paper: abstract, Intro, Background, Sec. 3, Sec. 4 (+ old E case studies kept after Sec. 4 until Sec. 5 lands). Sec. 5 approved so far: S5.H0, S5-1, S5.H1, S5-2 (S5-2r fused), S5-3, S5-F1, S5.H2 ('Drift in One Application Can Harm Others'); S5-4 edited ('For example', quotes), awaiting OK. OPEN for user: collateral figure (main/appendix/no); pass on S5-4..end, Sec. 6-10, appendix (flags: S5-12 cut, S6-6/S8-1 merge S7-11, S7-8b merge S7-8a, S8-4 cut, A-C-6 cut, A-N-T1 merge); Conclusion S10-2 vs S10-2b; S3-7 fix in paper (drop CI sentence + step verbs); backbone plan (Transformer, ~55 GPU-h) go/no. RUNNING: adversarial cause-categories agent (NUMBERS A2x, p17_alt_causes.json). Pending NUMBERS: FS-Net vs mm-CESNET-v2 step overlap from job 1201626 (p9 key FS-w16.overlap_with_MM). Review page https://claude.ai/artifact/QgiFftiHVvENeiB6XgqWZZ (v51). Rules: memory draft-review-patterns.md + paper-paragraph-writing-prefs.md; BRIEF.md tail.
- 2026-11-14 20:46Z p17 alt-cause analysis (scripts/anatomy/p17_alt_causes.py, adversarial agent, no results yet): cache builds 1202457 (TLS) / 1202458 (QUIC) pending on full cpu-killable; dev check 1202507 (afterok 1202457); full run 1202535 (afterok both, --analyze --half) -> results/anatomy/paper/p17_alt_causes.json; then NUMBERS A2x + REPO_MAP row. Sec. 5 text unchanged until it lands.
- 2026-11-14 21:12Z Sec. 5 review: S5-4, S5.H3 approved; S5-5 footnote now defines p (share of 10,000 permutations, networks fixed; option b drop p) awaiting OK; S5.H4 -> 'A Jump in Depth: Google Services Jump with a Change in Server Handshakes' (option b 'Example Jump: ...') awaiting OK. Workbench v52.
- 2026-11-14 21:15Z Framing (user: prior work measures decay, not why; we diagnose, so we can judge UDA vs lab): proposed on page v53 as Intro slot FR + P2-new (gap sentence) + P6-new (link into MEDIC) + abstract note 4 (first two sentences) + S9-2 clause; P3/P5 already carry it. S5-5 footnote rewritten without p (chance = random reassignment of step weeks; 0.02% / <0.1%). All awaiting OK.
- 2026-11-14 21:15Z S5.H4 approved: option (b) 'Example Jump: Google Services Jump with a Change in Server Handshakes'.
- 2026-11-14 21:21Z Abstract framing opening APPLIED in paper/main.tex (user: ok if under 200 words; 195 words, was 198): 'ETC models degrade severely over time. Prior work measures this degradation but rarely its causes, and the unsupervised DA methods that succeed in vision and NLP fall short in ETC.' Overleaf zip rebuilt (17 pp, 0 errors; 4 undefined refs = sections not yet in paper). Page v56.
- 2026-11-14 21:22Z B3 approved and applied in paper (Background): 'unsupervised DA is a natural candidate'.
- 2026-11-14 21:23Z S5-5: permutation-test sentence removed from the footnote (user); ratios only.
- 2026-11-14 21:26Z S5-5 approved. S5-6 rewritten (user: explain full-size datagrams; late-Dec sentence unclear), awaiting OK.
- 2026-11-14 21:27Z fig_google_weekly redrawn (p10 google_weekly: panel titles, 'full/resumed handshake' legend inside top panel, y 'mean per flow'); old copy archive/figs/anatomy/paper/fig_google_weekly.2026-11-14_before_axes.png; S5-F2 caption defines handshakes and max-size; awaiting OK.
- 2026-11-14 21:36Z Sec. 5 round (page v61): S5-6 rewritten (point: in the step week Google full handshakes change; count-vs-training caveat to footnote; user's question: QUIC model trained on 2024-W41, mean max-size datagrams 4.51 there vs ~4.6 after the drop; scratch check on p17 QUIC cache: packet direction order does not separate failing flows, W08 recall 0.39 rare vs 0.42 common patterns, so no mechanism claimed); S5-7 cites the dataset + footnote 'no public record'; S5-F3 caption states Google full drops ~800 B, others level; S5-8 reframed as prediction + test; S5-9 proposed cut (user asked); S5.H3 reopened (user: unclear) -> 'Applications on the Same Server Network Jump in the Same Week'. Flag: fig_feb17_hourly colors differ from fig_google_weekly. Pages: approved-in-paper text ends p5 of 13 (sec 4); full draft body 13 pp.
- 2026-11-14 21:41Z S5.H3, S5-8 approved; S5-9 removed and S5-F2 (fig_google_weekly) pulled (both kept in archive/results/reports/workbench/drafts/05_why.removed_blocks.tex). CRITICAL OPEN: S5-6 (user: 'the datagram is not it'; max-size datagram count after the drop equals the 2024-W41 training-week value) -> subagent investigating with interventions on the source_final model (scripts/anatomy/p18_google_input.py -> results/anatomy/paper/p18_google_input.json, NUMBERS A3c); S5-7 depends on it.
- 2026-11-14 21:43Z S5-10 approved after edit (docker-registry: whole packet-size profile changes from the server's first reply). S5.H5 reopened (user: not clear) -> 'Case Studies: A Server Move and a Change on the Same Server', awaiting OK.
- 2026-11-14 21:47Z S5.H5 approved (b) 'Case Studies of Individual Jumps'; S5-F4 approved. S5-11: approved only if per-case audits all APPROVE; 6 audit subagents running (chrome-remotedesktop, adobe-updater, xiaomi-tracking, openx, nvidiagfe-services, eset-edtd+opera-weather; scripts/anatomy/p19_case_<app>.py -> results/anatomy/paper/p19_case_<app>.json; they do not touch NUMBERS/STATUS; parent consolidates into NUMBERS A7b). S5.H6 -> 'Data-Collection Changes Hit Many Applications in the Same Week' and S5-12 shortened to 4 lines (user: 'measurement' unclear, a LOT shorter), awaiting OK.
- 2026-11-14 21:51Z fig_cases docker panel: was median of SIGNED size per position (mixed directions); c1_case_evidence.py now also writes median_client_size / median_server_size per position (docker-registry rerun, old JSON archive/results/anatomy/cases/tls_docker-registry.2026-11-14_before_dirsizes.json); p10 cases() plots one median per direction (client up, server down; positions with < 10% of flows in a direction omitted). S5-F4 caption updated, needs OK.
- 2026-11-14 21:51Z S5.H6 approved ('Data-Collection Changes Affect Many Applications in the Same Week'); S5-12 approved (exporter update analyzed in the appendix, only traffic after it used; artifact clause removed). Sec. 5: 16 of 21 blocks approved; open: S5-6 (CRITICAL, p18), S5-7, S5-F3 (depend on it), S5-F4 (new per-direction panel), S5-11 (case audits).
- 2026-11-14 21:54Z fig_cases: client and server packet sizes now in two stacked panels (user: both directions in blue made no sense); S5-F4 caption updated, needs OK. Case audits in: chrome-remotedesktop APPROVE, xiaomi-tracking APPROVE (onset 27 Jun AS8069->AS20940, exposure 0.000), nvidiagfe-services APPROVE WITH CHANGE (wrongly assigned flows 98.8% outlook). Git commit on imc27 (user: update git); 8 worktree-deleted files restored and archived instead of deleted.
- 2026-11-14 20:42Z NUMBERS A1: FS-Net vs mm-CESNET-v2 overlap recorded (job 1201626: 62 of 83, 46 within +-1 wk).
