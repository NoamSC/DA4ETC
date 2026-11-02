# STATUS — the single live file (status, TODO, decisions, jobs)

status: RUNNING
session_id: bceca310-2dfb-5faa-b359-ed30cc05abff   (local Claude Code session UUID; CCR id session_015L9noHjr4Apw1ARNEvYDDi)
last_heartbeat: 2026-11-02T12:09:24Z
current_step: STEP 2.5 (A1 with QUIC rows) and STEP 3 wrap-up; repo reorg done (QUIC dataset copy = job 1115298)

Deadlines: register title + abstract Tue 10 Nov 2026, submit Tue 17 Nov 2026 (23:59 AoE). 13 pages + unlimited refs/appendix.
Brief (frozen, never edited): docs/IMC27_TASK.md. Numbers: docs/NUMBERS.md. Repo map: docs/REPO_MAP.md.
Update rule: this file is edited in place; every change gets a dated line in "Log". No other status/plan/todo files.

## Next actions
1. When job 1115298 (QUIC dataset copy) is done: move scripts/ops/move_quic_dataset.slurm to archive/scripts/ops/; rerun
   p3_feb17 via anat_cpu.slurm and md5-compare results/anatomy/paper/p3_feb17.json with the pre-move copy in the session
   scratchpad (reorg/p3_feb17.pre.json). Until then do not run scripts that read QUIC raw data (b1_* readers, p3).
2. When job 1115168_4 (Proteus TLS week 29) is done: run p5_a1_paper.py via anat_cpu.slurm (TLS A1 refresh + QUIC AdaBN/TENT
   rows) -> figs/anatomy/paper/tab_a1.*; write NUMBERS.md section 5; recheck abstract claim C4 (no method helps unchanged apps).
3. Commit of the reorg: waiting for the user (3,161 staged renames).

## TODO (day by day; [x] done, [ ] open)
- Mon 2 Nov: [x] state reconstruction, plan, watchdog + 5-h wake-up; [x] side-by-side table (TLS vs QUIC, +/- clusters, 1000-perm
  control); [x] taxonomy table (full vs resumed); [x] 17 Feb table (ASN of all 15, non-jumpers, flight bytes); [x] F1-over-time
  figures; [x] abstract check (all OK); [x] repair case study draft; [x] QUIC scratch acc rule (0.817); [x] AdaBN + TENT on QUIC
  (1.6 GPU-h); [x] repo reorg + single-source docs.
- Tue 3 Nov: [ ] A1 table with Proteus 35/36 + QUIC rows (after 1115168); [ ] NUMBERS.md section 5; [ ] p3 recheck after dataset move.
- Wed 4 Nov: [ ] abstract numbers final check vs NUMBERS.md (user deadline Wed 4 Nov); [ ] QUIC repair figure (fig_quic_repair.py).
- Thu 5 - Fri 6 Nov: [ ] research-review pass on anatomy + repair numbers (row sets, populations, thresholds); [ ] fixes.
- Sat 7 Nov: [ ] STEP 2 done (anatomy tables/figures final in figs/anatomy/paper/).
- Sun 8 Nov: [ ] STEP 3 done (NUMBERS.md repair part final); [ ] park any job not landed; [ ] RECREATE the 5-h wake-up (expires 9 Nov).
- Mon 9 Nov: [ ] writing support: table .tex snippets, figure list with captions, numbers per paper section.
- Tue 10 Nov: [ ] registration: final check of every abstract number.
- Wed 11 - Fri 13 Nov: [ ] appendix tables (FS-Net, week-1 source, threshold sweep, Tor onset), open-science/artifact inventory.
- Sat 14 - Sun 15 Nov: [ ] full number audit of the draft; verify-citations.
- Mon 16 - Tue 17 Nov: [ ] buffer, submission.

## Open flags for the paper text
- 17 Feb: only Google's front end (AS15169) changed; of the 15 W08 jumpers 12 are Google services (11 with measurable flight
  shrinkage; google-usercontent is at the 10-packet window ceiling); cloudflare-cdnjs is collateral (discord flows); connectad and
  usercentrics are small and unexplained.
- "The aggregate decline is smooth" holds for TLS only; QUIC's aggregate macro-F1 itself steps on 17 Feb.
- Inflation: controlled same-head pairs give +0.09..+0.12 (max +0.117); "up to 0.13" only vs the old pipeline's 0.786.
- QUIC scratch: lr 1e-3 (deviation from TLS 3e-3), pre-NaN checkpoint; GeM exponent caveat.
- Docker-packet and feature-fingerprint paper figures: their producer scripts are not in the repo.

## Decisions (user, dated)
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
| 1115168_4 | Proteus TLS week 29 (Phase 2b P3) | running | results/inference_repro/proteus_w16/WEEK-2022-29.npz |
| 1115298 | QUIC dataset copy + verify + remove source | running | /home/anatbr/dataset/CESNET-QUICEXT-25 |
| 1115167 | QUIC scratch lr 1e-3, stop acc, W21-W22 | done | quic/repair/scratch_K1000000_S1_seed0_lr1e-3.json (0.817) |
| 1115205 / 1115207 | QUIC AdaBN / TENT, 30 weeks | done | results/anatomy/quic/infer_tta_{bnstats_bs256,tent_bs64}/ |
| 1115174 / 1115182 | side-by-side (1000 perms) / 17 Feb table | done | results/anatomy/paper/ |
GPU ledger QUIC: ~36.8 (before 2 Nov) + 1.5 (scratch) + 1.6 (TTA) = ~39.9 of 80 GPU-h.

## Resume mechanism
- In-session wake-up: CronCreate, every 5 h at :17 local; id and expiry in Log. Recreate on 8 Nov (expires after 7 days).
- Outside: crontab on c-001 `30 */5 * * * /home/anatbr/students/noamshakedc/da4etc/scripts/ops/claude_watchdog_imc27.sh`
  (resumes THIS session_id only if status is RUNNING and last_heartbeat >= 6 h old; own flock; log logs/claude_watchdog_imc27.log).

## Log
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
