# Repo map (IMC '27) — reorganized 2026-11-02

One path from data to every paper number. Anything not on that path is in `archive/<original path>` (see archive/README.md;
`archive/MOVES.tsv` lists every move). Nothing was deleted except the unused TLS v1 dataset copy (user-approved).

## Data (/home/anatbr/dataset/)
| dataset | path | notes |
|---|---|---|
| CESNET-TLS-Year22 | CESNET-TLS-Year22_v2 | 53 weeks, 180 apps; label_mapping.json, normalization_stats{,_clipmask}.npz |
| CESNET-QUICEXT-25 | CESNET-QUICEXT-25 | raw/ (Zenodo zips), weeks/<YYYY-Www>/{train,test}.parquet, labels_v2_bare1/ (servicemap labels), datazoo/ (servicemap.csv) |
| Tor WF (TemporalDrift) | wf_temporal | includes its own cache/ and cache_clipmask/ |

## From data to the paper
| paper item | script(s) | inputs | output |
|---|---|---|---|
| TLS per-app weekly F1 panel (anatomy input) | scripts/analysis/precision_isolation_ablation.py via slurm_files/p2_caches_gpu.slurm | results/inference/cesnet_mm_repro_w16_vanilla | figs_repro/isolation_scores_cache.npz (week-1: figs_repro/isolation_w1/, slurm_files/repro/wk1_maint_cpu.slurm) |
| step-vs-ramp rule | scripts/analysis/e4_step_vs_ramp_sweep.py, scripts/anatomy/anat_common.py | panel | results/critics/{step_vs_ramp_fits,e4_threshold_sweep}.json |
| A1 adaptation damage | scripts/anatomy/a1_adaptation_damage.py, p5_a1_paper.py | results/inference*/ method dirs (below) | results/anatomy/a1_*, results/anatomy/paper/a1_tls_v2.*, figs/anatomy/paper/tab_a1.* |
| A2 cause taxonomy (pre-registered) | scripts/anatomy/a2_jump_taxonomy.py (+a2b) | panel, results/critics_repro/lab_labels/meta_full | results/anatomy/a2_taxonomy.*, a2_cache* |
| A3 robustness, A4-A9 22 June, A10 ASN co-jump | scripts/anatomy/a3*..a10* | panel, TLS parquet | results/anatomy/a3*..a10* |
| QUIC source model, inference, anatomy | scripts/anatomy/b1_train_source.py, b1_infer.py, b1_anatomy.py | CESNET-QUICEXT-25 | results/anatomy/quic/, b1_quic_anatomy.* |
| QUIC 17 Feb, taxonomy, repair, TTA | b1_w08_*.py, b1_infra.py, b1_taxonomy.py, b1_repair.py, b1_anchor.py, b5_tta_quic.py | idem | results/anatomy/b1_*, quic/repair/, quic/infer_tta_* |
| Tor onset | scripts/anatomy/b2_wf_onset.py | results/inference_repro/wf_day0_vanilla | results/anatomy/b2_wf_onset.* |
| Paper tables/figures (anatomy) | scripts/anatomy/p1_side_by_side.py, p2_taxonomy_table.py, p3_feb17.py, p4_fig_jumps.py, p5_a1_paper.py | above | figs/anatomy/paper/, results/anatomy/paper/ |
| Earlier anatomy figures (step vs ramp, onset, week 10, decomposition, Firefox endpoints, t-SNE) | scripts/viz/fig_*_repro.py, gen_step_vs_ramp_fits_repro.py, firefox_*/endpoint_recall_*, fig1_hero_shared.py | panel, results/case_studies/, results/tsne_cache | figs_repro/ |
| Repair with lab labels | scripts/analysis/lab_labels*.py, scripts/data_prep/lab_labels_*.py, slurm_files/lab_labels/ | dense pool results/inference/cesnet_mm_repro_w16_fullemb | results/critics_repro/lab_labels/, docs/results/LAB_LABELS_*.md |
All paper numbers: docs/NUMBERS.md (with the protocol: weeks, metric, anchors, label rule).

## Models (exps/)
cesnet_mm_repro_w16_nw2 (TLS week-16 source, main backbone; slurm_files/train_repro_w16_nw2.slurm), cesnet_mm_abl_cmsched
(week-1 source), repro/weekly_retrain{,_valtrain} (anchors), repro/dann_fwd_w16 (DANN), repro/baseline_unialign_w16,
repro/lablabels_retrain_*, repro/wf_temporal + wf_temporal (Tor), cesnet_fsnet_src16 / cesnet_fsnet_retrain /
cesnet_fsnet_dann_fwd_w16_v01 / baseline_unialign_fsnet_w16 (FS-Net). QUIC models live in results/anatomy/quic/.
Also kept because live modules reference them as defaults: cesnet_cnn, cesnet_v3, cesnet_multimodal_each_week_train_v01,
cesnet_tls_dann_fwd_w16_v01, baseline_unialign_w16.

## Method outputs read by A1 and the repair (results/)
- MM week-16: inference/cesnet_mm_repro_w16_vanilla (static), inference_repro/week_16_{bnstats,tent,cotta},
  inference_repro/baseline_{netttt_st,unialign,droidevolver}_w16, inference_repro/proteus_w16,
  inference_repro/dann_fwd_w16_{diagonal,lastepoch_diagonal}, inference_repro/weekly_retrain_diagonal, inference_repro/valtrain,
  inference_repro/lablabels.
- FS-Net: inference/fsnet_{source16,bnstats_w16,tent_w16,cotta_w16,netttt_st_w16,unialign_w16,droidevolver_w16,
  dann_fwd_w16_diagonal,weekly_retrain_diagonal}, inference/proteus_fsnet_w16.
- Week 1: inference_repro/week_1_{vanilla,cotta}, inference_repro/dann_fwd_w01_diagonal.
- Kept because imported legacy modules reference them: inference/{week_16_inference, week_1_inference, proteus_w16,
  baseline_*_w16, dann_fwd_w16_diagonal, weekly_retrain_diagonal}, inference_auditfix/{week_16_vanilla,week_16_arcface,
  week_1_vanilla}_bs64, critics/*.json, critics_k5, critics_repro/*_repro.json, detection_round2, ood_baseline, repair.

## Caches (regenerable; producer -> consumer)
| cache | producer | consumer |
|---|---|---|
| figs_repro/isolation_scores_cache.npz, isolation_w1/, estimator_variants_cache.npz | precision_isolation_ablation.py / isolation_estimator_variants.py | anatomy panel, A3 week-1 |
| results/anatomy/cache | anat_common.load_counts (auto-refreshes when weeks appear) | A1, A4 |
| results/anatomy/paper/cache | p5_a1_paper.py | A1 paper table |
| results/anatomy/a2_cache, a2_cache_ramp | a2_jump_taxonomy.py | A2, A2b |
| results/anatomy/quic/panel_source_2024-W41.npz | b1_anatomy.panel | all QUIC anatomy |
| results/anatomy/quic/repair_pool | b1_repair.py | QUIC repair |
| results/critics_repro/lab_labels/{input_cache,emb_cache,meta,meta_full,train_select} | lab_labels_* data prep | repair |
| results/tsne_cache, results/case_studies | fig1_hero_shared.py / firefox_allyear_build.py, endpoint_recall_build.py | figure scripts |

## Docs (single source of truth)
| file | role |
|---|---|
| CLAUDE.md | minimal: pointers + rules |
| docs/STATUS.md | the only live file: status, TODO, decisions, jobs, log |
| docs/NUMBERS.md | every paper number with its source + protocol |
| docs/REPO_MAP.md | this file |
| docs/IMC27_TASK.md | frozen brief (instructions, budgets, approval rules) |
| docs/results/*.md | evidence behind NUMBERS (several written by scripts: lab_labels_*.py, results_tables.py, a2_jump_taxonomy.py); not edited by hand except to append |
| docs/audits/LABEL_PROTOCOL_AUDIT.md, docs/drift_case_studies/ | evidence: label audit, per-app case studies |
| results/anatomy/*.md, figs/anatomy/paper/*.md | script outputs (auto-generated) |
| paper/ | Overleaf manuscript sync (paper/litrature/SUMMARIES.md = related-work notes) |

## Rules
- One script -> one output file; results docs are updated in place (dated line), never `_v2`/`_PROVISIONAL` copies.
- New analyses go into a stage directory (scripts/anatomy for the paper); no scratch directory in the repo.
- Superseded material goes to `archive/<original path>` with `git mv`; never delete outputs.
- Paper figures are PNG only.
