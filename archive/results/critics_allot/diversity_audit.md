# Diversity-embedder test — validity audit

Job 639646 (train diverse quarter embedder, RUNNING ~epoch 8/30) + chained 639653
(diag_diverse_embedder_probe.py, PENDING on afterok). Audited 2026-07-04.

Baseline being challenged: frozen quarter_eq oracle linear probe = **0.6157**
(`results/allot_maintenance/linear_separability.json`, quarter_eq.probe_mean;
deployed 0.5636, retrain 0.6692).

## Check-by-check

### 1. NO DRIFT LEAKAGE — **PASS (strong)**
`exps/allot_multimodal_diverse/quarter_eq/slice_manifest.json`: all 52 train + 13 val
chunks are `domain_1/chunk_2024-09-*` (Sept 14 20:00 → Sept 17 12:00). Every training
chunk is Sept-2024 SOURCE domain. The degraded windows the probe targets are
domain_2/3 (Feb/Mar 2025). Zero degraded-domain chunks in training. The test is not
cheating.

### 2. QUANTITY CONTROL — **CONCERN**
- Diverse train rows: **5,042,016** (`logs/diverse_emb_q_639646.out:8`, "Train: 5,042,016").
- Original quarter_eq train rows: **6,932,195** (`logs/20260601_105016_allot_mm_train_quarter_428852_1.out`).
- Diverse sees **~27% FEWER** training rows, not "same ~7M". (The "7,202,875 samples"
  printed at norm-stats time is train+val combined, not train.) Cause: window-frac 0.14
  yields ~36M rows over 52 chunks, and train-data-frac 0.14 subsamples to 5.04M; to match
  6.93M you'd need train-data-frac ≈ 0.19.
- Direction is FAVORABLE to the hypothesis (diverse is handicapped on quantity). If the
  diverse probe still beats 0.616 the conclusion is robust a fortiori; if it ties, the
  fewer-rows confound blocks a clean "diversity doesn't help" reading. Not fatal, but the
  slurm comment's "SAME data quantity" is inaccurate.

### 3. SPREAD — **PASS, with corrected numbers**
Train chunks span Sept 14 20:00 → Sept 16 23:00 = **3 distinct dates / ~2.2 days**
(val extends to Sept 17). Original spanned Sept 14 07:00–13:00 = **7 hours, 1 date**.
Spread genuinely increased ~7×. But the slurm comment's "~5 days / 65 chunks" is
overstated: 65 one-hour chunks ≈ 2.7 days total, ~2.2 days of it training.

### 4. SAME ARCHITECTURE & MAPPING — **PASS**
`label_mapping.json` byte-identical to original (diff: IDENTICAL); 113 classes both.
`config.json` differs ONLY in `TRAIN_DATA_FRAC` (1.0 → 0.14). Same Multimodal_CESNET
backbone. Probe loads head with K=len(panel_map)=113 from the original panel mapping,
which matches the diverse model's mapping — head/rows aligned.

### 5. CONVERGENCE / SANITY — **PASS (sane), minor note**
Loss monotone 0.909→0.665 (ep1→8), val acc stable ~79.0% (76.2→79.1), no NaN/diverge.
Original final val acc 82.9%. NOT directly comparable: diverse val set = held-out Sept-17
day (13 chunks); original val = same-day Sept-14 (2 chunks, easier). Diverse val acc is
NOT a probe confound (probe runs on degraded windows, not val).

### 6. PROBE FOLLOW-UP FAIRNESS — **BUG (must fix before trusting the number)**
`scripts/analysis/diag_diverse_embedder_probe.py`:
- **Sample-fraction mismatch (10×).** Probe defaults `--data_sample_frac 0.1` and the
  slurm (`diverse_probe.slurm`) does NOT override it. The frozen 0.616 baseline was
  computed on the **1%** stored inference embeddings (`window_28.npz`: 8118 emb rows =
  exactly 1.0% of 811,820; median ~20/class, 88 classes ≥ MIN_PER). At frac 0.10 the
  diverse probe forwards ~10× more rows → ~200/class. The oracle LR probe's macro-F1 rises
  with per-class training count, AND the set of classes clearing MIN_PER=8 changes — so
  diverse could beat 0.616 (or shift either way) purely from sample size, independent of
  embedder quality. This breaks apples-to-apples.
- **Window-set mismatch (minor).** Diverse averages windows 23–51 = 29 windows; frozen
  stored is missing window 36 → averages 28. Diverse includes w36, frozen doesn't.
- **Normalization — CORRECT.** Uses the diverse model's OWN `normalization_stats.npz`
  (line 55, exp path exists), not the original's. Good.
- **Split protocol — MATCHED.** Both: rng seed 0, MIN_PER=8, TRAIN_FRAC=0.6, disjoint
  per-class, LogisticRegression(max_iter=1000, C=1.0, class_weight='balanced'). Good.
- **Label mapping / row selection — MATCHED** (panel quarter_eq mapping, identical file).

### 7. INTERPRETATION GUARDRAILS — **CONCERN (blocked by #6)**
Decision rule `probe−0.616 > 0.03 ⇒ DATA problem, else DOMAIN gap`. Sound in principle
and the frozen 0.616 IS computed by the same disjoint-oracle protocol
(`diag_linear_separability_allot.py`). BUT because of the 10× frac mismatch (#6), the
+0.03 threshold can be crossed spuriously by sample size, not embedder quality. Both
numbers must be computed at the IDENTICAL data_sample_frac before the rule is applied.

## Overall verdict

**Training run (639646): VALID.** No leakage, correct architecture/mapping, sane
convergence. Only caveat: it trains on ~27% fewer rows than the original (favorable-
direction confound), and the "5 days / same quantity" description is loose.

**Probe run (639653) as configured: DO NOT TRUST.** The 10× data_sample_frac mismatch
(0.10 vs the frozen baseline's 0.01) makes diverse-vs-frozen not apples-to-apples; a
"diversity helps" result could be a sampling artifact.

## Corrected config to rerun

Re-run the probe at the frozen baseline's fraction (cheapest fix):

```bash
$PY scripts/analysis/diag_diverse_embedder_probe.py --panel quarter_eq \
    --data_sample_frac 0.01
```

Optionally also restrict to the frozen window set (drop w36) for an exact intersection,
and — if you want a clean quantity control too — retrain the embedder with
`--train-data-frac 0.19` to match 6.93M rows (not required if you accept the favorable-
direction handicap and state it). Do NOT compare the current frac-0.10 probe number
against 0.616.
