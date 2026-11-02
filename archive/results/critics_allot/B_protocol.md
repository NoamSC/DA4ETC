# Critic B — Protocol fairness & correctness of `fig_maintenance_strategies_allot.png`

Scope: the 6-curve maintenance figure for the closed-world (anonymized) dataset.
Read-only audit + recomputation. No results or jobs were modified.

Artifacts audited:
- generator `scripts/analysis/fig_maintenance_strategies_allot.py`
- eval `scripts/inference/run_allot_retrain_eval.py`
- repair (pass B) `scripts/analysis/allot_ours_repair.py`
- signals (pass A) `scripts/analysis/allot_ours_signals.py`
- `results/allot_maintenance/{curve_means.json, ours/*, retrain_sparse/*, retrain_mid_w*/*, STATUS.md}`
- panel/DANN/CoTTA inference npz under `exps/allot_multimodal/`

Bottom line up front: **the figure is protocol-fair and the headline numbers reproduce
exactly. All 6 curves are scored on bit-identical eval rows per window, with an identical
present-class mask, and `ours_minus_deployed` is a genuine matched-window delta.** The
remaining items are disclosure obligations (DANN=single frozen model, CoTTA=favorable
bs256 variant, retrain optimistic one-window lag), not correctness bugs.

---

## Findings (ranked by severity)

### 1. EVAL-ROW IDENTITY across all 6 curves — **PASS**
Every curve's stored `true_labels` are **bit-identical** to the deployed panel npz for
every window (recomputed, 0 mismatches):

```
early_eq   checked {dann:47, cotta:47, retrain_sparse:12, retrain_mid:24}  row-id fails {all 0}
quarter_eq checked {dann:35, cotta:35, retrain_sparse:9,  retrain_mid:18}  row-id fails {all 0}
ours       47/47 (early) and 35/35 (quarter) windows, 0 row-id fails vs deployed
```
Mechanism is sound: all loaders use `label_mapping=panel_map, data_sample_frac=0.1,
seed=42` and the loader's per-file `df.sample(frac, random_state)` is deterministic in
(mapping, frac, seed), so rows AND order match. Normalization uses each model's own stats
(values only, never row selection) — correct. Both GPU passes hard-assert true-label
identity vs the stored npz: signals `allot_ours_signals.py:235` (ref) and `:265` (fwd);
repair `allot_ours_repair.py:194`. Pred labels are allowed to differ marginally (TF32/
tie-break) but all detector/repair quantities are computed self-consistently from the same
pass, so this does not leak into fairness.

### 2. PRESENT-MASK CONSISTENCY + matched-window delta — **PASS**
The figure computes the mask **once** from the deployed npz per window
(`fig_...py:78`): `present = (Ntrue>=30) & isfinite(f1_ref) & (f1_ref>0)`, `f1_ref` =
deployed per-class F1 on the ref window (early:01, quarter:13). The SAME `masks[w]` is
applied to every curve including ours (`ours_curve` line 103). `ours` has n=47/35 windows
— identical to deployed's n=47/35 — so `ours_minus_deployed` is computed per-window on the
common set then averaged (`fig_...py:150-153`), i.e. a **matched-window mean of per-window
deltas**, not a mean-of-means artifact.

Independent recomputation reproduces `curve_means.json` **exactly**:
```
early_eq   ours_minus_deployed = -0.021781   (curve_means: -0.021781)
quarter_eq ours_minus_deployed = -0.027759   (curve_means: -0.027759)
```

### 3. RETRAIN union->panel conversion + fairness — **PASS** (one disclosure caveat)
`run_allot_retrain_eval.py:130-137` builds `conv[union_idx] = panel_idx if appId in
panel_map else -1`; predictions outside panel space become `-1`. The figure's
`per_class_f1` (lines 46-58) counts `-1` as a **miss** (`ok = pred>=0`; `-1` never enters
`tp`/`pc`, but the true class still enters `tc`, so recall drops). Out-of-panel preds are
counted as misses, **not dropped** — correct, no silent inflation. Retrain evals on the
same rows (verified in item 1).

Caveat (disclosure, not a bug): retrain-sparse trains on window `w-1` and evals on `w`
(one-window lag, `pair_of[w]=w-1`, asserted `u<w` at line 100). This is slightly
**idealised UP** vs a real deployment (no collect/label/train latency). Since retrain still
wins by a wide margin, the optimism does not change the paper's conclusion, but the caption
should state "train w-1, eval w (optimistic one-window lag)".

### 4. RETRAIN SPARSITY — **PASS**
Sparse points are real trained-model evals (`--mode pairs`), plotted as markers `'s'` with
a dashed connector (`fig_...py:131`), label "Retrain (sparse)". On disk: early windows
{2,6,10,14,18,26,30,34,38,42,46,50} (n=12), quarter {14,18,26,30,34,38,42,46,50} (n=9) —
every ~4th window, **not interpolated**. The empty pair 21:22 is correctly absent.
Curve means report n=12 / n=9. Sparsity must be disclosed in the caption (STATUS commits to
this).

Extra check — is the sparse curve-mean comparable to deployed's 47-window mean? Yes:
deployed restricted to the sparse windows = 0.5879 (early) / 0.5533 (quarter), essentially
equal to the full 47-window deployed means 0.5862 / 0.5537. So the every-4th subset is
representative (no easy/hard-window cherry-picking). Matched retrain-minus-deployed =
**+0.096 (early) / +0.123 (quarter)**, consistent with the "+0.10..0.20 headroom" claim.

### 5. DANN = single frozen model; CoTTA = favorable bs256 — **PASS (disclosure-dependent)**
DANN: `exps/allot_multimodal/early_eq_dann/weights/best_model.pth` is a **single** DANN
model per slice, evaluated frozen over 48 windows (label mapping identical to the panel:
verified `==`). This is NOT the per-window transductive DANN diagonal used on CESNET. The
figure legend says just "DANN" — honest but the report/caption **must** state it is one
frozen DANN model evaluated forward (STATUS item (b) commits to this).

CoTTA: the figure reads `inference_cotta_bs256` (the favorable variant; bs256 present-F1
0.392/0.431 vs bs default 0.255/0.350) and labels it generically "CoTTA". This mirrors the
CESNET choice but the favorable-variant selection **must be disclosed** (curve key
`cotta_bs256` records it).

### 6. HOLDOUT — no leakage into "ours" — **PASS**
`allot_ours_repair.py:250` marks the bought current shots `held[st['rows'][sidx]]=True`;
eval uses `em = ~held` (line 277) for all of `f1_ours`, `f1_ours_replace`, `f1_deployed_em`.
The shots the head trains on (`st['emb'][sidx]`) are the exact rows excluded from eval — no
train/test leakage. Held fraction is negligible:
```
early_eq   25990/28,830,181 = 0.090%  (max window 0.227%)
quarter_eq 22540/20,480,828 = 0.110%  (max window 0.221%)
```
Total labels bought = 25990 (early) / 22540 (quarter), K=10, train=flags_v5, route=flags_v4
(matches `summary.json`). Note the figure's deployed curve (`froz`) is scored on ALL rows
while ours is scored on the held-excluded rows; at 0.09% this shifts the delta by <2e-4 F1
— immaterial, and the direction (drop labeled shots) does not favor ours.

### 7. Recomputation of the headline delta — **PASS**
Reproduced from the per-window npz (`ours/<panel>/window_XX.npz` `f1_ours` vs deployed
panel npz, same mask): **-0.021781 (early) / -0.027759 (quarter)**, exactly matching
`curve_means.json`. Confirmed matched-window (same 47 / 35 windows, per-window delta then
mean).

---

## Notes / non-blocking observations
- The repair script's in-loop diagnostic print uses `rz['f1_ref']` from pass A (its own
  forward pass), whereas the FIGURE uses `f1_ref` from the deployed npz. The figure is the
  single source of truth and applies one consistent mask to all curves, so cross-curve
  fairness is unaffected; the pass-A print is diagnostic only.
- The "ours" method here is heavily adapted from the CESNET recipe (decouple train v5 /
  route v4, source eviction, fresh max_iter=300 fit, paid-bank OFF). These are legitimate
  method choices but the honest finding (STATUS "OUTCOME"/"BUDGET PROBE RESULT") is that
  cheap frozen-head few-shot repair does NOT recover Allot's feature-level drift (ours
  ≈ deployed, slightly negative), unlike CESNET teleportation drift. The figure reflects
  this honestly (ours tracks deployed; retrain wins). This is a drift-heterogeneity result,
  not a protocol flaw.
```

---

## Verdict
The figure is **protocol-fair** and the numbers are **trustworthy**. No BUG found; all 7
audited axes PASS. The only obligations are caption/report disclosures already committed to
in STATUS.md.
