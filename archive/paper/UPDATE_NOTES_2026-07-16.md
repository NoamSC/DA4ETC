# Paper update notes — per-section bottom lines to change (2026-07-16)

*Generated after the overnight campaign (label-prior mechanism, estimator sweep,
jump-and-stay, WF+ArcFace OSR, backbone/latent/normalization). 2–3 sentences per
section: what to change and why. Numbers from `results/critics/*` and `OVERNIGHT_REPORT.md`.
Does not touch `main.tex`.*

## §1 Introduction
Reframe the contribution: the maintenance method is **discrete detection + a current-week label-prior correction on the refit head**, not detection+targeted-repair alone. State up front that the honest baseline (uniform/"flat" relabeling) is strong *because it implicitly corrects label shift*, and that MEDIC+prior-correction nearly matches it at a fraction of the labels — turning the "uniform is hard to beat" observation into the paper's positive result.

## §2 Related Work
Pull the **online-label-shift / prior-estimation** family (BBSE, RLLS, EM/MLLS/Saerens) to the foreground as the estimator for the *repair* prior, not only for detection. Keep global-UDA/TTA and OSR framed as monitoring-only; we now have cross-dataset + cross-backbone evidence that OSR is not a repair signal. **Every method in the inventory below must appear in Related Work** — this is the checklist to reconcile against `paper/litrature/SUMMARIES.md` when the section is rewritten.

### §2 comparison inventory — everything we benchmark against (put each in Related Work)
*Maintenance / repair baselines:* frozen "untouched" deployed head; weekly full retrain (oracle upper bound); **uniform ("flat") relabeling** (strong reference; the deployable form `flat∝BBSE-pred`=0.727 costs ~10× MEDIC's labels — see §5); uniform-per-app (no-prior control, 0.666); **MEDIC = RLLS-flagged K-shot accumulating bank + cold LR refit + RLLS label-prior correction** (the method, 0.718); quarterly stable-set refresh; windowed / EMA / current-week-only banks; ADWIN adaptive windowing (wash vs accumulate); oracle-detection and oracle-repair ceilings (R1/R2/R3); few-shot repair heads — Mahalanobis/prototype, NCM, SimpleShot/multi-prototype (all lose to LR+RLLS by ~0.09).
*Global UDA / TTA (all shown to give negative transfer / monitoring-only):* DANN, TENT, CoTTA, BN-stats, OWAD, self-training, deep-ensemble/DE++.
*Detection / OOD / OSR (region-residual + per-flow):* our BBSE-corrected entropy residual; MSP, MaxLogit, Energy, Entropy, GEN, KL-matching; kNN, Relative-Mahalanobis (RMD), ViM, SHE, max-cos, NN-guide; OpenMax, PostMax/EVT, NNDR, NCM-disagreement, uncorrected residual.
*Label-shift prior estimators (for the repair correction):* BBSE-hard (shipped), BBSE-soft, **RLLS (best deployable)**, EM/MLLS (Saerens), naive q̂, argmax-histogram; (earlier: BCTS).
*Backbones / tasks compared:* FlowPic CNN, Multimodal-CESNET (CE), ArcFace-snapshot, RPL (reciprocal-point learning); Multimodal-WF (Tor). Datasets: CESNET-TLS-Year22, CESNET-QUIC22, Allot, WF-TemporalDrift.

## §3 Key Finding: Drift Is Discrete and Per-Application
Holds, with one honest nuance: drift is discrete and **mostly** persistent (jump-and-stay), but not strictly — forgetting old post-jump labels (windowed bank) costs ~0.02–0.03 macro-F1 even with an oracle detector, so retention helps. The discrete/per-application thesis and the feature-vs-volume decomposition stand unchanged.

### §3.4 Global Adaptation, Measured
Strengthen the headline claim: **allocation, not detection, is the ceiling** — oracle detection + oracle-ish repair (0.702) still sits *below* uniform relabeling (0.727), so a better detector cannot close the maintenance gap. Global adaptation remains negative-transfer/monitoring.

## §4 MEDIC (Detection + Targeted Repair)
**Major update — the full method is now RLLS end-to-end.** MEDIC = **RLLS-corrected entropy-residual detection** → collect K labels for flagged applications → **cold** LR head refit on the accumulating targeted bank + a **current-week label-prior correction** (logit adjustment `logit_c += log π̂_t(c) − log π_s(c)`), with π̂_t estimated by **RLLS (regularized BBSE)**. Canonical final-quarter macro-$F_1$ = **0.718** (week-16 source). Two things to state: (i) the head is a *cold* refit each week (stateless, parallelizable, reproducible — not a warm/online fine-tune), and (ii) the targeted-repair-only description is now incomplete because without prior-correction it underperforms broad relabeling (0.670 vs 0.727).

## §5 Results — A Year of Maintenance
Reframe uniform/"flat" relabeling as a strong baseline *because it carries the current-week label prior*: two controls prove the mechanism — stripping the prior from uniform (uniform-per-app) collapses it 0.729→0.666 (≈ targeted 0.670), and adding the oracle prior to targeted recovers ~92% (0.670→0.722). Headline for the maintenance figure: the **full-RLLS MEDIC (RLLS detection + RLLS prior) = 0.718, within 0.009 of the deployable broad baseline (0.727)** at ~1/10th the labels. Report the repair-prior estimator ladder (detection fixed): uncorrected 0.670 → BBSE-hard 0.697 → naive-q̂ 0.704 → argmax-hist 0.705 → RLLS 0.707 → oracle 0.724 — and the end-to-end estimator swap (both stages): RLLS 0.718 > BBSE-detect+RLLS-repair 0.709 > BBSE-both 0.697.

**IMPORTANT framing — CORRECTED (earlier drafts said "flat is non-deployable"; that is wrong).** You cannot grab arbitrary labeled flows from the wild, BUT you *can* collect ground truth per application in proportion to the estimated composition: take flows the model predicts as application *c*, in count ∝ the BBSE-estimated distribution, and label those. This deployable variant (`flat∝BBSE-pred`) scores **0.727 — matching uniform-random flat**. So there is **no non-deployable ceiling**; the story is pure **cost-efficiency**: **MEDIC (0.718) matches the strong *deployable* broad-relabeling baseline (0.727) within 0.009 macro-F1 at ~1/10th the labels** (K per flagged application vs ~900 flows/week across all applications). Caveat that IS real: uniform *per-flow random* sampling from the wild is not runnable — but the deployable ∝-composition form is, so frame it as label-*cost*, not deployability. **Figure change:** plot `flat∝BBSE-pred` as the strong, label-expensive reference (solid); MEDIC and its variants as the low-cost deployable curves; the message is the cost–quality tradeoff. The cost-quality curve (job #91) draws this directly. `flat_bbse_repair.json`.

### §5.3 A Second Task and a Second Backbone
Keep and sharpen: WF (Tor) + ArcFace confirm **uniform ≥ BBSE-detector-targeted > every OSR-targeted variant** on both backbones, and softmax-OSR (MSP/entropy) collapses on ArcFace because cosine-softmax flattens entropy. Cite `fig_wf_osr_maintenance.png`.

**IMPORTANT WF caveat — scope the RLLS refinement honestly.** On WF the *core* detect+repair generalizes strongly (far-day avg deployed 0.555 → MEDIC 0.68 → retrain-oracle 0.840; MEDIC closes **~45% of the deployed→retrain gap**, vs ~62% on CESNET), but the RLLS detection + RLLS prior-correction upgrade is a **no-op vs the plain BBSE-detect+LR "old MEDIC"** (0.679 vs 0.683 far-day; the oracle prior itself only buys +0.001 on WF). Reason: WF has 102 applications and low current-day label-shift, so the targeted head's prior is already ~right. So the paper's general claim is **detect+repair** (works CESNET-TLS + QUIC + Allot + WF); the **label-prior correction (RLLS) is a high-shift / many-application regime enhancement** (large on CESNET-TLS 180-class, negligible on WF). Do NOT present RLLS-prior as a universal win; present it as the mechanism that closes the gap to uniform *in the high-label-shift regime*. Cite `wf_medic_fullrlls.json`, `wf_prior_sweep.md`.

## §6 Conclusion
Update the bottom line: the maintenance recipe is **discrete detection + label-prior-corrected repair**, and naive uniform relabeling is hard to beat *because* it implicitly solves current-week label shift — which our method now matches cheaply once the prior is corrected (RLLS). Drop any implication that the method beats uniform on raw macro-F1; the win is equal quality at far lower labeling cost, plus interpretable per-application monitoring.

## §7 Estimator choice — MEDIC uses RLLS throughout; BBSE & others are compared alternatives
**DECISION: MEDIC uses RLLS for BOTH detection and repair** — it's the best end-to-end at realistic shift (RLLS-both 0.718 > BBSE-detect+RLLS-repair 0.709 > BBSE-both 0.697 > uncorrected 0.670) and the simplest (one estimator, one pipeline). Present BBSE, EM/MLLS, naive-q̂, argmax-hist, and oracle as the **estimator ablation** we compare against, not as parts of the method.

Estimator-ablation table (repair prior, detection held fixed): uncorrected 0.670 → BBSE-hard 0.697 → EM 0.698 → naive-q̂ 0.704 → argmax-hist 0.705 → **RLLS 0.707** → oracle 0.724. End-to-end (both stages): **RLLS 0.718** vs BBSE-detect variant 0.709 vs BBSE-both 0.697.

**Footnote / limitation (keep honest):** BBSE estimates the *absolute* current-week composition ~3× more accurately (TV 0.076 vs RLLS 0.247), which makes BBSE-*detection* more robust to *extreme* benign volume spikes (0.825 vs RLLS 0.816 AUROC at 1000×). We judge 100×+ benign spikes unrealistic for application volumes, so MEDIC uses RLLS; **operators expecting viral-scale volume swings should prefer BBSE detection** — that's the one regime where the estimator choice flips. RLLS's *higher clean detection AUROC* (0.935 vs 0.903) is the label-shift mirage (over-sensitivity), not a real detection gain.

The deeper technical picture (for the ablation discussion — each estimator has a different sweet spot):

| stage | best estimator | why | numbers |
|---|---|---|---|
| **Detection** (flag degraded apps) | BBSE ≈ RLLS at realistic shift; **BBSE for extreme-spike robustness** | needs robustness to *benign* volume shift (the "label-shift mirage") | full-RLLS 0.718 ≥ heterogeneous 0.709 end-to-end; BBSE degrades least at 100×–1000× benign spikes |
| **Repair prior** (logit adjustment on the refit head) | **RLLS** (regularized) | needs *low-variance* current-week prior; RLLS shrinks toward no-shift → less noise | RLLS 0.707 vs BBSE-hard 0.697 (worst); naive/argmax 0.704–0.705; oracle 0.724 |
| **Allocation** (∝-distribution, only for the flat *baseline*) | **BBSE** | needs the *accurate absolute* composition | BBSE TV 0.085 / cos 0.984 vs RLLS TV 0.247 / cos 0.874 → flat∝BBSE-pred 0.727 ≥ flat∝RLLS-pred |

**Detection mechanism (why BBSE):** BBSE estimates the current-week composition ~3× more accurately than RLLS (TV 0.076 vs 0.247), and *that* accuracy is what makes it the robust monitor — the BBSE-corrected residual subtracts the benign application mix, so it does not false-alarm on volume swings (0.825 vs RLLS 0.816 AUROC at 1000× benign spike). RLLS's *higher clean AUROC* (0.935 vs 0.903) is the **label-shift mirage**: its shrunk estimate is over-sensitive to any shift, inflating clean sensitivity while collapsing under benign spikes. So BBSE's better label-dist estimate → robustness, not raw sensitivity.

So: **MEDIC uses RLLS everywhere** (best end-to-end at realistic shift, simplest); the per-stage strengths above are the *ablation-discussion* nuance, not the method. BBSE would be the more robust monitor *only* under extreme benign volume spikes (its composition accuracy → benign-shift robustness) — the honest limitation footnote. The repair prior benefits from RLLS's regularization; BBSE's prior error is diffuse noise, not a degradation-aligned bias (oversampling degraded classes hurts). Bottom line for the ablation: RLLS is best at realistic shift for every stage of *our* pipeline; the estimator-specific sweet spots (BBSE for absolute composition/extreme-spike robustness) are what we compare against and cite as the reason RLLS isn't a free lunch in every regime.

## §8 Why Repairs Are Evaluated Jointly
Reinforce with new poaching evidence: targeting leaves more off-diagonal confusion than uniform (0.206 vs 0.152), with concrete culprit app-pairs — exactly what per-class metrics miss and joint evaluation catches. No change to the claim; add the number.

## §9 The Choice of K
Add the coverage/prior decomposition: a few labels for the un-flagged/stable set (~3 per application) recover ~67% of the uniform gap. The budget crossover (targeting wins at K=1–2, uniform at K=10) was established for the **old** MEDIC; it is being **re-run with the full-RLLS MEDIC and extended to K up to 1000** (jobs #88/#91, cost-quality curve) — the crossover point may shift (stronger RLLS targeting could win at higher K). ⚠️ DO NOT finalize the K-section numbers until that lands; the "cheap coverage of the stable set" lever stays. **[NEEDS EXP — main thread: harvest #88/#91 before writing §9.]**

## §10 eset-edtd Case Study / Asynchronous Jumps
No change needed; jump-and-stay and asynchrony are corroborated by the windowed-bank result (forgetting hurts → jumps persist). Optionally cite the per-application temporal-cluster evidence.

## §11 A Documented Global Change (week-10 control)
No change to the control's logic. Consider adding, in experimental setup or an appendix, the **backbone finding**: the 600-d latent is the *published* value and well-chosen (drift robustness rises with latent width; 32-d is worst on both in-dist and drift), so the absolute-accuracy gap vs the source paper is the **input-normalization recipe** (we omit upstream clipping + padding-mask), not the latent size — a clip+mask retrain is quantifying this.

---
## Ablation / experiment log — where each result is stored (for the paper + repro)
Every ablation below is logged under `results/critics/` (JSON) with a named generator in `scripts/analysis/`; cite the JSON, regenerate figs from the script.

| ablation / study | result artifact | generator |
|---|---|---|
| Label-prior correction (oracle/BBSE) on MEDIC + flat | `labelprior_repair.json` | `labelprior_repair.py` |
| Prior estimator sweep (BBSE-hard/soft, RLLS, EM/MLLS, naive-q̂, argmax-hist) | `medic_prior_estimators.json` | `medic_prior_estimators.py` |
| BBSE prior-error localization + oversample-degraded (negative) | `bbse_prior_error.json` | `bbse_prior_error.py` |
| Per-week prior quality (TV/L1/cosine, % oracle recovered) | `medic_prior_quality.json` | `medic_prior_quality.py` |
| No-prior control (uniform-per-app "flat") | `flat_perapp_repair_full.json` | `flat_perapp_repair.py` |
| Coverage/poaching decomposition (H5–H8) | `flat_decomposition.json` | `flat_decomposition.py` |
| Jump-and-stay: windowed / accumulate / quarterly | `jumpstay_repair.json` | `jumpstay_repair.py` |
| Oracle detection/repair ceilings (R1/R2/R3) | `oracle_ceiling_dar.json` | `oracle_ceiling_dar.py` |
| Latent-dim sweep {32…600} | `latent_dim_search.md/json` | `latent_dim_*` |
| Backbone architecture audit + bug hunt | `backbone_arch_audit.md` | (audit) |
| Normalization clip+mask retrain | `normfix_eval.md` *(running)* | `train_per_week_cesnet.py --multimodal` (clip+mask stats) |
| WF (Tor) OSR maintenance, CE + ArcFace | `wf_osr_maintenance_{ce,arcface}.json` | `wf_osr_maintenance.py` |
| OSR detector benchmark (13 methods × 2 backbones) | `osr_bench_{logit,feat}.json` | `osr_extra_{logit,feat}.py` |
| Estimator-variant detection robustness + contamination (BBSE/RLLS/EM/naive) | `figs/isolation_w16/estimator_variants_{metrics,contamination}.json` | `isolation_estimator_variants.py` |
| **Full-RLLS pipeline** (RLLS detect + RLLS repair = MEDIC, 0.718) | `rlls_full_medic.json` | `rlls_full_medic.py` |
| **Repair-head bake-off** (LR+RLLS vs Maha/NCM/SimpleShot) | `repair_head_bakeoff.json/.md` | `repair_head_bakeoff.py` |
| **Deployable-flat** (∝BBSE-pred 0.727 / ∝RLLS-pred / perapp) | `flat_bbse_repair.json` | `flat_bbse_repair.py` |
| **Cost-quality curve** (flat∝BBSE/RLLS-pred vs MEDIC across budgets) | `flat_rlls_budget_compare.json` *(running #91)* | `flat_rlls_budget_compare.py` |
| **Cold-vs-warm head** (n_iter sweep) | `warm_head_medic.json` *(running/confirm)* | `warm_head_medic.py` |
| **ADWIN adaptive windowing** (wash vs accumulate) | log only (JSON-write bug, numbers in slurm log) | `adwin_repair.py` |
| **WF full-RLLS MEDIC + prior sweep** | `wf_medic_fullrlls.json`, `wf_prior_sweep.json` | `wf_medic_fullrlls.py`, `wf_prior_sweep.py` |
| **CESNET maintenance W16+W1 + cost table + K→1000** | *(running #88)* | (subagent scripts) |

**Figures:** `fig_medic_prior_compare.png`, `fig_medic_prior_quality.png`, `fig_wf_osr_maintenance.png`, the prior-ladder maintenance figure, and the **cost-quality curve** (`fig_cost_quality_curve.png`, job #91: flat∝BBSE-pred / flat∝RLLS-pred / MEDIC-RLLS vs labels/week).

**Action items for the paper (from this pass):** (1) DONE — §7 now framed as RLLS-everywhere + estimator ablation; (2) add the full-RLLS MEDIC (detection + repair, 0.718) to §4/§5 as the method; (3) plot uniform/flat as a **solid, label-expensive deployable reference** (NOT dashed/non-deployable — that framing was retracted); the point is cost, not deployability; (4) reconcile the §2 inventory against `SUMMARIES.md` so every compared method is cited; (5) fold the backbone/latent/normalization finding into setup/appendix.

---

## Related work to add — continuous retraining / active-learning maintenance

The paper currently cites the *adaptation-without-labels* side (TTA/UDA/continual: TENT, CoTTA, AdaBN, iCaRL, EWC, LwF; online label shift bai2022/baby2023; ETC drift malekghaini2022/chen2025/mfwdd2024) but **not** the *retrain-with-few-labels / active-learning maintenance* side — which is exactly where our flat-vs-targeted, label-prior (RLLS), and accumulate-vs-forget results land. Reviewers will expect these. PDFs not yet in `paper/litrature/`; suggested `\bibitem` keys in backticks.

**A. Concept-drift adaptation & retraining (the framing our thesis sits in)**
- Gama, Žliobaitė, Bifet, Pechenizkiy, Bouchachia, "A Survey on Concept Drift Adaptation," *ACM Computing Surveys* 46(4), 2014 — canonical retrain-vs-incremental-vs-windowing reference; frames our accumulate-vs-forget bank sweep. `gama2014conceptdrift`
- Lu, Liu, Dong, Gu, Gama, Zhang, "Learning under Concept Drift: A Review," *IEEE TKDE* 31(12), 2019. `lu2019conceptdrift`
- Bifet & Gavaldà, "Learning from Time-Changing Data with Adaptive Windowing (ADWIN)," *SDM 2007* — principled version of our forget-window sweep. `bifet2007adwin`

**B. Production-ML maintenance / model staleness (motivation)**
- Sculley et al., "Hidden Technical Debt in Machine Learning Systems," *NeurIPS 2015* — maintenance-burden/staleness argument; pairs with our labeling-cost angle. `sculley2015debt`

**C. Active learning for NTC — closest prior art to flat-vs-targeted (most important to engage)**
- Pešek, Soukup, Čejka, "Active Learning Framework to Automate Network Traffic Classification," arXiv:2211.08399, 2022 — AL loop that labels a small budget of flows and retrains; **by authors of the CESNET-TLS dataset we use**, so it is the closest prior art. `pesek2022alntc` — **CITATION FIX: earlier draft mis-attributed this arXiv id to "Jorgensen, Shahraki, et al. 2023"; that is wrong.** Now added to main.tex Related Work (Label-efficient updates family) + bibliography.
- Shahraki, Abbasi, Taherkordi, Jurcut, "Active Learning for Network Traffic Classification: A Technical Study," *IEEE TCCN* 8(1), 2022 (arXiv:2106.06933) — AL query-strategy survey; our "uniform random beats targeted AL under broad drift" is a citable counterpoint. `shahraki2022alntc`
- Settles, "Active Learning Literature Survey," Univ. Wisconsin TR-1648, 2009 — grounds the random-vs-informative budget-crossover. `settles2009active`

**Placement:** A+B → related-work "maintaining deployed models under drift" paragraph; C → the maintenance/labeling-budget section, engaged directly (esp. jorgensen2023 + shahraki2022 as the AL baselines our flat-vs-targeted + RLLS result contrasts). Pull PDFs into `paper/litrature/` if full `SUMMARIES.md` entries are wanted.

---

## Maintenance curve figure — ready to include

Copied into `paper/figs/fig_medic_prior_maintenance.png` (matches the `\includegraphics{...}` convention used for `fig_maintenance_p2.png`). It plots the MEDIC prior-correction ladder (detection held fixed) — per-week all-180 macro-F1 for uncorrected MEDIC → BBSE prior → naive-q̂ → argmax-hist → **RLLS** → oracle prior (ceiling) → flat (deployable ∝-BBSE reference, label-expensive). FQ (weeks 41–52): uncorrected 0.665, BBSE 0.697, naive-q̂ 0.704, argmax-hist 0.705, **RLLS 0.707**, oracle 0.724, flat 0.729. NOTE: this figure holds detection fixed, so the RLLS arm reads 0.707; the *canonical* full-RLLS MEDIC (RLLS detection too) is 0.718 — use that as the headline number, and this figure as the repair-prior ablation.

Ready-to-paste LaTeX (drop into the maintenance/label-prior section; `flat` should read as a non-deployable dashed reference per the framing note above):

```latex
\begin{figure}[t]
  \centering
  \includegraphics[width=\linewidth]{fig_medic_prior_maintenance.png}
  \caption{\textbf{Correcting MEDIC's current-week label prior.} All-180 macro-$F_1$
  per week for the targeted MEDIC head with different current-week label-prior
  estimators, same detection and same labeling budget. A regularized estimator
  (RLLS) recovers $70\%$ of the oracle-prior gain and lands within $0.022$ of the
  (label-expensive) uniform-relabeling reference, whereas the confusion-inversion
  BBSE-hard estimator recovers only ${\sim}50\%$. Final-quarter macro-$F_1$:
  uncorrected $0.665$, BBSE $0.697$, RLLS $0.707$, oracle $0.724$, flat $0.729$.}
  \label{fig:medic_prior_maintenance}
\end{figure}
```

(Left the actual `\includegraphics` insertion into `main.tex` to you, per the standing convention that you place figures; the asset + snippet are ready.)
