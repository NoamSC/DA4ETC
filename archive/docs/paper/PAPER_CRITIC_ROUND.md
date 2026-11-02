# Paper critic round — four research critics, fixes, and figures

*2026-07-03. Four independent research-focused critics (thesis/causal, methodology/stats,
baseline fairness, generalization) + a figure-design pass over their outputs. Full
reports: `results/critics/{A_thesis,B_methodology,C_baselines,D_generalization}.md`.
Paper fixes committed: `29e68cf2`, `d13b6d46` (+ `ed3809ba` builder). PDF 16 pp, clean.*

---

## 1. Overall verdict

**The science holds; the overreach was in phrasing, headline provenance, and
accounting.** All four critics independently converged on the same shape: the
discrete-per-class-drift thesis is *quantitatively confirmed* — and three critics
produced **new pro-paper evidence** the paper didn't have — but universal wording
("abrupt", "every class", "only strategy"), in-sample calibration, and optimistic
budget accounting needed honest correction. No finding overturns a core claim.

**New pro-paper evidence produced by the critics (now added to the paper):**
- **Day-level cliff** (D): the flagship eset-edtd jump happens across *one midnight*
  (median reverse-bytes 4919→2811) — refutes "weekly aggregation manufactures steps".
- **Event-locked alignment** (A): DANN's alignment-only gain is **+0.001 before the
  week-10 sensor event vs +0.071 after** (p≈10⁻⁸) — a within-stream causal test that
  global correction pays exactly when a global event exists.
- **Step-vs-ramp decomposition** (A): 77% of degraded classes (80% of lost-F1 mass)
  are genuinely step-like → "predominantly abrupt" is now a *measured* claim.
- **Confound refutations** (A+D): no sampling-tier step at any cliff week; degraded
  classes are *not* disproportionately small (p=0.18); λ=0 missing weeks unbiased.

## 2. Findings and status by critic

### A — Thesis & causal claims (`A_thesis.md`)
| finding | severity | status |
|---|---|---|
| "Abrupt" is 77%, not universal (+wk-50 holiday cluster) | MAJOR | **FIXED** — decomposition sentence in drift anatomy |
| Headline FAR numbers ride the wk-10 boundary | MAJOR | **PARTIAL** — conclusion scoped; **abstract untouched per your standing instruction — your call** (rerun recipe below) |
| DANN "globalness" — add the pre/post-wk10 causal split | MAJOR (pro-paper) | **FIXED** — event-locked sentence added |
| Sampling confound at 27 volume-collapse cliffs | MIN-MAJ | **DEFERRED** — byte-matched stratified check (recipe in report) |
| Head paragraph overreach (pairwise ≠ 180-way) | MINOR | **FIXED** — scoped |
| Holiday contamination of repair tables (13.7%) | MINOR | **DEFERRED** — sensitivity rerun from cache |
| Long-tail confound | — | **REFUTED** (validation passed; cited in paper) |

### B — Methodology & statistics (`B_methodology.md`)
| finding | severity | status |
|---|---|---|
| Monitor τ oracle-calibrated in-sample (bleed 4.9→14% causal) | HIGH | **FIXED** — deployment caveat added to monitor section |
| v5 selected on stream; no committed builder | HIGH | **FIXED** — builder committed; W16-dev/W1-confirm protocol stated (B verified W1 was untouched by mtime) |
| Budget undercounts 2–3× (gray-zone flags) | HIGH | **FIXED** — conservative accounting (143k/319k) in table footnote; contrast accounting-invariant |
| tab:statrigor omits FAR@95 where BBSE loses | MED-HIGH | **FIXED** — honest sentence added |
| Single-seed headliners; λ=0 arithmetic | MED | **DEFERRED** — seed reruns; arithmetic note in report |
| Eval-space mixing (3:1 head-vs-prototype claim) | MED | **PARTIAL** — "comparable budget" phrasing; full same-space rerun deferred |
| whereitmatters uses GT twice + max-clip | MED | **DEFERRED** — flagged-only substitution rerun (cheap, from cache) |
| DELTA_DEG sensitivity | LOW-MED | **DEFERRED** — one sweep from cache |

### C — Baseline fairness (`C_baselines.md`)
| finding | severity | status |
|---|---|---|
| Cost table hides DANN-diagonal W1 0.670 (ties ours) | HIGH | **FIXED** — exception carried in prose + footnote with its true costs (52 transductive GPU retrains; event-locked gain; neutral in clean regime) |
| TENT/CoTTA got zero hyperparameter search | MED | **ACKNOWLEDGED** in report; LR-sensitivity probe was killed by session limit — recipe preserved |
| MFWDD stand-in covers FAR only | MED | **DEFERRED** — input-space variant port |
| Missing label-matched control: fine-tune deployed head on the same paid bank | MED | **DEFERRED — the best remaining experiment** (directly defends the head claim) |
| Credit list | — | protocol parity largely sound (identical samples, fair batch points, DANN bug fixed in its favor, retrains idealised UP) |

### D — Generalization & external validity (`D_generalization.md`)
| finding | severity | status |
|---|---|---|
| Headline monitor/repair economics are single-dataset | HIGH | **DEFERRED** — QUIC viral-injection monitor run from existing npz (recipe); scoping already partly in text |
| "Not specific to a single trace" leans on pipeline-correlated corpora | HIGH | **DEFERRED** — needs Allot metadata / caveat sentence (user decision on anonymity budget) |
| "Vendor-driven" stated as fact | HIGH | **PARTIAL** — softened to "consistent with vendor-side changes" + confound refutations added |
| Day-level check + sampling check (pro-paper) | MED | **FIXED** — both added |
| ECH cuts both ways | MED | **FIXED** — clause added |
| n=1 year / closed-world assumptions | MED | **PARTIAL** — head scoped "on this dataset"; assumptions paragraph deferred |

## 3. Figures generated from the critique (`figs/critics/`)

| file | message | findings |
|---|---|---|
| `fig_drift_anatomy.png` | step-vs-ramp decomposition: 77% step-like, gradual minority, wk-50 cluster — the universal claim becomes a measured one | A#1 |
| `fig_alignment_event_locked.png` | alignment gain per week, pre/post wk-10 (+0.001 vs +0.071) — the causal test | A#3 |
| `fig_honesty_panels.png` | (a) in-sample vs causal threshold calibration (recall holds, FAs triple); (b) label budgets under every accounting, log-scale — contrast survives | B#1, B#3, C#1 |

Generator scripts: `results/critics/figscripts/` (data sources cited inline).

## 4. Deferred experiments — ranked recipes
1. **Label-matched control (C#5):** fine-tune the deployed softmax head (not our
   refit-from-scratch LR) on the same paid bank; compare to +0.086/+0.208. One
   `--decision` variant + 2 full-year runs (cpu-killable, --fast).
2. **QUIC monitor viral run (D#1):** mirror ρ + viral injection on W44→45–47 from
   existing npz — turns QUIC from "not-against" into evidence (or an honest negative).
3. **Abstract FAR provenance (A#2):** rerun the Week-1 monitor stream with weeks 10–15
   excluded from positives; restate abstract numbers if they move. *(Abstract edits
   are yours by standing instruction.)*
4. **whereitmatters de-clip (B#7)** + **holiday sensitivity (A#6)** + **DELTA_DEG
   sweep (B#8):** all from cached panels, ~1 script each.
5. **Byte-matched stratified cliff check (A#4):** the one remaining confound test.
6. **TENT LR-sensitivity probe (C#2):** killed by session limit; slurm recipe in C's report.

## 5. Process notes
- Two session-limit waves killed critic C's appendix probe and the figure-designer
  mid-run; all deliverables were recovered from disk artifacts and the missing figures
  were generated by the orchestrator. Reports and scripts are all committed.
- The paper edits deliberately do **not** touch the abstract (your standing
  instruction); items A#2/D#7 list the abstract sentences a reviewer may press on.
