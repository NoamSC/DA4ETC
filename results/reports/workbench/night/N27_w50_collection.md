# N27: is the CESNET-TLS-Year22 week-50 event a collection change, and the TLS numbers without it (night run, 15 Nov)

Follows N22 (p23 scan found W50 after the 12-13 Dec 2022 gap). Decision for the author at the end.

## What ran
- `scripts/anatomy/p25_w50_collection.py` -> `results/anatomy/paper/p25_w50_collection.json` (SLURM 1205573, rerun with part C
  as 1205659, rc 0). All flows (daily parquet, 31 Oct-30 Dec) plus the static week-16 model on the 10% test sample (meta_full,
  the rows behind every TLS case number). Windows as A2: pre W47-49, post W50-52; placebo boundary W44-46 -> W47-49.
- `scripts/anatomy/p25_w50_anatomy.py` -> `results/anatomy/paper/p25_w50_anatomy.json` (SLURM 1205576, rerun with the
  mechanism variant as 1205685, rc 0). p1 `variant()`, p2 `summarize()`, p6 sets, same rng order as p1/p6. **The A9 column
  reproduces p1_side_by_side.json and p6_cojump.json exactly (asserted: stats, cluster CI, shuffled null, co-jump ratio) and
  p2 TLS_wo_22Jun.**
- Global daily volume per ASN: p23 cache (`results/anatomy/cache/p23/tls_<day>.npz`).
- Documentation: hynek2024cesnet (Sci. Data) and the cesnet-datazoo metadata.

## (1) Collection change or real change?

**What the data show (all flows, p23 cache):**
- **This is a two-stage collection event, not a gap followed by one change.**
  - **9-15 Dec: some links drop out.** AS13414 (Twitter), AS36459 (GitHub) and AS39832 (Opera) go to 0 flows. AS16625 (Akamai) falls
    about 90% (117k -> 3-12k/day). These links come back on 16 Dec (Akamai by 19 Dec).
  - **11 Dec ~18 UTC to 14 Dec 10 UTC: full outage.** 12-13 Dec have 0 saved flows (`WEEK-2022-50/2022-12-1{2,3}/stats-*.json`).
  - **From 14 Dec, two changes that persist to year end:**
    - The IPv6 share falls from 0.040-0.047 to 0.003-0.009.
    - AS32934 (Meta) drops to 0.13-0.19x (about 165k -> 20-28k weekday flows).
  - **Histogram export changes on some links.** The exact-match share of eset-edtd goes 0.00 (to 6 Dec) -> 0.09-0.18 (8-14 Dec)
    -> 0.42-0.45 (16 Dec on), the A9 per-flow link proxy. For accuweather it goes 0.67-0.71 -> 0.53-0.62.
- **Documentation:** The datazoo metadata lists 20221212 and 20221213 as missing dates, among 8 in total (28-30 Jan, 12-13 Dec,
  29-31 Dec). hynek2024cesnet mentions only "eight days during which the monitoring infrastructure experienced outages". It
  documents the week-6 peering-link return and the week-10 exporter and infrastructure update. Neither the paper nor Zenodo
  (v1, no changelog) nor the netmon page records a link or exporter change in December. The event is therefore an
  undocumented change around a documented outage.
- **A2 cause rules: no client update and no server move for any of the 7 apps.** In the post window, 96-100% of flows are on
  a DST_ASN, SNI, JA3 and (ASN, SNI) path already seen before. Client source IPs: 85-96% seen (placebo 70-94%). A2 classes: 6
  collateral, accuweather mixed.

**Per app** (model rows; F1 pre -> post; `model.<app>` and `hist_class.<app>` in the json):

| app | F1 | what happens at W50 | verdict |
|---|---|---|---|
| facebook-graph | 0.90 -> 0.78 | own flows 0.06x (Meta link). Recall on unchanged cells (same ASN, SNI, JA3, IPv4) 0.92 -> 0.92; input SMD max 0.13. The same false positives now outnumber fewer true flows. A volume-only counterfactual (pre recall, pre FP rate) gives 0.69 <= observed. | collection (class volume) |
| instagram | 0.80 -> 0.55 | own flows 0.07x. Recall 0.82 -> 0.84 on unchanged cells. FP per other-app row 1.02x. The volume-only counterfactual gives 0.55 = observed (explains 102%). | collection (class volume) |
| whatsapp | 0.71 -> 0.47 | own flows 0.14x. Volume-only counterfactual 0.55 (explains 67%). The rest is recall 0.80 -> 0.66 on unchanged cells, on exact-match flows (0.67-0.71 -> 0.48-0.51), whose share rises 0.42 -> 0.54. | collection (volume + histogram class) |
| seznam-search | 0.86 -> 0.75 | loses its IPv6 half (IPv6 share 0.53 -> 0.00, flows 0.57x). On IPv4 rows only, F1 0.78 -> 0.75 and unchanged-cell recall 0.85 -> 0.84. Per-histogram-class recall is unchanged. The drop is the lost IPv6 flows, which the model recognized better. | collection (composition) |
| opera-autoupdate | 0.64 -> 0.27 | own recall roughly holds (0.62 -> 0.52). False positives come from eset-edtd: 516 -> 1647. eset-edtd flows with now-matching histograms are predicted as opera-autoupdate 69-91% of the time (n 143-954/wk), vs 5-18% for the rest. Those flows go from 0% to 43% of eset-edtd between W48 and W51. | collection (collateral of eset-edtd's histogram-export change) |
| github | 0.83 -> 0.69 | not a clean step. Weekly F1: W49 0.79, W50 0.50, W51 0.84, W52 0.46. The W50 recall dip (0.60) falls in the week its link was down (10-19 flows/day on 9-15 Dec; recall falls in every histogram class) and recovers in W51 (0.98). W52 is gitlab collateral (gitlab -> github FP 188; the unresolved gitlab case, A7). The fit pins W50 as the last admissible changepoint. | collection-timed dip + unrelated collateral; not a W50 step |
| accuweather | 0.93 -> 0.72 | recall falls on unchanged cells (0.97 -> 0.72) in every histogram class (exact 0.97 -> 0.76-0.80, non-exact 0.97 -> 0.60-0.66). It stays down after its main network (AS16625) comes back (W51 0.75, W52 0.64). Input SMD max 0.37 (4th packet size; placebo 0.08). Volume explains 6%. | **not shown to be collection**; coincides with the outage, cause open |

- Surviving-path test: on (ASN, SNI), 99-100% of every app's pre and post flows sit on paths that survive, so the lost link
  is below ASN/SNI resolution. The decisive split is volume versus recall on unchanged cells:
  - Meta apps and seznam-search: recall on surviving paths is flat. The step is in which flows remain (collection).
  - accuweather: recall falls on surviving paths (real change, or a change in what the link carries that we cannot see).
- **Answer.** W50 is a collection change. 6 of the 7 steps have a shown collection mechanism, of three kinds:
  - class-volume loss on the Meta link
  - loss of IPv6 flows
  - collateral from a histogram-export change
  accuweather is the exception.
- **It is a different kind of artifact from 22 June.** At 22 June the model's inputs changed for the same flows. At W50,
  flows on the remaining paths keep their recall, and F1 falls because the mix of flows that remain changes. The A2
  "collateral" label for the Meta apps is a precision loss caused by class-volume change, which Sec. 5 says collateral is
  not. That is a further reason to exclude them.

## (2) TLS numbers with and without the week-50 steps

Paper rule (BIC step with loss >= 0.10, THR 0.15). The A9 column is the current corrected number (reproduced exactly).

Variants:
- **exp:** removes the W50 steps of apps with a W50 volume loss >= 0.10, mirroring A9's exposure gate (5 apps: accuweather,
  facebook-graph, instagram, seznam-search, whatsapp).
  - Weak gate: 80% of all apps pass it (control week 35%), because volume falls everywhere.
  - Its reference window (7-11 Dec) overlaps the 9-15 Dec link loss, so github and opera-autoupdate fail it.
- **all:** removes all 7 (N22).
- **mech:** removes the 6 with a shown mechanism (all but accuweather). **Recommended.**

| number | A9 (current) | w/o W50, mech (6) | w/o W50, all (7) | w/o W50, exp (5) |
|---|---|---|---|---|
| eligible / degraded | 159 / 122 | 153 / 116 | 152 / 115 | 154 / 117 |
| step apps | 68 | 62 | 61 | 63 |
| step share [cluster CI] (app CI) | **56%** [39, 67] ([48, 65]) | **53%** [38, 66] ([45, 62]) | 53% [39, 65] ([43, 63]) | 54% [39, 66] ([45, 63]) |
| lost F1 in steps [cluster CI] | **66%** [50, 77] | **64%** [49, 75] | 64% [48, 75] | 65% [50, 76] |
| shuffled control (p) | 9% (0.001) | 9% (0.001) | 9% (0.001) | 9% (0.001) |
| step share, THR 0.10-0.25 | 50-64% | 48-62% | 48-62% | 48-63% |
| step weeks / largest week | 24 / W34 7 (10%) | 24 / W34 7 (11%) | 23 / W34 7 (11%) | 24 / W34 7 (11%) |
| median transition width (wk) | 1.70 | 1.70 | 1.71 | 1.71 |
| BIC-only step share / lost F1 | 69% / 73% | 67% / 71% | 67% / 71% | 67% / 72% |
| p2 step apps (A2 set) | 68 | 62 | 61 | 63 |
| same client and endpoint | **45%** | **48%** | 48% | 47% |
| collateral | **28%** | **23%** | 24% | 26% |
| client / endpoint / mixed | 6 / 7 / 5% | 6 / 8 / 5% | 6 / 8 / 4% | 6 / 8 / 4% |
| client + endpoint + mixed ("obvious") | **18%** | **19%** | 19% | 18% |
| unexplained / insufficient | 6 / 3% | 7 / 3% | 7 / 3% | 7 / 3% |
| same-ASN co-jump, same week (apps) | **3.18x** p 0.0002 (64) | **2.97x** p 0.0004 (58) | 2.92x p 0.0006 (57) | 3.12x p 0.0010 (59) |
| co-jump, +-1 week | 2.24x p 0.0003 | 1.99x p 0.0013 | 1.98x p 0.0011 | 2.10x p 0.0009 |
| co-jump, unexposed apps | 3.17x (31) | n/a | 2.91x p 0.0032 (29) | n/a |

**Every claim survives.**
- Most degraded apps still step: the lower CI bound stays >= 38%, and the app CI stays above 43%.
- Steps carry most of the lost F1.
- The shuffled control is unchanged.
- Same client and endpoint stays the largest cause, and collateral stays about a quarter.
- Co-jump stays about 3x (p < 0.001). Three Meta apps on AS32934 stepped together at W50 and inflated it slightly.

## Paper sentences that change (if the author removes the W50 steps; mech column)
- **Abstract**, main.tex: "(56--85\% of degraded applications)" -> "(53--85\% ...)".
- **Sec. 4, Table tab:anatomy** (p12_paper_tables.py; regenerate from the new variant):
  - apps tracked 159 -> 153
  - apps losing > 0.15 F1: 122 -> 116
  - lost it in one step: 56% -> 53%
  - lost F1 in steps: 66% -> 64%
  - by chance 9% (unchanged)
  - weeks with a step 24 (unchanged)
  - Caption: "without the steps caused by the measurement artifact" -> "without the steps caused by the two measurement changes".
- **Sec. 4 text:** no number in the prose. The robustness sentence "across a range of cutoffs at least half" becomes 48-62%,
  so "at least half" is **no longer true at THR 0.10** (48%). Reword to "about half or more".
- **Sec. 5:**
  - fig_causes TLS-corrected row: 45/28/18 -> 48/23/19 (p10_report_figs / fig_causes).
  - "About a quarter of the loss" (collateral 23%) still holds.
  - Footnote "$3.18\times$" -> "$2.97\times$".
  - The "Data-Collection Changes" paragraph needs one more sentence (below).
- **NUMBERS:** A9 corrected line and "Abstract v4c" ranges:
  - step "56-83%" -> "53-83%"
  - lost F1 "66-79%" -> "64-79%"
  - obvious "10-18%" -> "10-19%"
  - same clients and servers "45-58%" -> "48-58%"
  - collateral "26-28%" -> "23-26%"
  
  A1p, A1r and N22's A9b also use the A9 set; they are not rerun here.
- **App. A** (measurement appendix): add the paragraph below. N22's appA-scan paragraph says "Seven applications step in that
  week, and we treat them like the steps of the histogram-export artifact". If the mech variant is used, that becomes six.

## Proposed paper text (number-light)
% PARA appA-dec | night N27: new, after appA-scan
A second, undocumented change surrounds a two-day monitoring outage in mid-December 2022. In the days before it, several
peering links stop delivering flows and return after it, and from the outage on, IPv6 flows and most flows to one large
content network no longer appear, while the histograms of some links are exported differently. Unlike the earlier artifact,
the model's inputs do not change on the paths that remain: the applications that step in this week keep their recall on
flows with an unchanged server network, hostname and client fingerprint. Their F1 falls because the flows that remain
change: an application that loses most of its own flows keeps the same false positives, an application that loses its IPv6
flows loses the flows the model recognized best, and one application receives the flows of another whose histograms changed.
We remove these steps as we remove those of the earlier artifact. One application that steps in the same week loses recall
on unchanged paths and stays down after its network returns; we keep it.

% Sec. 5, data-collection paragraph, one added sentence (after "...use only traffic from after it."):
A later change in which links were captured removes flows rather than changing them, and lowers the F1 of the applications
that lose most of their flows; Appendix~\ref{app:measurement} treats its steps like those of the measurement artifact.

## NUMBERS block (proposed, after A9b)
## A9c. The week-50 collection change (N27, 2026-11-15)
Scripts `scripts/anatomy/p25_w50_collection.py` (jobs 1205573/1205659) -> `results/anatomy/paper/p25_w50_collection.json`;
`scripts/anatomy/p25_w50_anatomy.py` (jobs 1205576/1205685) -> `results/anatomy/paper/p25_w50_anatomy.json` (A9 column reproduces
p1/p2/p6 exactly). Static week-16 model, meta_full rows; pre W47-49, post W50-52, placebo W44-46 -> W47-49.
- Event: 9-15 Dec AS13414, AS36459, AS39832 at 0 flows and AS16625 -90%, back 16-19 Dec; outage 11 Dec ~18 UTC - 14 Dec 10 UTC
  (12-13 Dec 0 flows; datazoo missing dates; hynek2024cesnet "eight days ... outages", no link change documented); from 14 Dec
  IPv6 share 0.04 -> 0.004 and AS32934 0.13-0.19x, persistent; eset-edtd exact-match share 0.00 -> 0.43 (7-16 Dec), accuweather
  0.70 -> 0.58.
- 7 W50 step apps: post flows on seen ASN / SNI / JA3 96-100% (no client update or server move). Mechanisms:
  - facebook-graph: own flows 0.06x, unchanged-cell recall 0.92 -> 0.92, volume-only counterfactual 0.69 vs observed 0.78
  - instagram: own flows 0.07x, unchanged-cell recall 0.82 -> 0.84, counterfactual 0.55 = observed
  - whatsapp: own flows 0.14x, volume explains 67%, recall 0.80 -> 0.66 on exact-match flows
  - seznam-search: IPv6 share 0.53 -> 0.00, IPv4-only F1 0.78 -> 0.75
  - opera-autoupdate: eset-edtd FP 516 -> 1647; eset-edtd exact-match flows predicted as opera-autoupdate 69-91%
  - github: W50 one-week dip (outage week, recall 0.60, W51 0.98) plus W52 gitlab collateral
  - accuweather NOT collection-explained: unchanged-cell recall 0.97 -> 0.72 in every histogram class, stays down after AS16625 returns
- TLS w/o 22 June artifact steps AND w/o the 6 mechanism-shown W50 steps (gated, THR 0.15):
  - 62/116 = 53% step [cluster CI 38, 66; app 45, 62]; 64% [49, 75] of lost F1; shuffled 9% (p 0.001); THR 0.10-0.25: 48-62%
  - 24 step weeks; causes 48% same client and endpoint / 23% collateral / 19% client, endpoint or mixed
  - same-ASN co-jump 2.97x (p 0.0004; +-1 wk 1.99x)
  - All 7 removed: 53% [39, 65], 64%, 48/24/19%, 2.92x. Exposure-gated (5): 54%, 65%, 47/26/18%, 3.12x.
- Abstract if used: "53-85%" step.

## Author decision
Treat W50 like 22 June? The evidence says yes for 6 of 7 (mech column). Every claim survives. The headline moves 56 -> 53%
and 66 -> 64%, and "at least half across cutoffs" must soften (48% at THR 0.10). If no: the Meta apps' collateral is a
class-volume effect, which contradicts the Sec. 5 sentence that volume explains little of the collateral loss.
