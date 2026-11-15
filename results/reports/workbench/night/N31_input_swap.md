# N31: input swap on CESNET-TLS-Year22 "same clients and servers" steps (N10 item a5)

## What ran
- Script `scripts/anatomy/p27_tls_input_swap.py` (new; p18's swap design ported to TLS; model loading, input rebuild and
  normalization reused from `a6_june22_inputs.py`). Numbered p27 because another night task already uses p26 and `p26_cache/`.
- Extract: job 1207094 (cpu-killable, 1.5 min) -> cache `results/anatomy/p27_cache/W19..W49.npz` (evaluation rows of the 25 apps + controls).
- Analyze: job 1207141 (killable GPU, 4 min; an earlier run, 1207108, was cancelled to add the server and client blocks) ->
  `results/anatomy/paper/p27_tls_input_swap.json`. Total under 0.2 GPU-h.
- Model and rows: static week-16 model (`exps/cesnet_mm_repro_w16_nw2`). Predictions rebuilt from test.parquet match the stored
  `results/inference/cesnet_mm_repro_w16_vanilla` predictions on 100% of rows. Rows are the paper's 10% evaluation sample.
- Apps: all 25 apps in the A2 class "same client and endpoint", CESNET-TLS-Year22 without the 22 June steps (= A2x). Windows (3 weeks
  before and after the step) and dev / confirm halves are p17's. bitdefender-gravityzone drops out because the full donor input
  restores only 0.03 of recall (< 0.05), so n = 24 (dev 13, confirm 11).
- Matching: each post-step flow gets a pre-step donor flow of the same app with the same SNI and JA3 (95% of recipients on average),
  else the same SNI (4%), else any flow of the app (1%). 3 donor draws, averaged. 41,939 recipients in total (capped at 4,000 per app).
- Groups: server packet sizes (in server order), client packet sizes, direction pattern (order), inter-packet times, flow statistics,
  packet histograms. Blocks: server side (sizes + BYTES_REV / PACKETS_REV + server size histogram), client side, sizes + statistics.
  Necessity check: the full donor input with the recipient's own group kept. Inject: pre-step flows given one group from post-step flows.
- Controls:
  - no-change halves: one half of the pre flows takes inputs from the other half;
  - last pre week <- first two pre weeks;
  - post <- post;
  - 75 runs on 33 non-degraded apps (3 per step app, same weeks).

## Findings
1. **Server packet sizes are necessary and sufficient for the loss in 21 of 24 apps (dev 12/13, confirm 9/11).**
   - Necessary: giving post-step flows every pre-step input except the server sizes restores 8% of the recall gap (pooled, CI −5 to 23%;
     dev 8%, confirm 7%). The same check without the server-side block restores −3%.
   - Sufficient: giving pre-step flows the post-step server sizes reproduces 91% of the loss (pooled, CI 75–103%; dev 89%, confirm 93%).
   - Leaving out any other group still restores 79–98% of the gap: client sizes 92%, IPT 98%, flow statistics 81%, histograms 79%.
     So none of these groups is needed for the loss.
2. **One group swapped alone: only server sizes restore recall.** Pooled share of the gap (24 apps):

   | group | pooled [95% CI] | dev / confirm | apps >= 0.5 |
   |---|---|---|---|
   | server sizes | 0.59 [0.44, 0.73] | 0.55 / 0.63 | 14 |
   | client sizes | 0.00 | 0.00 / 0.00 | 0 |
   | order (directions) | −0.04 | −0.05 / −0.03 | 1 |
   | IPT | −0.02 | −0.02 / −0.03 | 0 |
   | flow statistics | −0.02 | −0.04 / 0.00 | 0 |
   | histograms | −0.03 | −0.05 / −0.02 | 0 |
   | server side (sizes + counts + histogram) | 0.57 | 0.56 / 0.58 | 14 |
   | sizes + statistics (all but order and timing) | 0.74 [0.62, 0.84] | 0.75 / 0.72 | 17 |

   - Server sizes are the largest single group in 23 of 24 apps. The exception is xbox-live, where order restores 1.07.
   - The six apps that moved to a new /24 inside the same ASN (p17 "prefix") show the same pattern: server sizes restore 0.60.
     The change of prefix comes with a server-size change.
   - Per-app loss weighted by lost F1: 0.58.
3. **The controls show that swapping never restores recall by itself. It costs recall, so 0.59 is a lower bound.**
   - Pre halves, no change by construction: the full input changes recall by +0.01 loss units; server sizes alone by −0.20.
   - Post <- post: server sizes −0.09 loss units.
   - Non-degraded apps: server sizes −0.09 recall, all inputs +0.005.
   - So putting one flow's server sizes into another flow's sequence breaks coherence. This explains why sufficiency in the
     forward direction (0.59) is lower than in the inject direction (0.91), and why sizes + statistics (0.74) beats sizes alone.
4. **The exceptions are docker-registry, eset-edf and xbox-live.**
   - docker-registry (a case study in Sec. 5): server sizes restore 0.73, but the input without them still restores 0.80, and
     injecting them reproduces only 0.13. So docker's post-step flows differ in more than server sizes: order 0.17, flow statistics 0.22.
   - eset-edf: same pattern (restore 0.94, necessity 0.81, inject 0.19).
   - xbox-live: the packet order carries the loss.
   - The docker case text should not say the server sizes alone cause the loss. "the server's first packets changed" is still supported.
5. **Side finding: in 15 of 25 apps the last pre-step week of the A2 window has already started to drop.**
   - Example: adobe-notifications recall by week is 0.99, 0.98, 0.49, then 0.06. The step falls inside week 21.
   - The A2 step week marks the first full post week. The temporal pre-null was therefore kept only for the 10 valid apps.
     There, swaps restore nothing (all inputs −0.01 loss units).

## Verdict
**Confirms** the reviewer item a5. For most steps in the "same clients and servers" class, the server's packet sizes account for
the loss. Two caveats:
- They are sufficient alone (forward swap >= 0.5) in 14 of 24 apps. Necessity together with inject holds in 21 of 24.
- docker-registry, a paper case, is one of the three exceptions.

This replicates the CESNET-QUICEXT-25 result (A3c) on a second dataset, across many providers.

## Proposed paper text (Sec. 5, after N11's sentence on server sizes; author decides)
> Swapping inputs between matched flows shows that this change carries the loss. We pair each flow after the step with a flow from
> before it that has the same application, hostname and client fingerprint, and exchange one input at a time through the static model.
> In 21 of 24 applications, the server's packet sizes alone reproduce the loss in flows from before the step. Restoring every other input to flows after
> the step does not bring the application back.\footnote{Pooled over the applications on CESNET-TLS-Year22, the server's packet
> sizes reproduce 91\% of the recall loss, and all other inputs together restore 8\%; alone, client packet sizes, packet order,
> inter-packet times, flow statistics and histograms each restore none. The same exchange between unchanged flows does not
> raise recall. Details in Appendix~X.}

The footnote's numbers could move to a small appendix table: the table in finding 2 plus the necessity and inject rows.
In the docker-registry case, write "the server's first packets changed size, along with the packet order" rather than
implying that server sizes alone explain the loss.

## NUMBERS block (for the orchestrator)
```
A2s. Input swap, TLS same-clients-and-servers steps (2026-11-15; N31, reviewer a5; design = p18 / A3c ported to TLS).
Script scripts/anatomy/p27_tls_input_swap.py (extract job 1207094 -> results/anatomy/p27_cache; analyze job 1207141) ->
results/anatomy/paper/p27_tls_input_swap.json. Static week-16 model, paper eval rows (rebuilt preds = stored 100%). Apps = A2x
class (25, w/o 22 Jun), p17 windows + halves; 24 with full-donor gap >= 0.05 (bitdefender-gravityzone out), dev 13 / confirm 11.
Donor = pre flow, same app + SNI + JA3 (95%), else SNI (4%), else app (1%); 3 draws; 41,939 post recipients.
Share of gap = (R_swap - R_post) / (R_alldonor - R_post); pooled = sum over apps.
- Forward swap, single group (pooled [CI]; dev / confirm; apps >= 0.5): server sizes 0.59 [0.44, 0.73]; 0.55 / 0.63; 14/24.
  Client sizes 0.00, order -0.04, IPT -0.02, flow stats -0.02, histograms -0.03 (each 0 apps >= 0.5, except order 1).
  Server sizes are the largest single group in 23/24 (xbox-live: order).
  Server-side block 0.57. Sizes + stats 0.74 [0.62, 0.84], 17/24. dF1-weighted server share 0.58. New-/24 apps (6): 0.60.
- Necessity: all donor inputs except server sizes restore 0.08 [-0.05, 0.23] (dev 0.08, confirm 0.07); except the server block -0.03.
  Except client sizes 0.92, IPT 0.98, flow stats 0.81, histograms 0.79.
- Inject (pre flows get post server sizes): 0.91 of the loss [0.75, 1.03] (dev 0.89, confirm 0.93).
- Necessary (< 0.5) and inject (>= 0.5) both hold in 21/24 (dev 12/13, confirm 9/11).
  Exceptions: docker-registry (restore 0.73, necessity 0.80, inject 0.13), eset-edf (0.94 / 0.81 / 0.19), xbox-live (order).
- Controls (swaps cost recall, never restore):
  - pre halves: all inputs +0.01, server sizes -0.20 loss units;
  - post <- post: server sizes -0.09 loss units;
  - 75 runs on 33 non-degraded apps: server sizes -0.09, all inputs +0.005 recall.
- 15/25 apps' last A2 pre week has already started to drop (step inside that week).
```
