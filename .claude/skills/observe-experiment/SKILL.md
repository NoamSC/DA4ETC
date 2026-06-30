---
name: observe-experiment
description: Watch a long-running da4etc job (SLURM batch job, background command, or a spawned subagent) to completion, then verify its output artifact actually exists and matches the expected schema before trusting it. Use whenever the user says "watch the job", "is it done yet", "check on the run", "did the subagent finish", "monitor 62xxxx", "wait for the repair/inference to land", or after submitting anything long — and ALWAYS before quoting a number from a job's output as if it were real.
---

# observe-experiment

Long jobs in this repo run detached (SLURM, `run_in_background` bash, or a spawned subagent). This skill is the disciplined way to (1) wait for completion without burning turns or context, and (2) confirm the result is real before reporting it. Observation is not optional: a job can finish "successfully" and still leave a truncated, missing, or schema-wrong artifact (a mid-`savez` crash leaves a 0-byte `.npz`; a TIMEOUT leaves a partial `metrics.json`).

## Hard rules (learned the hard way)

- **Never chain `sleep`s to poll.** Foreground `sleep` is blocked, and chained short sleeps are rejected. Wait with a single backgrounded until-loop, or the `Monitor` tool with an until-condition.
- **A backgrounded command's output goes to its task output file, NOT inline.** After `run_in_background: true`, read the returned output-file path — do not expect stdout in the tool result, and do not re-run the command because "it printed nothing."
- **Do NOT `Read`/`cat` a subagent's JSONL transcript file** (the `tasks/<id>.output` for an Agent) — it overflows context. The subagent's final message is its deliverable; trust that text, but independently verify the artifact it claims to have written.
- **The harness re-invokes you when harness-tracked background work finishes** (a `run_in_background` bash command, a spawned Agent). You do NOT need to poll those — you'll get a `<task-notification>`. Only poll things the harness can't see: **SLURM jobs**.

## Waiting

### SLURM job (the harness can't track these — poll with a backgrounded watcher)
```bash
# run_in_background: true  — fires a task-notification when the job leaves the queue
JID=625613; F=results/repair/.../metrics.json
while squeue -j $JID -h 2>/dev/null | grep -q .; do sleep 30; done
sleep 5
if [ -s "$F" ]; then echo "DONE: $F ($(wc -c <$F) bytes)"; else
  echo "JOB GONE but artifact missing/empty — inspect:"; sacct -j $JID --format=JobID,State,ExitCode,Elapsed -n | head
  ls -la $(dirname $F); tail -30 logs/$(ls -t logs | head -1)
fi
```
Pick the sleep cadence by how long the job runs: 30s for minutes-long jobs, longer for hours. `sacct` State to watch for: `TIMEOUT`, `CANCELLED`, `OUT_OF_MEMORY`, `FAILED` (afterok dependents then show `DependencyNeverSatisfied`).

### Background bash command you started
Don't poll — you'll be notified. When notified, `Read` the task output-file path it gave you.

### Spawned subagent
Don't poll — you'll get a `<task-notification>` with the agent's final message. Then run the verification below on whatever artifact it reported writing.

## Verifying the artifact (do this before quoting any number)

1. **Exists and non-empty:** `[ -s "$F" ]`. A 0-byte or missing file means the job died mid-write — treat the run as failed, not done.
2. **Schema check** — load it and assert the keys the downstream consumer needs. Common da4etc artifacts:
   - **Repair metrics** (`results/repair/*/metrics.json`): top-level `year_mean`, `repaired_class_history`; and `repaired_class_history[<name>][i]` has `after_ncm_recall.mean`, `after_ncm_f1.mean`, `before_recall`, `is_false_alarm`. Sanity: `year_mean.delta_stable_*_joint >= 0` (else cumulative poaching — suspect).
   - **Isolation panel** (`figs/isolation*/isolation_scores_cache.npz`): keys `week_nums, R_corr, S_mfwdd, F1_true, Ntrue, f1_ref`; `week_nums` covers the expected weeks (no silently-dropped weeks).
   - **Inference dir** (`results/inference*/.../WEEK-2022-NN.npz`): expected week count present; keys `true_labels, pred_labels, softmax` (+ `embeddings, embedding_indices` ONLY for vanilla / single-model runs — the DANN *diagonal* dirs have softmax only).
3. **Coverage check:** count the weeks/shards actually produced vs expected (forward weeks = weeks > source week). Report any missing weeks rather than averaging over a silent gap.
4. **Cross-check one number** against an independent expectation when possible (e.g., a frozen-source forward accuracy should land near the published benchmark; a "before" repair F1 should match the panel).

Quick verifier:
```bash
PY=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python
$PY - <<'EOF'
import json,sys
d=json.load(open("results/repair/.../metrics.json"))
need=["year_mean","repaired_class_history"]
miss=[k for k in need if k not in d]; assert not miss, f"missing {miss}"
e=next(iter(d["repaired_class_history"].values()))[0]
assert {"after_ncm_recall","after_ncm_f1","before_recall","is_false_alarm"} <= set(e), e.keys()
ym=d["year_mean"]; print("fwd weeks:",len(d["forward_weeks"]),
      "| global d:",round(ym["delta_global_ncm_joint"],3),
      "| stable d:",round(ym["delta_stable_ncm_joint"],3),"(>=0 ok)")
EOF
```

## Reporting back

State plainly: **done / failed / partial**. If partial or schema-wrong, say so with the evidence (missing weeks, exit code, log tail) — never report a number from an unverified or partial artifact as if it were final. If a watcher is still running, say it's running and that a notification will arrive; do not spin.
