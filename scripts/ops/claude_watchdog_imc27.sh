#!/bin/bash
# claude_watchdog_imc27.sh -- resume THE IMC27 Claude session if it died (usage limit, crash).
#
# Based on claude_watchdog_anatomy.sh. Resumes only when docs/STATUS.md says
# "status: RUNNING" AND its last_heartbeat is at least 6 hours old (the live session refreshes it
# on every turn and every 5-hourly wake-up, so a live session always blocks this). Any other
# status (WAITING_FOR_APPROVAL, DONE, missing) -> exit, so it never moves past an approval point.
# It resumes only the session_id recorded in the state file (--resume, never --continue).
#
# Installed in crontab on c-001 (login node):
#   30 */5 * * * /home/anatbr/students/noamshakedc/da4etc/scripts/ops/claude_watchdog_imc27.sh
#
# Dry run (never starts claude, logs what it would do):
#   DRY_RUN=1 FORCE_STATUS=WAITING_FOR_APPROVAL scripts/ops/claude_watchdog_imc27.sh
set -u

REPO=/home/anatbr/students/noamshakedc/da4etc
STATE=$REPO/docs/STATUS.md
LOGDIR=$REPO/logs
LOG=$LOGDIR/claude_watchdog_imc27.log
LOCK=$LOGDIR/.claude_watchdog_imc27.lock            # own lock, separate from the other watchdogs
CLAUDE_BIN=/a/home/cc/students/cs/noamshakedc/.local/bin/claude
PY=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python
MAX_AGE_SEC=$((6 * 3600))
DRY_RUN=${DRY_RUN:-0}
FORCE_STATUS=${FORCE_STATUS:-}

# cron has a bare environment: point claude at the user's config dir, and put
# claude + slurm (sbatch/squeue/sacct live in /usr/local/bin) on PATH.
export CLAUDE_CONFIG_DIR=/home/anatbr/students/noamshakedc/env/claude/config
export PATH=/a/home/cc/students/cs/noamshakedc/.local/bin:/usr/local/bin:/usr/bin:/bin

mkdir -p "$LOGDIR"
TAG=""
[ "$DRY_RUN" = "1" ] && TAG=" [dry-run]"
log() { echo "[$(date -u '+%Y-%m-%dT%H:%M:%SZ')]$TAG $*" >> "$LOG"; }
field() { grep -m1 -E "^$1:" "$STATE" | sed -E "s/^$1:[[:space:]]*//"; }

# 0) single-instance lock first (own file): two IMC27 watchdog runs never overlap.
exec 9>"$LOCK"
if ! flock -n 9; then
    log "imc27 watchdog lock held -> exit"; exit 0
fi

# 1) state gate: only RUNNING may resume.
if [ ! -f "$STATE" ]; then
    log "state file missing -> exit"; exit 0
fi
STATUS=$(field status | awk '{print $1}')
if [ -n "$FORCE_STATUS" ]; then
    log "status forced to $FORCE_STATUS (file says ${STATUS:-<none>})"
    STATUS=$FORCE_STATUS
fi
if [ "$STATUS" != "RUNNING" ]; then
    log "status=${STATUS:-<none>} -> exit (only RUNNING resumes)"; exit 0
fi

# 2) heartbeat gate: never run next to a live session.
SESSION_ID=$(field session_id | awk '{print $1}')
HEARTBEAT=$(field last_heartbeat | awk '{print $1}')
if [ -z "$SESSION_ID" ] || [ -z "$HEARTBEAT" ]; then
    log "session_id or last_heartbeat missing in state file -> exit"; exit 0
fi
HB_EPOCH=$(date -d "$HEARTBEAT" +%s 2>/dev/null)
if [ -z "$HB_EPOCH" ]; then
    log "cannot parse last_heartbeat '$HEARTBEAT' -> exit"; exit 0
fi
AGE=$(( $(date +%s) - HB_EPOCH ))
if [ "$AGE" -lt "$MAX_AGE_SEC" ]; then
    log "heartbeat age ${AGE}s < ${MAX_AGE_SEC}s (session alive) -> exit"; exit 0
fi

# 3) resume this session only. acceptEdits auto-approves file edits; the allowlist adds the
#    read tools, the ml2 python (absolute path), and sbatch/squeue/sacct. With
#    --permission-prompts none anything else is auto-denied. Never bypassPermissions.
cd "$REPO" || { log "cannot cd to $REPO -> exit"; exit 1; }
log "status=RUNNING, heartbeat age ${AGE}s -> resuming session $SESSION_ID"
if [ "$DRY_RUN" = "1" ]; then
    log "dry run: would run claude -p ... --resume $SESSION_ID; not started"; exit 0
fi
CLAUDE_CODE_RESUME_INTERRUPTED_TURN=1 timeout 270m "$CLAUDE_BIN" \
    -p "Resume the IMC27 task. Read docs/STATUS.md and docs/IMC27_TASK.md, then continue from the next action under the same rules." \
    --resume "$SESSION_ID" \
    --permission-mode acceptEdits \
    --permission-prompts none \
    --allowedTools "Read" "Glob" "Grep" "Edit" "Write" \
        "Bash($PY *)" "Bash(sbatch *)" "Bash(squeue *)" "Bash(sacct *)" \
    --append-system-prompt "Unattended watchdog run. First update last_heartbeat (UTC) in docs/STATUS.md. Run commands from the repo root without cd, and call python by its absolute path ($PY) so the permission allowlist matches. Any denied tool call: do not retry; record it as a dated line in the Log of docs/STATUS.md. Never set status past WAITING_FOR_APPROVAL on your own, and stop at any WAITING_FOR_APPROVAL point. Do not edit paper/ or existing results (add new files only), do not commit or push, never delete anything. Check squeue/sacct before any sbatch; do not resubmit running jobs or jobs whose outputs exist; submit, record job IDs in the state file, and end the turn." \
    >> "$LOG" 2>&1
RC=$?
log "claude exited rc=$RC"
