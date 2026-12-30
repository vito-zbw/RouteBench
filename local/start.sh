#!/bin/bash
# Start a local run in the background, detached, so it outlives the shell that
# started it. Output goes to local-<name>.log in the repo; local/status.sh reports.
#   local/start.sh quick    first 30 questions of the 25-parent cohort; skips sweep and router
#   local/start.sh smoke    all 89 questions of the 25-parent cohort, with sweep and router
#   local/start.sh full     full run
set -euo pipefail
repo="$(cd "$(dirname "$0")/.." && pwd -P)"
name="${1:?usage: local/start.sh quick|smoke|full}"
case "$name" in
    quick) export RB_PARENTS=25 RB_LIMIT=30 ;;
    smoke) export RB_PARENTS=25; unset RB_LIMIT ;;
    full)  unset RB_PARENTS RB_LIMIT ;;
    *) echo "usage: local/start.sh quick|smoke|full" >&2; exit 2 ;;
esac
log="$repo/local-$name.log"; state="$repo/local-$name.state"
if [ -f "$state" ]; then
    read -r what pid _ < "$state"
    if [ "$what" = running ] && [ "$pid" -gt 0 ] 2>/dev/null && kill -0 "$pid" 2>/dev/null; then
        echo "a $name run is already going (pid $pid)"; exit 1
    fi
fi
echo "== $(date) local/start.sh $name" >> "$log"
# setsid puts the run in its own session, so restarting or closing Claude Code (or
# the terminal) does not stop it along with the shell that started it.
nohup setsid bash -c '"$1/local/run.sh" >> "$2" 2>&1; echo "finished $? $(date +%s)" > "$3"' \
    _ "$repo" "$log" "$state" < /dev/null > /dev/null 2>&1 &
echo "running $! $(date +%s)" > "$state"
echo "started $name run (pid $!); log: local-$name.log; check with local/status.sh $name"
