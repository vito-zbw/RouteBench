#!/bin/bash
# Start a local run in the background, detached, so it outlives the shell that
# started it. Output goes to local-<name>.log in the repo; local/status.sh reports.
#   local/start.sh smoke    25-question smoke run (RB_PARENTS=25 RB_LIMIT=30)
#   local/start.sh full     full run
set -euo pipefail
repo="$(cd "$(dirname "$0")/.." && pwd -P)"
name="${1:?usage: local/start.sh smoke|full}"
case "$name" in
    smoke) export RB_PARENTS=25 RB_LIMIT=30 ;;
    full)  unset RB_PARENTS RB_LIMIT ;;
    *) echo "usage: local/start.sh smoke|full" >&2; exit 2 ;;
esac
log="$repo/local-$name.log"; state="$repo/local-$name.state"
if [ -f "$state" ] && kill -0 "$(cut -d' ' -f2 "$state")" 2>/dev/null; then
    echo "a $name run is already going (pid $(cut -d' ' -f2 "$state"))"; exit 1
fi
echo "== $(date) local/start.sh $name" >> "$log"
nohup bash -c '"$1/local/run.sh" >> "$2" 2>&1; echo "finished $? $(date +%s)" > "$3"' \
    _ "$repo" "$log" "$state" < /dev/null > /dev/null 2>&1 &
echo "running $! $(date +%s)" > "$state"
echo "started $name run (pid $!); log: local-$name.log; check with local/status.sh $name"
