#!/bin/bash
# Report on a run started with local/start.sh: running or finished (with exit code),
# then the last lines of its log.   local/status.sh quick|smoke|full [lines]
repo="$(cd "$(dirname "$0")/.." && pwd -P)"
name="${1:?usage: local/status.sh quick|smoke|full [lines]}"
state="$repo/local-$name.state"; log="$repo/local-$name.log"
if [ ! -f "$state" ]; then echo "no $name run started"; exit 0; fi
read -r what value since < "$state"
if [ "$what" = running ]; then
    # No pid check: a sandboxed shell may not see the run's process.
    idle=$(( ($(date +%s) - $(stat -c %Y "$log")) / 60 ))
    echo "running for $(( ($(date +%s) - since) / 60 )) min; log last written $idle min ago"
    echo "(if that keeps growing for an hour or more, the run may have died, e.g. after a reboot)"
else
    echo "finished with exit code $value"
fi
echo "== last ${2:-40} lines of local-$name.log"
tail -n "${2:-40}" "$log"
