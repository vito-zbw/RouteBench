# Sourced by every job script: push a phone notification through ntfy.sh when a
# stage starts, finishes or fails (titles stay ASCII; the Tags header adds the emoji). Subscribe to the topic in the ntfy app to receive them.
# ntfy.sh topics are public to anyone who knows the name, so messages carry only the
# stage, study, outcome and next step, never results or paths.
# Set RB_NTFY_TOPIC= (empty) to turn notifications off.
RB_NTFY_TOPIC="${RB_NTFY_TOPIC-sbhat_routebench}"
RB_STAGE="${RB_STAGE:-job}"
RB_STARTED=$(date +%s)
RB_ON_EXIT_HOOK="${RB_ON_EXIT_HOOK:-}"

rb_notify() {  # rb_notify TITLE MESSAGE [TAGS] [PRIORITY]
    [ -n "$RB_NTFY_TOPIC" ] || return 0
    curl -fsS -m 10 -o /dev/null -H "Title: $1" -H "Tags: ${3:-information_source}" \
        -H "Priority: ${4:-default}" -d "$2" "https://ntfy.sh/$RB_NTFY_TOPIC" 2>/dev/null || true
}

rb_next_step() {  # what to do after this stage succeeds
    case "$RB_STAGE" in
        setup)   echo "Next: queue 1_extract (or the queued chain will start)." ;;
        extract) echo "Next: 2_graph starts when every shard is done (if chained); otherwise submit it." ;;
        graph)   echo "Next: 3_matrix starts automatically if chained; otherwise submit it." ;;
        matrix)  echo "Next: results are in results/$RB_RUN_ID/. Send them to Claude to check." ;;
        router)  echo "Next: the new router results are in results/$RB_RUN_ID/. Send them to Claude." ;;
        *)       echo "" ;;
    esac
}

rb_on_exit() {
    local code=$?
    trap - EXIT
    [ -n "$RB_ON_EXIT_HOOK" ] && eval "$RB_ON_EXIT_HOOK" || true
    local mins=$(( ($(date +%s) - RB_STARTED) / 60 ))
    local where="${RB_STUDY:-?} · job ${SLURM_JOB_ID:-local}${SLURM_ARRAY_TASK_ID:+ shard $SLURM_ARRAY_TASK_ID}"
    if [ "$code" -eq 0 ]; then
        rb_notify "$RB_STAGE done ($where)" "Finished in ${mins} min. $(rb_next_step)" white_check_mark
    elif [ "$code" -eq 143 ]; then
        rb_notify "$RB_STAGE stopped ($where)" "Cancelled or hit its time limit after ${mins} min. Resubmit the same job to resume." warning high
    else
        rb_notify "$RB_STAGE failed ($where)" "Exit code $code after ${mins} min. Check rb-$RB_STAGE-${SLURM_ARRAY_JOB_ID:-${SLURM_JOB_ID:-local}}*.out and send it to Claude." x high
    fi
    exit "$code"
}
trap rb_on_exit EXIT
trap 'exit 143' TERM INT
rb_notify "$RB_STAGE started (${RB_STUDY:-?} · job ${SLURM_JOB_ID:-local}${SLURM_ARRAY_TASK_ID:+ shard $SLURM_ARRAY_TASK_ID})" "Running on $(hostname -s)." arrow_forward low
