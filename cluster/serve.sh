# Sourced by job scripts: start vLLM on this node's loopback, wait until it answers,
# and stop it when the job exits. Requires cluster/env.sh to be sourced first.
: "${RB_MODEL_REVISION:?Set RB_MODEL_REVISION in cluster/env.sh (printed by setup_data.sh)}"
mkdir -p "$RB_LOGS"
log="${RB_SERVE_LOG:-$RB_LOGS/vllm-${SLURM_JOB_ID:-local}-${SLURM_ARRAY_TASK_ID:-0}.log}"

rb_port_answers() { curl --noproxy "*" -fsS -m 5 "http://127.0.0.1:$1/v1/models" > /dev/null 2>&1; }

# Never talk to a server this job didn't start: another one on the port may have
# other settings (an earlier run's leftover, or another job on a shared node).
if rb_port_answers "$RB_PORT" || { command -v fuser >/dev/null && fuser "$RB_PORT/tcp" >/dev/null 2>&1; }; then
    if [ -n "${SLURM_JOB_ID:-}" ]; then
        old="$RB_PORT"
        RB_PORT=$(rb_python -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])')
        export RB_PORT
        echo "port $old is in use on this node; using port $RB_PORT"
    else
        echo "Something is already listening on port $RB_PORT, probably a vLLM server left" >&2
        echo "over from an earlier run, still holding GPU memory. Stop it, then rerun." >&2
        command -v fuser >/dev/null && echo "Process ids on the port: $(fuser "$RB_PORT/tcp" 2>/dev/null)" >&2
        exit 3
    fi
fi

if [ "$RB_GPU" = amd ]; then
    vllm_cmd=(apptainer exec --rocm --bind "$RB_ROOT" "$RB_ROCM_IMAGE" vllm)
else
    vllm_cmd=("$RB_ENVS/serve-nvidia/bin/vllm")
fi
# setsid gives the server its own process group, so stopping it also stops vLLM's
# engine process and nothing is left holding the GPU after the job.
setsid "${vllm_cmd[@]}" serve "$RB_MODEL" --revision "$RB_MODEL_REVISION" --served-model-name "$RB_MODEL" \
    --host 127.0.0.1 --port "$RB_PORT" --seed 42 --max-model-len "$RB_MAX_LEN" \
    --gpu-memory-utilization "$RB_GPU_MEM" ${RB_QUANT:+--quantization "$RB_QUANT"} \
    --disable-log-requests > "$log" 2>&1 &
RB_SERVER_PID=$!

rb_stop_server() {  # stop the server and every process it started; safe to call twice
    [ -n "${RB_SERVER_PID:-}" ] || return 0
    local pid="$RB_SERVER_PID"; RB_SERVER_PID=
    kill -TERM -- "-$pid" 2>/dev/null || kill -TERM "$pid" 2>/dev/null || true
    for _ in $(seq 1 60); do   # up to a minute to shut down cleanly
        ps -eo pgid=,stat= | awk -v g="$pid" '$1 == g && $2 !~ /^Z/ { found = 1 } END { exit !found }' || break
        sleep 1
    done
    kill -KILL -- "-$pid" 2>/dev/null || true
    wait "$pid" 2>/dev/null || true
    echo "vLLM stopped"
}
# Stop the server when the job ends (run by notify.sh's exit handler).
RB_ON_EXIT_HOOK='rb_stop_server'

for _ in $(seq 1 180); do
    if ! kill -0 $RB_SERVER_PID 2>/dev/null; then
        echo "vLLM exited early. Last lines of $log:" >&2
        tail -n 25 "$log" >&2; exit 3
    fi
    if rb_port_answers "$RB_PORT"; then
        echo "vLLM ready on port $RB_PORT"; break
    fi
    sleep 5
done
rb_port_answers "$RB_PORT" && kill -0 $RB_SERVER_PID 2>/dev/null || {
    echo "vLLM never became ready. Last lines of $log:" >&2; tail -n 25 "$log" >&2; exit 3; }
