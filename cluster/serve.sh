# Sourced by job scripts: start vLLM on this node's loopback, wait until it answers,
# and stop it when the job exits. Requires cluster/env.sh to be sourced first.
: "${RB_MODEL_REVISION:?Set RB_MODEL_REVISION in cluster/env.sh (printed by setup_data.sh)}"
mkdir -p "$RB_LOGS"
log="${RB_SERVE_LOG:-$RB_LOGS/vllm-${SLURM_JOB_ID:-local}-${SLURM_ARRAY_TASK_ID:-0}.log}"
rb_vllm serve "$RB_MODEL" --revision "$RB_MODEL_REVISION" --served-model-name "$RB_MODEL" \
    --host 127.0.0.1 --port "$RB_PORT" --seed 42 --max-model-len "$RB_MAX_LEN" \
    --gpu-memory-utilization "$RB_GPU_MEM" ${RB_QUANT:+--quantization "$RB_QUANT"} \
    --disable-log-requests > "$log" 2>&1 &
RB_SERVER_PID=$!
# Stop the server when the job ends (run by notify.sh's exit handler).
RB_ON_EXIT_HOOK='kill $RB_SERVER_PID 2>/dev/null; wait $RB_SERVER_PID 2>/dev/null'
for _ in $(seq 1 180); do
    if curl --noproxy "*" -fsS "http://127.0.0.1:$RB_PORT/v1/models" > /dev/null 2>&1; then
        echo "vLLM ready on port $RB_PORT"; break
    fi
    if ! kill -0 $RB_SERVER_PID 2>/dev/null; then
        echo "vLLM exited early. Last lines of $log:" >&2
        tail -n 25 "$log" >&2; exit 3
    fi
    sleep 5
done
curl --noproxy "*" -fsS "http://127.0.0.1:$RB_PORT/v1/models" > /dev/null || {
    echo "vLLM never became ready. Last lines of $log:" >&2; tail -n 25 "$log" >&2; exit 3; }
