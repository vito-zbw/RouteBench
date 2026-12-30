# Sourced at the top of every job: settings, GPU family checks, model server.
set -euo pipefail
source "${RB_REPO:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)}}/cluster/env.sh"
source "$RB_REPO/cluster/notify.sh"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
rb_pin_hf_refs
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}
echo "job ${SLURM_JOB_ID:-local} on $(hostname), GPU family $RB_GPU, model $RB_MODEL@$RB_MODEL_REVISION"
echo "study $RB_STUDY, run $RB_RUN_ID, answer tokens ${RB_ANSWER_TOKENS:-256}; prepared $RB_PREPARED; extraction $RB_EXTRACT"
if [ "${RB_NEEDS_GPU:-1}" = 1 ]; then
    if [ "$RB_GPU" = amd ]; then rocm-smi || true; else nvidia-smi || true; fi
fi
if [ "${RB_NEEDS_GPU:-1}" = 1 ] && [ -n "${SLURM_JOB_ID:-}" ] && [ "$RB_GPU" = nvidia ] && command -v nvidia-smi >/dev/null 2>&1; then
    gpu_name=$(nvidia-smi --query-gpu=name --format=csv,noheader -i 0)
    gpu_mib=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits -i 0)
    if [ -n "$RB_GPU_NAME" ] && [[ "$gpu_name" != *"$RB_GPU_NAME"* ]]; then
        echo "This job got a $gpu_name, not a $RB_GPU_NAME. Ask SLURM for that GPU type" >&2
        echo "(see cluster/README.md, 'Picking the GPU'), or set RB_GPU_NAME= to allow any." >&2
        exit 4
    fi
    if [ "$gpu_mib" -lt $((RB_MIN_GPU_GB * 1024 - 1024)) ]; then
        echo "This job got a $gpu_name with $((gpu_mib / 1024)) GB; the model needs ${RB_MIN_GPU_GB} GB." >&2
        exit 4
    fi
fi
