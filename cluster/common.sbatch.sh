# Sourced at the top of every job: settings, GPU family checks, model server.
set -euo pipefail
source "${RB_REPO:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)}}/cluster/env.sh"
source "$RB_REPO/cluster/notify.sh"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}
echo "job ${SLURM_JOB_ID:-local} on $(hostname), GPU family $RB_GPU, model $RB_MODEL@$RB_MODEL_REVISION"
if [ "$RB_GPU" = amd ]; then rocm-smi || true; else nvidia-smi || true; fi
