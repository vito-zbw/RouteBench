#!/bin/bash
# Stage 1: passage extraction, split across GPUs. One array task = one GPU = one shard.
# Each task runs its own vLLM server on its node's loopback. Resumable: resubmit to continue.
#SBATCH --job-name=rb-extract
#SBATCH --array=0-3
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=08:00:00
#SBATCH --output=rb-extract-%A_%a.out
# Add your partition / GPU-type line, e.g. #SBATCH --partition=... or --constraint=...
export RB_STAGE=extract
source "${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/.." && pwd -P)}/cluster/common.sbatch.sh"
source "$RB_REPO/cluster/serve.sh"
rb_python "$RB_REPO/scripts/extract.py" --prepared "$RB_PREPARED" --upstream "$RB_UPSTREAM" \
    --output "$RB_EXTRACT" --name "$RB_NAME" --tag "$RB_TAG" \
    --shard "${SLURM_ARRAY_TASK_ID:-0}" --of "${SLURM_ARRAY_TASK_COUNT:-1}" $(rb_backend_args)
