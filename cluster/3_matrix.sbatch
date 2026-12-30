#!/bin/bash
# Stage 3: the timed paired matrix on ONE GPU (single worker), then the efSearch sweep
# and the router. Resumable: resubmit with the same RB_STUDY to continue where it stopped.
#SBATCH --job-name=rb-matrix
#SBATCH --partition=gpunodes
#SBATCH --gres=gpu:rtx_4090:1   # the 7B model needs a 24 GB GPU; RTX 4090 nodes have 32 CPUs, ~117 GB RAM
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=rb-matrix-%j.out
export RB_STAGE=matrix
source "${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/.." && pwd -P)}/cluster/common.sbatch.sh"
source "$RB_REPO/cluster/serve.sh"
rb_python "$RB_REPO/scripts/run_matrix.py" --upstream "$RB_UPSTREAM" --prepared "$RB_PREPARED" \
    --patched-source "$RB_PATCHED" --graph "$RB_EXTRACT" --output "$RB_MATRIX" \
    --run-id "$RB_RUN_ID" --name "$RB_NAME" --tag "$RB_TAG" ${RB_LIMIT:+--limit $RB_LIMIT} \
    --iterative-query-mode "${RB_ITERATIVE_MODE:-followup}" $(rb_backend_args)
[ -n "${RB_LIMIT:-}" ] && { echo "Smoke run (RB_LIMIT set): skipping sweep and router"; bash "$RB_REPO/cluster/collect.sh"; exit 0; }
rb_stop_server   # the sweep and router need no LLM
rb_python "$RB_REPO/scripts/sweep_dense.py" --prepared "$RB_PREPARED" --matrix "$RB_MATRIX" \
    --run-id "$RB_RUN_ID" --output "$RB_MATRIX/sweep"
rb_python "$RB_REPO/scripts/train_router.py" --prepared "$RB_PREPARED" \
    --scores "$RB_MATRIX/scores.json" --output "$RB_MATRIX/router"
bash "$RB_REPO/cluster/collect.sh"
