#!/bin/bash
# Router only: train, freeze and test the routers again from a finished matrix's
# scores, without the LLM. Writes to a new folder, so earlier router output stays.
#   RB_ROUTER_NAME   output folder name under the matrix (default router-v2)
#SBATCH --job-name=rb-router
#SBATCH --partition=cpunodes
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=2:00:00
#SBATCH --output=rb-router-%j.out
export RB_STAGE=router RB_NEEDS_GPU=0   # CPU job: no GPU checks
source "${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/.." && pwd -P)}/cluster/common.sbatch.sh"
name="${RB_ROUTER_NAME:-router-v2}"
# Copy the matrix's other results home first, in case the matrix job stopped before it did.
bash "$RB_REPO/cluster/collect.sh"
rb_python "$RB_REPO/scripts/train_router.py" --prepared "$RB_PREPARED" \
    --scores "$RB_MATRIX/scores.json" --output "$RB_MATRIX/$name"
out="$RB_RESULTS/$RB_RUN_ID"; mkdir -p "$out"
cp "$RB_MATRIX/$name/results.json" "$out/$name-results.json"
cp "$RB_MATRIX/$name/policy.json" "$out/$name-policy.json"
# Redo the workload analysis so it includes this router's per-question choices.
rb_python "$RB_REPO/scripts/workload_report.py" --results "$out" --router "$name-results.json"
echo "results in $out/$name-results.json and $out/workload/"
