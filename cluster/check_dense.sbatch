#!/bin/bash
# Retrieval-only check on a CPU node: dense recall with raw inner product (as the
# matrix runs it) against cosine similarity (as HippoRAG v1's dense baseline does).
# No LLM; the answer is printed at the end of rb-check-dense-<job>.out.
#SBATCH --job-name=rb-check-dense
#SBATCH --partition=cpunodes
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=2:00:00
#SBATCH --output=rb-check-dense-%j.out
export RB_STAGE=check-dense RB_NEEDS_GPU=0
source "${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/.." && pwd -P)}/cluster/common.sbatch.sh"
rb_python "$RB_REPO/scripts/check_dense_norm.py" --prepared "$RB_PREPARED"
