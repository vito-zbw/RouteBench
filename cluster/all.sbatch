#!/bin/bash
# All three GPU stages in one job: extract, graph, matrix, one after another on one
# RTX 4090. One wait in the queue instead of three, at the cost of a single GPU for
# extraction (no shards). Each stage resumes, so after a timeout or a fix, resubmit
# this same job with the same exports; finished stages are skipped quickly.
# Stages to run: RB_STAGES (default "extract graph matrix").
#SBATCH --job-name=rb-all
#SBATCH --partition=gpunodes
#SBATCH --gres=gpu:rtx_4090:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=48:00:00
#SBATCH --output=rb-all-%j.out
set -euo pipefail
repo="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/.." && pwd -P)}"
for stage in ${RB_STAGES:-extract graph matrix}; do
    case "$stage" in
        extract) script=1_extract ;; graph) script=2_graph ;; matrix) script=3_matrix ;;
        *) echo "unknown stage $stage" >&2; exit 2 ;;
    esac
    echo "== $stage ($(date))"
    bash "$repo/cluster/$script.sbatch"
done
