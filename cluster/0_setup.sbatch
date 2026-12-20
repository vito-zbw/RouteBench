#!/bin/bash
# Stage 0: one-time setup, run as a CPU job because scratch is mounted only on cluster
# nodes. Creates the environments, fetches and patches HippoRAG v1, prepares the
# datasets and downloads the weights, all under RB_ROOT. Needs internet on the node.
# RB_SETUP picks the parts: any of nvidia, amd, data (default "nvidia data").
#SBATCH --job-name=rb-setup
#SBATCH --partition=cpunodes
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=rb-setup-%j.out
set -euo pipefail
source "${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/.." && pwd -P)}/cluster/env.sh"
export RB_STAGE=setup
source "$RB_REPO/cluster/notify.sh"
mkdir -p "$RB_ROOT" "$RB_LOGS" "$RB_RESULTS"
echo "setup on $(hostname) into $RB_ROOT"
curl -fsS -o /dev/null https://pypi.org/simple/ || { echo "No internet on this node; ask which partition can download" >&2; exit 2; }
for part in ${RB_SETUP:-nvidia data}; do
    echo "== $part"
    bash "$RB_REPO/cluster/setup_$part.sh"
done
ls -la "$RB_ROOT"
