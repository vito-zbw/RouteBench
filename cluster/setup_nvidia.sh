#!/bin/bash
# One-time setup for NVIDIA (RTX 4090) nodes. Run through cluster/0_setup.sbatch (scratch is node-only).
# Creates two environments so vLLM's own PyTorch pin never fights the pipeline's.
set -euo pipefail
source "$(dirname "$0")/env.sh"
PY=${RB_PYTHON:-python3.11}   # e.g. after `module load python/3.11` on your cluster
mkdir -p "$RB_ENVS"

"$PY" -m venv "$RB_ENVS/serve-nvidia"
"$RB_ENVS/serve-nvidia/bin/pip" install --upgrade pip
"$RB_ENVS/serve-nvidia/bin/pip" install "vllm${RB_VLLM_VERSION:+==$RB_VLLM_VERSION}"

"$PY" -m venv "$RB_ENVS/pipeline-nvidia"
"$RB_ENVS/pipeline-nvidia/bin/pip" install --upgrade pip
"$RB_ENVS/pipeline-nvidia/bin/pip" install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
"$RB_ENVS/pipeline-nvidia/bin/pip" install -r "$RB_REPO/cluster/requirements-pipeline.txt"
"$RB_ENVS/pipeline-nvidia/bin/pip" install --no-deps -e "$RB_REPO"

for env in serve-nvidia pipeline-nvidia; do
    "$RB_ENVS/$env/bin/pip" freeze > "$RB_ENVS/$env.freeze.txt"
done
echo "NVIDIA environments ready under $RB_ENVS"
