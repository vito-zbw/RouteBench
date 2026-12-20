#!/bin/bash
# One-time setup for AMD (MI350X) nodes. Run through cluster/0_setup.sbatch with RB_SETUP="amd data".
# MI350X (gfx950) needs ROCm 7 or newer, so the PyTorch and vLLM builds come from AMD's
# ROCm vLLM container instead of pip. Pick a tag whose release notes list MI350X support,
# or use the image your cluster provides (set RB_ROCM_SOURCE).
set -euo pipefail
source "$(dirname "$0")/env.sh"
mkdir -p "$(dirname "$RB_ROCM_IMAGE")" "$RB_ENVS"
if [ ! -f "$RB_ROCM_IMAGE" ]; then
    apptainer pull "$RB_ROCM_IMAGE" "${RB_ROCM_SOURCE:-docker://rocm/vllm:latest}"
fi
run() { apptainer exec --rocm --bind "$RB_ROOT","$RB_REPO" "$RB_ROCM_IMAGE" "$@"; }

# The pipeline venv sees the container's ROCm PyTorch through --system-site-packages.
run python3 -m venv --system-site-packages "$RB_ENVS/pipeline-amd"
grep -v '^transformers\|^tokenizers\|^numpy' "$RB_REPO/cluster/requirements-pipeline.txt" \
    > "$RB_ENVS/requirements-amd.txt"
run "$RB_ENVS/pipeline-amd/bin/pip" install -r "$RB_ENVS/requirements-amd.txt"
run "$RB_ENVS/pipeline-amd/bin/pip" install --no-deps -e "$RB_REPO"
run "$RB_ENVS/pipeline-amd/bin/python" -c \
    "import torch; print('ROCm/HIP', torch.version.hip, 'GPU visible:', torch.cuda.is_available())"
run "$RB_ENVS/pipeline-amd/bin/pip" freeze > "$RB_ENVS/pipeline-amd.freeze.txt"
echo "AMD environment ready. The container's transformers and numpy are used as-is;"
echo "record their versions from pipeline-amd.freeze.txt in the report."
