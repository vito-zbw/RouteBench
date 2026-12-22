#!/bin/bash
# Stage 2: retry any passage still missing (normally none), check every passage is
# extracted, then build the HippoRAG v1 graph. Finalize stops the job if one is missing.
#SBATCH --job-name=rb-graph
#SBATCH --partition=gpunodes
#SBATCH --gres=gpu:rtx_4090:1   # the 7B model needs a 24 GB GPU; RTX 4090 nodes have 32 CPUs, ~117 GB RAM
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=06:00:00
#SBATCH --output=rb-graph-%j.out
export RB_STAGE=graph
source "${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/.." && pwd -P)}/cluster/common.sbatch.sh"
source "$RB_REPO/cluster/serve.sh"
rb_python "$RB_REPO/scripts/extract.py" --prepared "$RB_PREPARED" --upstream "$RB_UPSTREAM" \
    --output "$RB_EXTRACT" --name "$RB_NAME" --tag "$RB_TAG" --repair $(rb_backend_args) || true
rb_python "$RB_REPO/scripts/extract.py" --prepared "$RB_PREPARED" --upstream "$RB_UPSTREAM" \
    --output "$RB_EXTRACT" --name "$RB_NAME" --tag "$RB_TAG" --finalize
kill $RB_SERVER_PID 2>/dev/null || true   # the graph build needs no LLM
if [ "$RB_GPU" = amd ]; then
    PYTHON_CMD="apptainer exec --rocm --bind $RB_ROOT,$RB_REPO $RB_ROCM_IMAGE $RB_ENVS/pipeline-amd/bin/python"
else
    PYTHON_CMD="$RB_ENVS/pipeline-nvidia/bin/python"
fi
# build_graph.sh takes one interpreter path; wrap the container call for AMD.
printf '#!/bin/sh\nexec %s "$@"\n' "$PYTHON_CMD" > "$RB_EXTRACT/python.sh"
chmod +x "$RB_EXTRACT/python.sh"
sh "$RB_REPO/scripts/build_graph.sh" "$RB_EXTRACT" "$RB_PATCHED/src" "$RB_EXTRACT/python.sh" \
    "$RB_NAME" "$RB_TAG"
