#!/bin/bash
# Run the whole study on one local NVIDIA GPU (Linux or WSL2), no SLURM needed.
# Uses the same stage scripts as the cluster, one after another, and stops at the
# first stage that fails. Every stage resumes, so rerunning this picks up where it
# stopped. Phone notifications work the same as on the cluster.
#
#   local/run.sh            setup (first time only), extract, graph, matrix
#   local/run.sh extract    one stage: setup | extract | graph | matrix
#
# Defaults for a 16 GB card such as an RTX 4080 Super: vLLM stores the 7B model's
# weights in FP8 (about 8 GB instead of 15 GB), which makes this its own study,
# separate from 16-bit cluster runs. Override any RB_* setting by exporting it first.
set -euo pipefail
repo="$(cd "$(dirname "$0")/.." && pwd -P)"
export RB_REPO="$repo"
export RB_QUANT="${RB_QUANT-fp8}"
export RB_DATASET="${RB_DATASET:-musique}"
rb_llm_suffix=$([ "${RB_LLM:-qwen2.5-7b}" = qwen2.5-7b ] || echo "-$RB_LLM")
export RB_STUDY="${RB_STUDY:-${RB_DATASET}${RB_PARENTS:+-p$RB_PARENTS}-local$rb_llm_suffix${RB_QUANT:+-$RB_QUANT}}"
export RB_GPU_MEM="${RB_GPU_MEM:-0.80}"
export RB_SETUP_DATASETS="${RB_SETUP_DATASETS:-$RB_DATASET}"
source "$repo/cluster/env.sh"

stage_setup() {
    if [ -x "$RB_ENVS/pipeline-nvidia/bin/python" ] && [ -x "$RB_ENVS/serve-nvidia/bin/vllm" ] \
        && [ -d "$RB_PREPARED" ] && [ -n "$RB_MODEL_REVISION" ]; then
        echo "setup already done (environments and $RB_PREPARED exist)"; return
    fi
    RB_SETUP="${RB_SETUP:-nvidia data}" RB_DATASETS="$RB_SETUP_DATASETS" \
        bash "$repo/cluster/0_setup.sbatch"
}
stage_extract() { bash "$repo/cluster/1_extract.sbatch"; }
stage_graph()   { bash "$repo/cluster/2_graph.sbatch"; }
stage_matrix()  { bash "$repo/cluster/3_matrix.sbatch"; }

command -v nvidia-smi >/dev/null && nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
echo "study $RB_STUDY, workspace $RB_ROOT, model $RB_MODEL${RB_QUANT:+ ($RB_QUANT)}"
stages=("${@:-setup extract graph matrix}")
for stage in ${stages[*]}; do
    echo "== $stage"
    "stage_$stage"
done
