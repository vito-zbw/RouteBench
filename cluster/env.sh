# Shared settings for every cluster script. Edit this file once, then `source cluster/env.sh`.
# Everything heavy lives under $RB_ROOT (scratch space), never inside the git checkout.

# Big files (environments, model weights, datasets, graphs, results) all live under
# RB_ROOT. Point it at your own folder on the GPU cluster's scratch space, e.g.
#   export RB_ROOT=/scratch/scratch-space/expires-2027-Jan-31/<you>/routebench
# Pick an expiry date after the report deadline. Scratch is mounted only on the
# cluster nodes (not the login node), so every script that touches it runs as a
# SLURM job. Small results are copied back to RB_RESULTS in home by the jobs.
: "${RB_ROOT:?Set RB_ROOT to a directory on scratch space (not your home folder)}"
case "$RB_ROOT" in "$HOME"|"$HOME"/*) echo "RB_ROOT is inside \$HOME, which has a disk quota; use scratch" >&2; return 1 2>/dev/null || exit 1 ;; esac
export RB_ROOT
export RB_RESULTS="${RB_RESULTS:-$HOME/routebench-results}"   # small; survives scratch expiry
export RB_LOGS="$RB_ROOT/logs"
export RB_REPO="${RB_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")/.." && pwd -P)}"
export RB_UPSTREAM="$RB_ROOT/HippoRAG-v1"           # pristine pinned v1 checkout (git)
export RB_PATCHED="$RB_ROOT/HippoRAG-v1-patched"   # copy with the CPU + device patches applied
export RB_ENVS="$RB_ROOT/envs"
export HF_HOME="$RB_ROOT/hf-cache"
# Keep every tool cache off the home folder too (pip, Apptainer, vLLM, Triton, torch).
export XDG_CACHE_HOME="$RB_ROOT/cache"
export PIP_CACHE_DIR="$RB_ROOT/cache/pip"
export APPTAINER_CACHEDIR="$RB_ROOT/cache/apptainer"
export VLLM_CACHE_ROOT="$RB_ROOT/cache/vllm"
export TRITON_CACHE_DIR="$RB_ROOT/cache/triton"
export TORCH_HOME="$RB_ROOT/cache/torch"

# Which GPU family the job runs on: nvidia (RTX 4090, CUDA) or amd (MI350X, ROCm/HIP).
# Run every timed stage of one study on ONE family, or the latency numbers are not comparable.
export RB_GPU="${RB_GPU:-nvidia}"

# Dataset and study names. DATASET is one of musique, 2wikimultihopqa, hotpotqa.
export RB_DATASET="${RB_DATASET:-musique}"
export RB_STUDY="${RB_STUDY:-${RB_DATASET}-full-01}"
export RB_PARENTS="${RB_PARENTS:-}"                 # empty = all parents; e.g. 25 for a smoke run
export RB_PREPARED="$RB_ROOT/prepared/$RB_DATASET${RB_PARENTS:+-p$RB_PARENTS}"
export RB_EXTRACT="$RB_ROOT/runs/$RB_STUDY/extraction"
export RB_MATRIX="$RB_ROOT/runs/$RB_STUDY/matrix"
export RB_NAME=study                                 # corpus name inside HippoRAG file names

# Model served by vLLM for every LLM role (extraction, query NER, bridge, answers).
export RB_MODEL="${RB_MODEL:-Qwen/Qwen2.5-7B-Instruct}"
export RB_MODEL_REVISION="${RB_MODEL_REVISION:-}"    # set to the commit printed by setup_data.sh
export RB_TAG="${RB_TAG:-qwen2.5-7b-instruct}"       # short tag used in HippoRAG file names
export RB_PORT="${RB_PORT:-8000}"
export RB_MAX_LEN="${RB_MAX_LEN:-8192}"
export RB_GPU_MEM="${RB_GPU_MEM:-0.80}"              # leave room for Contriever on the same GPU

# Containers / environments (see setup_nvidia.sh and setup_amd.sh).
export RB_ROCM_IMAGE="${RB_ROCM_IMAGE:-$RB_ROOT/images/vllm-rocm.sif}"

rb_python() {  # pipeline interpreter for the current GPU family
    if [ "$RB_GPU" = amd ]; then
        apptainer exec --rocm --bind "$RB_ROOT","$RB_REPO" "$RB_ROCM_IMAGE" \
            "$RB_ENVS/pipeline-amd/bin/python" "$@"
    else
        "$RB_ENVS/pipeline-nvidia/bin/python" "$@"
    fi
}

rb_vllm() {  # vLLM CLI for the current GPU family
    if [ "$RB_GPU" = amd ]; then
        apptainer exec --rocm --bind "$RB_ROOT" "$RB_ROCM_IMAGE" vllm "$@"
    else
        "$RB_ENVS/serve-nvidia/bin/vllm" "$@"
    fi
}

rb_backend_args() {
    echo --backend vllm --model "$RB_MODEL" --model-revision "$RB_MODEL_REVISION" --port "$RB_PORT"
}
