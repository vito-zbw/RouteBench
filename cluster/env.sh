# Shared settings for every cluster script. Edit this file once, then `source cluster/env.sh`.
# Everything heavy lives under $RB_ROOT (scratch space), never inside the git checkout.

# Big files (environments, model weights, datasets, graphs, results) all live under
# RB_ROOT, which defaults to the `workspace` folder inside this repository:
#   - On the cluster, make `workspace` a symbolic link to your scratch folder, once,
#     from the login node (the link may dangle there; scratch is mounted only on nodes):
#       ln -s /scratch/scratch-space/expires-2027-Jan-31/<you>/routebench workspace
#     Pick an expiry date after the report deadline.
#   - On a local machine, leave `workspace` as a normal folder (or link it to a big disk).
# Every script resolves the link, so no path is hard-coded. Small results are copied
# to RB_RESULTS, which stays in the repository's home folder.
export RB_REPO="${RB_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")/.." && pwd -P)}"
RB_ROOT="$(readlink -m "${RB_ROOT:-$RB_REPO/workspace}")"   # real path, so containers can bind it
# Inside a SLURM job, refuse a workspace that resolves into the quota-limited home folder.
if [ -n "${SLURM_JOB_ID:-}" ] && [ "${RB_ALLOW_HOME:-0}" != 1 ]; then
    case "$RB_ROOT" in "$(readlink -m "$HOME")"|"$(readlink -m "$HOME")"/*)
        echo "RB_ROOT ($RB_ROOT) is in your home folder, which has a disk quota." >&2
        echo "Make $RB_REPO/workspace a link to scratch (see cluster/env.sh)." >&2
        return 1 2>/dev/null || exit 1 ;;
    esac
fi
export RB_ROOT
export RB_RESULTS="${RB_RESULTS:-$RB_REPO/results}"   # small; survives scratch expiry
export RB_LOGS="$RB_ROOT/logs"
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
export UV_CACHE_DIR="$RB_ROOT/cache/uv"
export UV_PYTHON_INSTALL_DIR="$RB_ROOT/python"     # uv's own Python builds
export UV_LINK_MODE=copy

# The pipeline pins Python 3.11 (pyproject.toml; PyTorch 2.5.1 has no newer wheels), so
# setup does not use the cluster's python3. It uses uv, which downloads its own 3.11.
# The cluster's python3 is only used to install uv when uv is not already on PATH.
export RB_PY_VERSION="${RB_PY_VERSION:-3.11}"
rb_uv() {
    if command -v uv >/dev/null 2>&1; then uv "$@"; else "$RB_ENVS/uv/bin/uv" "$@"; fi
}

# Which GPU family the job runs on: nvidia (RTX 4090, CUDA) or amd (MI350X, ROCm/HIP).
# Run every timed stage of one study on ONE family, or the latency numbers are not comparable.
export RB_GPU="${RB_GPU:-nvidia}"

# Dataset and study names. DATASET is one of musique, 2wikimultihopqa, hotpotqa.
export RB_DATASET="${RB_DATASET:-musique}"
# Answer and extraction model, by preset: qwen2.5-7b (default) or llama3.1-8b. Each model
# is its own study (own extraction, graph and matrix); the default study name carries the
# preset for any model but the default. For another model, set RB_MODEL and RB_TAG.
export RB_LLM="${RB_LLM:-qwen2.5-7b}"
case "$RB_LLM" in
    qwen2.5-7b)  rb_llm_model=Qwen/Qwen2.5-7B-Instruct;          rb_llm_tag=qwen2.5-7b-instruct ;;
    llama3.1-8b) rb_llm_model=meta-llama/Llama-3.1-8B-Instruct;  rb_llm_tag=llama3.1-8b-instruct ;;
    *) rb_llm_model=""; rb_llm_tag="" ;;
esac
rb_llm_suffix=$([ "$RB_LLM" = qwen2.5-7b ] || echo "-$RB_LLM")
export RB_STUDY="${RB_STUDY:-${RB_DATASET}-full-01$rb_llm_suffix}"
export RB_PARENTS="${RB_PARENTS:-}"                 # empty = all parents; e.g. 25 for a smoke run
export RB_PREPARED="$RB_ROOT/prepared/$RB_DATASET${RB_PARENTS:+-p$RB_PARENTS}"
export RB_EXTRACT="$RB_ROOT/runs/$RB_STUDY/extraction"
# One matrix run: its questions and answers. A limited run (RB_LIMIT) is a run of its
# own, so a smoke run with fewer questions never blocks the full question list later.
export RB_RUN_ID="${RB_RUN_ID:-$RB_STUDY${RB_LIMIT:+-first$RB_LIMIT}}"
export RB_MATRIX="$RB_ROOT/runs/$RB_STUDY/matrix/$RB_RUN_ID"
export RB_NAME=study                                 # corpus name inside HippoRAG file names

# Model served by vLLM for every LLM role (extraction, query NER, bridge, answers).
export RB_MODEL="${RB_MODEL:-${rb_llm_model:?Unknown RB_LLM $RB_LLM: set RB_MODEL and RB_TAG}}"
# Pinned Hugging Face commits of the two models, as used for the paper. For any other model, setup_data.sh records the commit it
# downloaded in workspace/models/, and every later job reads it from there.
rb_revision_file="$RB_ROOT/models/${RB_MODEL//\//__}.revision"
if [ -z "${RB_MODEL_REVISION:-}" ] && [ "$RB_MODEL" = Qwen/Qwen2.5-7B-Instruct ]; then
    RB_MODEL_REVISION=a09a35458c702b33eeacc393d103063234e8bc28
elif [ -z "${RB_MODEL_REVISION:-}" ] && [ "$RB_MODEL" = meta-llama/Llama-3.1-8B-Instruct ]; then
    RB_MODEL_REVISION=0e9e39f249a16976918f6564b8830bc894c89659
elif [ -z "${RB_MODEL_REVISION:-}" ] && [ -f "$rb_revision_file" ]; then
    RB_MODEL_REVISION=$(cat "$rb_revision_file")
fi
export RB_MODEL_REVISION="${RB_MODEL_REVISION:-}"
# Optional weight quantization done by vLLM when it loads the model, e.g. fp8 so the
# 7B model fits a 16 GB GPU (RTX 4080 Super). Same checkpoint, but a different study:
# it is part of the model fingerprint and the file tag, so runs never mix.
export RB_QUANT="${RB_QUANT:-}"
export RB_TAG="${RB_TAG:-${rb_llm_tag:?set RB_TAG for a custom RB_MODEL}${RB_QUANT:+-$RB_QUANT}}"   # tag in HippoRAG file names
export RB_PORT="${RB_PORT:-8000}"
export RB_MAX_LEN="${RB_MAX_LEN:-8192}"
# Answer budget (output tokens) for every plan's answer call; empty means 256.
# Llama 3.1 8B runs use 512 (see live_plans.py). The prompt cap (6,144) plus this
# must stay within RB_MAX_LEN.
export RB_ANSWER_TOKENS="${RB_ANSWER_TOKENS:-}"
export RB_GPU_MEM="${RB_GPU_MEM:-0.80}"              # leave room for Contriever on the same GPU
# The 7B and 8B models in 16-bit need about 15 to 16 GB for weights alone, so a job stops early on a
# smaller GPU. RB_GPU_NAME, if set, must appear in the GPU's name (e.g. "4090"); keep one
# GPU type for a whole study, or the timing numbers are not comparable.
export RB_MIN_GPU_GB="${RB_MIN_GPU_GB:-20}"
export RB_GPU_NAME="${RB_GPU_NAME:-4090}"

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

# HippoRAG v1 loads Contriever by name ("facebook/contriever"), which in offline mode
# reads the cache's refs/main. Setup downloads a pinned commit, which writes no
# refs/main, so point main at that same commit. Nothing else changes.
export RB_CONTRIEVER_REVISION=2bd46a25019aeea091fd42d1f0fd4801675cf699
rb_pin_hf_refs() {
    local repo="$HF_HOME/hub/models--facebook--contriever"
    if [ -d "$repo/snapshots/$RB_CONTRIEVER_REVISION" ] \
        && [ "$(cat "$repo/refs/main" 2>/dev/null)" != "$RB_CONTRIEVER_REVISION" ]; then
        mkdir -p "$repo/refs" && printf '%s' "$RB_CONTRIEVER_REVISION" > "$repo/refs/main"
    fi
}

rb_backend_args() {
    echo --backend vllm --model "$RB_MODEL" --model-revision "$RB_MODEL_REVISION${RB_QUANT:++$RB_QUANT}" \
        --port "$RB_PORT"
}
