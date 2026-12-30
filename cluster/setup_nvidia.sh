#!/bin/bash
# One-time setup for NVIDIA (RTX 4090) nodes. Run through cluster/0_setup.sbatch (scratch is node-only).
# Creates two environments so vLLM's own PyTorch pin never fights the pipeline's.
# Both use uv's own Python $RB_PY_VERSION (see env.sh), whatever python3 the cluster has.
set -euo pipefail
source "$(dirname "$0")/env.sh"
mkdir -p "$RB_ENVS"

if ! command -v uv >/dev/null 2>&1 && [ ! -x "$RB_ENVS/uv/bin/uv" ]; then
    echo "uv not on PATH; installing it into $RB_ENVS/uv with the cluster's python3"
    python3 -m venv "$RB_ENVS/uv"
    "$RB_ENVS/uv/bin/pip" install --quiet uv
fi
rb_uv --version
rb_uv python install "$RB_PY_VERSION"

make_env() {  # make_env NAME
    rb_uv venv --allow-existing --python-preference only-managed --python "$RB_PY_VERSION" "$RB_ENVS/$1"
}
install() {  # install NAME PIP-ARGS...
    local env=$1; shift
    rb_uv pip install --python "$RB_ENVS/$env/bin/python" "$@"
}

make_env serve-nvidia
install serve-nvidia "vllm==${RB_VLLM_VERSION:-0.35.0}"   # the version of the paper's runs

make_env pipeline-nvidia
install pipeline-nvidia torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
install pipeline-nvidia -r "$RB_REPO/cluster/requirements-pipeline.txt"
install pipeline-nvidia --no-deps -e "$RB_REPO"

for env in serve-nvidia pipeline-nvidia; do
    "$RB_ENVS/$env/bin/python" --version
    rb_uv pip freeze --python "$RB_ENVS/$env/bin/python" > "$RB_ENVS/$env.freeze.txt"
done
echo "NVIDIA environments ready under $RB_ENVS"
