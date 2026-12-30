#!/bin/bash
# One-time data and model setup. Run through cluster/0_setup.sbatch. Safe to rerun; skips finished steps.
set -euo pipefail
source "$(dirname "$0")/env.sh"
mkdir -p "$RB_ROOT/prepared" "$RB_ROOT/models"
# Any Python 3.11 with huggingface_hub; defaults to the NVIDIA pipeline environment.
PYBIN="${RB_SETUP_PYTHON:-$RB_ENVS/pipeline-nvidia/bin/python}"
export HF_HOME

# 1. Pinned HippoRAG v1 and a patched copy (CPU FAISS + local query NER + GPU device switch).
[ -d "$RB_UPSTREAM" ] || sh "$RB_REPO/scripts/fetch.sh" "$RB_UPSTREAM"
if [ ! -d "$RB_PATCHED" ]; then
    cp -r "$RB_UPSTREAM" "$RB_PATCHED"
    git -C "$RB_PATCHED" apply "$RB_REPO/patches/hipporag-v1-cpu.patch"
    "$PYBIN" "$RB_REPO/scripts/apply_device_patch.py" "$RB_PATCHED"
fi

# 2. Prepared cohorts (hash-checked against the pinned release). Add more datasets as needed.
for dataset in ${RB_DATASETS:-musique 2wikimultihopqa hotpotqa}; do
    out="$RB_ROOT/prepared/$dataset${RB_PARENTS:+-p$RB_PARENTS}"
    [ -d "$out" ] || PYTHONPATH="$RB_REPO/src" "$PYBIN" -m routebench.data.prepare \
        --dataset "$dataset" --source "$RB_UPSTREAM/data" --output "$out" \
        ${RB_PARENTS:+--parents $RB_PARENTS} > "$out.manifest.log"
    echo "prepared $out"
done

# 3. Weights: pinned Contriever and the served LLM. Record the LLM commit in env.sh.
"$PYBIN" - <<PY
from huggingface_hub import HfApi, snapshot_download
snapshot_download("facebook/contriever", revision="$RB_CONTRIEVER_REVISION")
info = HfApi().model_info("$RB_MODEL", revision="${RB_MODEL_REVISION:-main}")
snapshot_download("$RB_MODEL", revision=info.sha)
print("downloaded $RB_MODEL at commit " + info.sha)
open("$rb_revision_file.new", "w").write(info.sha + "\n")
PY
# Record the commit so every later job serves exactly these weights. Never repin silently.
if [ -f "$rb_revision_file" ] && ! cmp -s "$rb_revision_file" "$rb_revision_file.new"; then
    echo "$rb_revision_file already pins another commit; delete it to repin" >&2
    rm -f "$rb_revision_file.new"; exit 1
fi
mv "$rb_revision_file.new" "$rb_revision_file"
rb_pin_hf_refs
