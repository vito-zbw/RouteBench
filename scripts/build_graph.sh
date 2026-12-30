#!/bin/sh
# Build the original HippoRAG v1 graph from a finalized extraction (scripts/extract.py --finalize).
# Usage: sh scripts/build_graph.sh GRAPH_DIR HIPPORAG_PATCHED_SRC PYTHON NAME TAG
#   GRAPH_DIR             extraction output directory (contains output/openie_*.json, row_to_pid.json)
#   HIPPORAG_PATCHED_SRC  v1 checkout's src/ after hipporag-v1-cpu.patch and apply_device_patch.py
#   PYTHON                interpreter of the environment with torch, faiss-cpu, igraph, transformers
#   NAME / TAG            same --name and --tag given to extract.py
# Phrase encoding uses the GPU when present (ROUTEBENCH_DEVICE overrides); FAISS stays on CPU.
set -eu
graph="$(cd "$1" && pwd -P)"
source="$(cd "$2" && pwd -P)"
python="$3"
name="$4"
tag="$5"
ls "$graph"/output/openie_"$name"_results_ner_"$tag"_*.json > /dev/null
test -f "$graph/row_to_pid.json"
export TOKENIZERS_PARALLELISM=false
cd "$graph"
start=$(date +%s)
"$python" "$source/create_graph.py" --dataset "$name" --model_name facebook/contriever \
  --extraction_model "$tag" --threshold 0.8 --extraction_type ner --cosine_sim_edges
"$python" "$source/RetrievalModule.py" --retriever_name facebook/contriever \
  --string_filename output/kb_to_kb.tsv
"$python" "$source/create_graph.py" --dataset "$name" --model_name facebook/contriever \
  --extraction_model "$tag" --threshold 0.8 --extraction_type ner --cosine_sim_edges --create_graph
echo "{\"graph_build_seconds\": $(( $(date +%s) - start ))}" | tee "$graph/graph_build.json"
