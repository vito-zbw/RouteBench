#!/bin/sh
# Only consume a complete local extraction from extract_bounded.py.
set -eu
workspace="$(pwd -P)"
graph="$workspace/artifacts/v1-bounded-01"
source="$workspace/artifacts/v1-query-source/src"
python="$workspace/artifacts/v1-graph-venv/bin/python"
test -f "$graph/output/openie_bounded_results_ner_qwen2.5-7b_399.json"
test -f "$graph/row_to_pid.json"
export HF_HOME="$workspace/artifacts/hf-cache" HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
cd "$graph"
"$python" "$source/create_graph.py" --dataset bounded --model_name facebook/contriever \
  --extraction_model qwen2.5-7b --threshold 0.8 --extraction_type ner --cosine_sim_edges
"$python" "$source/RetrievalModule.py" --retriever_name facebook/contriever \
  --string_filename output/kb_to_kb.tsv
"$python" "$source/create_graph.py" --dataset bounded --model_name facebook/contriever \
  --extraction_model qwen2.5-7b --threshold 0.8 --extraction_type ner --cosine_sim_edges --create_graph
