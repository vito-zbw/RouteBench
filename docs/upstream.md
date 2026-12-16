# HippoRAG v1 provenance audit

Target: official `OSU-NLP-Group/HippoRAG` tag `v1.0.0`, expected resolved SHA prefix `b144c46` per the study specification. `scripts/fetch.sh` checks this prefix and leaves the checkout detached outside the working tree. The local checkout resolved to `b144c46df14cabe5f5822d8caded4bec5f709461`. The pinned cohort and corpus hashes are verified by data preparation.

RouteBench's passage extraction adapter loads the original prompt constants directly from the pinned Git revision. It preserves chat roles and examples, including the original OpenIE example text, and replaces the provider calls with local Ollama and strict response validation. The original ranking and graph build have yet to run through RouteBench.

## Source-level call map at v1.0.0

| Stage | Original call site | Observed behavior and integration point |
|---|---|---|
| Corpus extraction | `src/setup_hipporag.sh` → `src/openie_with_retrieval_option_parallel.py` | Passage NER via `named_entity_recognition`, then `openie_post_ner_extract`. Preserve its NER and OpenIE prompt examples and `extracted_entities`/`extracted_triples` output shape. Current Ollama branch estimates tokens by words; replace with actual server counts and bounded retries. |
| Query NER | `src/named_entity_extraction_parallel.py:named_entity_recognition`; `src/hipporag.py:HippoRAG.query_ner` | Existing cache or provider invocation, then phrase normalization. The broad exception in `query_ner` silently returns empty seeds; log and distinguish extraction failure from a valid empty list. |
| Graph | `src/create_graph.py:create_graph` | Processes clean triples and generates phrase/fact incidence and synonym edges. `src/setup_hipporag.sh` runs it before and after three nearest-neighbor files from `src/RetrievalModule.py`. Retain graph construction rather than building a replacement graph. |
| Embeddings | `src/RetrievalModule.py:RetrievalModule.encode_strings`; `src/hipporag.py:load_node_vectors_from_string_encoding_cache` | Both contain explicit `.to('cuda')`. CPU changes and chunked nearest-neighbor parity checks are required for this Mac. |
| Linking | `src/hipporag.py:HippoRAG.link_node_by_dpr` | Contriever encoding of query entities, maximum dot product against phrase vectors, node-specificity weighting. |
| Propagation | `src/hipporag.py:HippoRAG.run_pagerank_igraph_chunk` | Calls igraph `personalized_pagerank` with `damping=self.damping`, `directed=False`, weighted `prpack`. The README example sets damping `0.5`; class default is `0.1`, so pass it explicitly. |
| Passage ranking | `src/hipporag.py:HippoRAG.rank_docs` | `docs_to_facts_mat · facts_to_phrases_mat` maps PPR mass to corpus rows, then stable sort. With `doc_ensemble=False`, zero query entities yield uniform graph probabilities; do not silently add dense fallback. The row-to-PID map must be checked against `extracted_triples` order. |
| Evaluation | `src/ircot_hipporag.py` | `retrieve_step` calls `rank_docs`; MuSiQue support is compared as title + newline + text. The study must score stable PIDs separately while retaining the original ranking. |

The README's Contriever setup uses synonym threshold `0.8`, and its single-step retrieval command uses `--max_steps 1 --doc_ensemble f --damping 0.5`. The release README suggests Ollama through LangChain, but the actual extraction branch needs guarded parsing, retry accounting and token usage before it is suitable for measured runs. `requirements.txt` includes CUDA packages, so isolate the legacy environment and patch only the executed path. No patch or numerical parity claim exists yet.

## Local extraction pilot

Choose a fresh ignored output directory. The pilot selects eight passages per length quartile from the union of training candidate paragraphs, runs three warmups, then also probes the longest training candidate. Prompt calls and raw extractions are private artifacts.

```sh
uv run python scripts/extraction_pilot.py --upstream "$HOME/HippoRAG-v1" \
  --prepared artifacts/musique-v1 --output artifacts/v1-pilot-01
```

## Reuse of published extractions

The pinned checkout includes the authors' GPT-3.5 passage extractions. The staging
command rechecks their file and every passage row before staging original fields
and a row-to-PID map. No released query NER cache is copied.

```sh
uv run python scripts/stage_v1_extractions.py --upstream "$HOME/HippoRAG-v1" \\
  --prepared artifacts/musique-v1 --output artifacts/v1-reuse-graph
```

Treat this as a separate reused-extraction study and leave original extraction
cost unavailable. The CPU portability patch in
`patches/hipporag-v1-cpu.patch` applies to the pinned source. Numerical ranking
parity and end-to-end graph retrieval still require runtime verification.
