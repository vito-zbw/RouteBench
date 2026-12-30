# Changes for the full cluster run (December 18, 2026)

These changes follow a review of the bounded pilot against the project proposal.
The bounded scripts (`*_bounded_*`) and `submission/` are kept unchanged as the
record of the pilot. The new general drivers replace them for the full study.

## Method changes (they change results, so the pilot numbers are not comparable)

1. **Iterative retrieval** (`src/routebench/retrieval/iterative.py`).
   The pilot's iterative plan returned the same top 5 as dense on every question.
   Follow-up searches prepended the original question, and reciprocal-rank fusion
   over all rounds let first-round passages win. Now:
   - Later rounds search with the follow-up query alone (`followup`, default), as
     IRCoT searches with its latest reasoning sentence. The variant that keeps the
     original question in each search is available as `question+followup`.
   - Passages already returned are excluded from later rounds, as IRCoT
     accumulates new paragraphs per step.
   - The final five are filled round-robin across rounds by within-round rank, so
     every round that found something new gets a slot.
   - The bridge prompt now asks for a standalone follow-up query.
2. **Answer prompt** (`src/routebench/retrieval/live_plans.py`).
   The pilot allowed only a bare answer in 48 tokens, and all plans scored 8% F1 on
   multi-hop questions even when every support passage was retrieved. Now the model
   reasons briefly and ends with an `Answer:` line, which is the scored answer.
   All three plans share one prompt and one budget (`ANSWER_TOKENS = 256`). An
   output that hits the budget is scored as it stands (no retry), and an output
   with no `Answer:` line scores as UNKNOWN, identically for every plan.

## Generality

3. **Datasets** (`src/routebench/data/prepare.py --dataset`). MuSiQue,
   2WikiMultiHopQA and HotpotQA, all from the pinned HippoRAG v1 release with
   hash checks. MuSiQue output is byte-identical to the pilot's preparation.
   - 2WikiMultiHopQA: single-hop questions are templated from its evidence
     triples ("What is the <relation> of <subject>?"), so they are cruder than
     MuSiQue's human decompositions.
   - HotpotQA: multi-hop only (no decompositions); 56 exact duplicate rows in the
     release are dropped, leaving 944 parents.
4. **General drivers**: `scripts/extract.py` (sharded, resumable; each passage
   gets up to three attempts with larger output budgets, every call is in the cost
   ledger, and the graph is built only when every passage is extracted), `scripts/build_graph.sh`, `scripts/run_matrix.py`,
   `scripts/sweep_dense.py`, `scripts/train_router.py`. No hardcoded corpus,
   question counts or model.

## Platform

5. **vLLM backend** (`src/routebench/inference/openai_compat.py`, `factory.py`):
   same call accounting, retries and truncation rules as the Ollama client.
   Ollama remains available with `--backend ollama`.
6. **GPU on NVIDIA and AMD**: Contriever encodes on the GPU when PyTorch sees one
   (`ROUTEBENCH_DEVICE` overrides). `scripts/apply_device_patch.py` does the same
   for HippoRAG v1 after `patches/hipporag-v1-cpu.patch`. PyTorch's ROCm build
   exposes AMD GPUs through the same API, so one code path covers CUDA and
   ROCm/HIP. FAISS and HNSW stay on CPU everywhere.
7. **SLURM**: `cluster/` has setup for both GPU families and three job scripts.
   See `cluster/README.md`.

## Not yet done

- `scripts/export_bounded_report.py` and `scripts/replay_bounded_router.py` are
  still specific to the pilot. The report export is rewritten once full results
  exist.
- Nothing has run on a GPU yet. Offline tests pass (38), and the extraction
  driver ran end to end against a stand-in server on a 25-parent HotpotQA corpus.
