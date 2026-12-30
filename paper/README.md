# The paper's runs

Settings, commands and results of the three runs reported in "Cost-Aware Routing for
Multi-Hop Retrieval" (Sidharth Bhat and Baiwei Zhong, 2026).

## Settings

| | MuSiQue, Qwen | 2WikiMultiHopQA, Qwen | MuSiQue, Llama |
|---|---|---|---|
| Run ID | `musique-full-02-r4` | `2wiki-full-01-r1` | `musique-full-01-llama3.1-8b-r3` |
| Commit of the question matrix | `f133f23` | `f133f23` | `8cbf3d0` |
| Commit of the router | `f133f23` | `8c0b7d1` | `8cbf3d0` |
| Language model | Qwen2.5-7B-Instruct | Qwen2.5-7B-Instruct | Llama 3.1 8B Instruct |
| Model revision | `a09a35458c70` | `a09a35458c70` | `0e9e39f249a1` |
| Answer limit (tokens) | 256 | 256 | 512 |
| Questions (multi-hop) | 3,648 (1,000) | 3,238 (1,000) | 3,648 (1,000) |
| Passages | 11,656 | 6,119 | 11,656 |

The same in all three: Contriever revision `2bd46a25019a`, cosine similarity, HNSW with
M = 32, efConstruction = 200 and efSearch = 256; at most four rounds in the iterative plan;
HippoRAG 1.0.0 (`b144c46`) with damping 0.5 and synonym threshold 0.8; five passages per
answer; temperature 0; vLLM 0.35.0 in 16-bit on one RTX 4090; data split seed 42.

Passages were extracted before those commits, by code that did not change in effect from
`1f89f35` on.

## Commands

After the setup in [cluster/README.md](../cluster/README.md). `submit` queues extraction,
graph and matrix as one chain:

```bash
submit() {
  e=$(sbatch --parsable cluster/1_extract.sbatch)
  g=$(sbatch --parsable --dependency=afterok:$e cluster/2_graph.sbatch)
  sbatch --dependency=afterok:$g cluster/3_matrix.sbatch
}
# MuSiQue, Qwen
(export RB_STUDY=musique-full-02 RB_RUN_ID=musique-full-02-r4; submit)
# 2WikiMultiHopQA, Qwen
(export RB_DATASET=2wikimultihopqa RB_STUDY=2wiki-full-01 RB_RUN_ID=2wiki-full-01-r1; submit)
# MuSiQue, Llama (accept its licence first; see cluster/README.md)
(export RB_LLM=llama3.1-8b RB_ANSWER_TOKENS=512 RB_RUN_ID=musique-full-01-llama3.1-8b-r3; submit)
```

Answers can differ in a handful of questions between repeats: in two of our runs, 5 of
3,648 graph answers did, with identical retrieval.

## Files

`results/<run>/` holds what each run copied home:

| File | Contents |
|---|---|
| `scores.json` | one row per question and plan: split, recall, EM, F1, time, calls, tokens |
| `router-results.json`, `router-policy.json` (2Wiki: `router-v2-…`) | test results with intervals, per-question decisions, and the frozen router |
| `sweep.json` | dense retrieval at each search effort, and exact search time |
| `extraction_costs.json`, `graph_build.json` | graph construction cost |
| `workload/` | cost and break-even analysis |
| `data_manifest.json` | hashes and counts of the prepared data |

`make_tables.py` rebuilds the paper's result tables from these. Not covered, because they
need question text, the cluster's call log or a separate check: the split of single-hop
questions by form, cut-off answers, exact-search recall and the graph's disk size.
