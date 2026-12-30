# Cost-Aware Routing for Multi-Hop Retrieval

This repository holds the code and results of the paper

> **Cost-Aware Routing for Multi-Hop Retrieval**<br>
> Sidharth Bhat and Baiwei Zhong<br>
> Final project report, CSC2508H (Advanced Data Systems), University of Toronto, December 2026

We compare three ways to retrieve evidence for a question, and train a router that picks
one of them per question from the question alone:

- **Dense:** one HNSW search over Contriever embeddings.
- **Iterative:** up to four searches, each guided by the language model (after IRCoT).
- **Graph:** HippoRAG version 1, a knowledge graph extracted by the language model.

Every plan answers every question of MuSiQue and 2WikiMultiHopQA with the same model and
prompt, and every model call's time and tokens are logged.

## The paper's runs

| Setting | Run ID | Commit | Router |
|---|---|---|---|
| MuSiQue, Qwen2.5-7B | `musique-full-02-r4` | `f133f23` | same job |
| 2WikiMultiHopQA, Qwen2.5-7B | `2wiki-full-01-r1` | `f133f23` | `8c0b7d1` |
| MuSiQue, Llama 3.1 8B | `musique-full-01-llama3.1-8b-r3` | `8cbf3d0` | same job |

[paper/README.md](paper/README.md) lists every setting and the exact commands.

## Check the paper's tables (a minute, no GPU)

```bash
uv run --no-project --with numpy python paper/make_tables.py
```

This recomputes the result tables from the saved outcome of every question in
[paper/results/](paper/results/).

## Repeat the experiments

They need Linux, an NVIDIA GPU with 24 GB (we used an RTX 4090) and about 50 GB of disk.
On a SLURM cluster, follow [cluster/README.md](cluster/README.md); on one machine, use
`local/run.sh` (same file, "Running locally"). Indexing MuSiQue took us about 17 GPU
hours and the question matrix 5 (Qwen) to 14 (Llama).

## What is where

| Folder | Contents |
|---|---|
| `src/routebench/` | data preparation, the three plans, call ledger, metrics, router and cost model |
| `scripts/` | one driver per stage: extraction, graph, question matrix, search-effort sweep, router, workload analysis |
| `cluster/`, `local/` | SLURM jobs and the single-machine equivalent |
| `patches/` | changes to HippoRAG 1.0.0 so that it runs on current GPUs and a local model ([docs/hipporag-v1.md](docs/hipporag-v1.md)) |
| `paper/` | the final runs' settings and results, and the table script |
| `tests/` | offline tests: `uv sync --frozen && uv run pytest -q -m 'not live'` |
| `prototype/` | an early version on 25 questions, kept for the record and **superseded**; none of its results are the paper's |

## Licences

Our code is under the [MIT licence](LICENSE). [THIRD_PARTY.md](THIRD_PARTY.md) covers the
parts that come from others. No dataset text, model weights or model output is included.
