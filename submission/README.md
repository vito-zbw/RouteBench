# Reproducing the bounded submission

Start with [report.md](report.md). This package covers the completed 25-parent fallback. The analysis commands use the local RouteBench checkout and private benchmark artifacts. The aggregate exports contain no query texts, answer outputs or source records. Artifact hashes and aggregate denominators are in [manifest.json](manifest.json).

## Existing Mac checkout

Run from the repository root. The checked-in `uv.lock` pins the fixture environment, and [requirements-arm64.txt](requirements-arm64.txt) records the separate Python 3.11 arm64 environment used for legacy HippoRAG and Contriever. Preserve the completed benchmark directories. Use new output directories for fresh runs.

```sh
uv sync --locked
.venv/bin/ruff check .
.venv/bin/pytest -q -m 'not live'
.venv/bin/python artifacts/bounded-full-source/audit.py

export PYTHONPATH="$PWD/artifacts/bounded-full-source/src"
export HF_HOME="$PWD/artifacts/hf-cache" HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
artifacts/v1-graph-venv/bin/python scripts/sweep_bounded_dense.py \
  --artifacts artifacts --output artifacts/v1-bounded-sweep-repeat
```

Rebuild the graph in a fresh output directory so graph artifacts from the original benchmark remain frozen.

```sh
mkdir -p artifacts/v1-bounded-graph-build-repeat/output
cp artifacts/v1-bounded-01/output/openie_bounded_results_ner_qwen2.5-7b_399.json \
  artifacts/v1-bounded-graph-build-repeat/output/
sed 's|graph="\$workspace/artifacts/v1-bounded-01"|graph="$workspace/artifacts/v1-bounded-graph-build-repeat"|' \
  scripts/build_bounded_graph.sh > artifacts/v1-bounded-graph-build-repeat/run.sh
/usr/bin/time -p sh artifacts/v1-bounded-graph-build-repeat/run.sh \
  > artifacts/v1-bounded-graph-build-repeat/build.log \
  2> artifacts/v1-bounded-graph-build-repeat/build.stderr
```

Retrain into a separate directory or replay the exact frozen primary policy with Ollama available in macOS Terminal. Refitting may yield different latency-based choices if timing differs.

```sh
artifacts/v1-graph-venv/bin/python scripts/train_bounded_router.py \
  --prepared artifacts/musique-v1-prefix25 \
  --scores artifacts/v1-bounded-full-01/scores.json \
  --output artifacts/v1-bounded-router-repeat

sh artifacts/bounded-router-live-source/run.sh "$PWD/artifacts/v1-bounded-router-live-repeat"
```

Regenerate the aggregate outputs against the named original run IDs.

```sh
PYTHONPATH=src .venv/bin/python scripts/export_bounded_report.py \
  --artifacts artifacts --output submission
```

## Inputs and replication boundary

- Pin HippoRAG v1 with `scripts/fetch.sh` and verify the full Git SHA against the manifest. Apply `patches/hipporag-v1-cpu.patch` in a separate source tree. The measured run also used the frozen bounded-data and local query-provider adaptations in the project's private source snapshot. Keep that snapshot when moving the experiment between machines.
- Prepare the 25-parent corpus using `PYTHONPATH=src .venv/bin/python -m routebench.data.prepare --source "$HOME/HippoRAG-v1/data" --output artifacts/musique-v1-prefix25 --seed 42 --parents 25`. Inputs and exact prepared hashes are documented in the manifest and `docs/upstream.md`. Restore the pinned Contriever cache and the original local Ollama model digest before inference.
- The original run used `scripts/extract_bounded.py`, the two repair drivers under `artifacts/bounded-paired-source/`, `scripts/build_bounded_graph.sh`, then `artifacts/bounded-full-source/run.sh`. Use the archived launchers and artifact roots for exact replay. A clean public repository alone does not contain the legacy execution snapshots, extraction checkpoints, token ledgers, raw responses, or pretrained policy.
- The six fresh results are in `artifacts/v1-bounded-router-live-01/summary.json`, with a private call ledger and JSONL outcomes. The held-out sample has six queries from two parent groups. The retrieval sweep does not supply fresh QA for changed rankings at ef=8 or ef=16.
