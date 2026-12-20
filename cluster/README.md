# Running RouteBench on the SLURM cluster

Every stage runs the model with vLLM on the same node as the job, on the loopback
interface. NVIDIA (RTX 4090, CUDA) and AMD (MI350X, ROCm/HIP) nodes use the same
code; only the environment differs. Set `RB_GPU=nvidia` or `RB_GPU=amd` in
`cluster/env.sh`.

**Rule for the timed stage:** run the whole `3_matrix` job for one study on one GPU
family (ideally one GPU model). Latency is part of the results, so a matrix split
across 4090s and MI350Xs is not comparable. Extraction (stage 1) may use any mix,
because its cost is reported as summed call time and tokens.

None of this has been run on the cluster yet. Check partitions, module names and
time limits against the cluster's documentation, and start with the smoke run.

## One-time setup (login node, with internet)

```bash
cd routebench                      # this repository
export RB_ROOT=/path/on/scratch/routebench   # required; home has a disk quota
$EDITOR cluster/env.sh             # RB_GPU, dataset, model
bash cluster/setup_nvidia.sh       # NVIDIA: vLLM env + pipeline env (CUDA PyTorch)
bash cluster/setup_amd.sh          # AMD: ROCm vLLM container + pipeline env (optional)
bash cluster/setup_data.sh         # HippoRAG v1 + patches, prepared datasets, weights
# Copy the printed RB_MODEL_REVISION=... into cluster/env.sh
```

Add a partition or GPU-type line (`#SBATCH --partition=...`, `--constraint=...` or
`--gres=gpu:<type>:1`) to the three `.sbatch` files to match the cluster.

## Smoke run first (25 parent questions, about an hour)

```bash
export RB_PARENTS=25 RB_STUDY=musique-smoke RB_LIMIT=30
RB_DATASETS=musique bash cluster/setup_data.sh      # prepares the 25-parent cohort
sbatch --array=0-0 cluster/1_extract.sbatch
sbatch --dependency=afterok:<extract job id> cluster/2_graph.sbatch
sbatch --dependency=afterok:<graph job id> cluster/3_matrix.sbatch
```

Check `runs/musique-smoke/matrix/summary.json`: iterative should no longer equal
dense on every question, and answers should come from the `Answer:` line.

## Full run

```bash
unset RB_PARENTS RB_LIMIT
export RB_STUDY=musique-full-01
sbatch cluster/1_extract.sbatch                      # 4 shards by default (--array=0-3)
sbatch --dependency=afterok:<id> cluster/2_graph.sbatch
sbatch --dependency=afterok:<id> cluster/3_matrix.sbatch
```

All three stages resume: resubmit the same job with the same `RB_STUDY` after a
timeout. Do not change settings between resubmissions; the drivers refuse to mix
fingerprints and will ask for a new output directory or run ID instead.

Outputs under `$RB_ROOT/runs/$RB_STUDY/`:

| Path | Contents |
|---|---|
| `extraction/calls-*.sqlite` | every extraction call: time, tokens, status |
| `extraction/graph_build.json` | graph build seconds |
| `matrix/scores.json`, `summary.json` | per question and plan: recall, EM, F1, time, calls, tokens |
| `matrix/sweep/sweep.json` | efSearch sweep |
| `matrix/router/policy.json`, `results.json` | frozen router policies and held-out results |

Send back `summary.json`, `scores.json`, `sweep/sweep.json`, `router/results.json`,
`extraction/graph_build.json` and the extraction ledgers (or their totals). They
hold no question text beyond IDs, apart from the raw answers kept in
`matrix/results.sqlite`.

## Other datasets

Set `RB_DATASET=2wikimultihopqa` or `RB_DATASET=hotpotqa` and a new `RB_STUDY`,
then run the same three jobs. Each dataset gets its own corpus, graph and matrix.

## Optional: the iterative-retrieval variant

`RB_ITERATIVE_MODE=question+followup` keeps the original question in every
follow-up search (already-returned passages are still excluded). Use a new
`RB_RUN_ID` so it is stored as a separate run.

## Optional: larger models

Larger models fit on the MI350X (288 GB each). Set `RB_GPU=amd`, `RB_MODEL` (for
example `Qwen/Qwen2.5-32B-Instruct` or `Qwen/Qwen2.5-72B-Instruct`), a new `RB_TAG`
and a new `RB_STUDY`, then rerun `setup_data.sh` for the weights and all three
stages. Treat it as a separate study, since extraction, graph and answers all change.
