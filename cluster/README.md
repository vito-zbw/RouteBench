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

## Where things live

- **Home (login node):** this repository, the small `rb-*.out` job logs, and
  `~/routebench-results/<study>/`, where each run copies its result files.
- **Scratch (cluster nodes only):** everything large, under `RB_ROOT`.
  Scratch isn't mounted on the login node, so every stage, setup included, runs
  as a SLURM job. To look at it, use `srun --partition cpunodes ls "$RB_ROOT"`.
  Scratch folders expire on the date in their name, so pick one that expires
  after the report deadline. Results are copied to home before then.

## One-time setup

From the repository folder on the login node:

```bash
export RB_ROOT=/scratch/scratch-space/expires-2027-Jan-31/<you>/routebench   # your own subfolder
$EDITOR cluster/env.sh                       # RB_GPU, dataset, model (optional)
sbatch cluster/0_setup.sbatch                # CPU job: NVIDIA env + HippoRAG + datasets + weights
# for the AMD nodes as well: RB_SETUP="amd" sbatch cluster/0_setup.sbatch
```

The setup job prints `Set RB_MODEL_REVISION=...` at the end of `rb-setup-<id>.out`.
Copy that line into `cluster/env.sh`. The job needs internet on the CPU node, and
Python 3.11 (`RB_PYTHON=python3.11`, or a `module load` line added to the job).

`sbatch` passes your shell's exported variables to the job, so export `RB_ROOT`
(and any other `RB_*` overrides) in the same shell before every `sbatch`.

Add a partition or GPU-type line (`#SBATCH --partition=...`, `--constraint=...` or
`--gres=gpu:<type>:1`) to `1_extract`, `2_graph` and `3_matrix` to match the cluster.

## Smoke run first (25 parent questions, about an hour)

```bash
export RB_PARENTS=25 RB_STUDY=musique-smoke RB_LIMIT=30
RB_SETUP=data RB_DATASETS=musique sbatch cluster/0_setup.sbatch   # 25-parent cohort
sbatch --array=0-0 cluster/1_extract.sbatch
sbatch --dependency=afterok:<extract job id> cluster/2_graph.sbatch
sbatch --dependency=afterok:<graph job id> cluster/3_matrix.sbatch
```

Check `~/routebench-results/musique-smoke/summary.json`: iterative should no longer
equal dense on every question, and answers should come from the `Answer:` line.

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

Full outputs stay on scratch under `$RB_ROOT/runs/$RB_STUDY/`, and the small files
are copied to `~/routebench-results/$RB_STUDY/` at the end of the matrix job:

| Path | Contents |
|---|---|
| `extraction/calls-*.sqlite` | every extraction call: time, tokens, status |
| `extraction/graph_build.json` | graph build seconds |
| `matrix/scores.json`, `summary.json` | per question and plan: recall, EM, F1, time, calls, tokens |
| `matrix/sweep/sweep.json` | efSearch sweep |
| `matrix/router/policy.json`, `results.json` | frozen router policies and held-out results |

Send back the folder `~/routebench-results/<study>/`. It holds `summary.json`,
`scores.json`, `sweep.json`, the router results, `graph_build.json`,
`extraction_costs.json` and the data manifest, with no question text beyond IDs.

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
and a new `RB_STUDY`, then rerun `RB_SETUP=data sbatch cluster/0_setup.sbatch` for the weights and all three
stages. Treat it as a separate study, since extraction, graph and answers all change.
