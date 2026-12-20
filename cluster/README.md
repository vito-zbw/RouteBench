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

- **`workspace/` in this repository:** everything large (environments, weights,
  datasets, graphs, full outputs). On the cluster it is a symbolic link to your
  scratch folder; on a local machine it is a normal folder. No path is
  hard-coded anywhere else.
- **`results/` in this repository:** the small result files each run copies back,
  so they survive the scratch folder's expiry date and can be read from the login node.
- Scratch is mounted only on the cluster nodes, so on the cluster every stage,
  setup included, runs as a SLURM job, and the `workspace` link dangles on the login
  node. To look inside it, use `srun --partition cpunodes ls workspace/`.

## One-time setup on the cluster

From the repository folder on the login node (submit every job from here):

```bash
ln -s /scratch/scratch-space/expires-2027-Jan-31/<you>/routebench workspace
$EDITOR cluster/env.sh                       # RB_GPU, dataset, model (optional)
sbatch cluster/0_setup.sbatch                # CPU job: NVIDIA env + HippoRAG + datasets + weights
# for the AMD nodes as well: RB_SETUP="amd" sbatch cluster/0_setup.sbatch
```

Pick a scratch folder whose expiry date is after the report deadline. Inside a job,
the scripts stop if `workspace` resolves into your home folder, to protect the quota.

The setup job prints `Set RB_MODEL_REVISION=...` at the end of `rb-setup-<id>.out`.
Copy that line into `cluster/env.sh`. The job needs internet on the CPU node. The
pipeline needs Python 3.11, so setup uses uv, which downloads its own Python 3.11
into `workspace/python`; the cluster's own `python3` (any version) is only used to
install uv if `uv` isn't already on your PATH.

`sbatch` passes your shell's exported variables to the job, so export any `RB_*`
overrides (such as `RB_STUDY` or `RB_PARENTS`) in the same shell before every `sbatch`.

### Picking the GPU

The model needs a 24 GB GPU (RTX 4090); a plain `--gres=gpu:1` can land on a smaller
card, and every job stops early if it gets a GPU without "4090" in its name or with less
than 20 GB. To see the GPU type names SLURM uses on each node, run on the login node:

```bash
sinfo -o "%30N %40G %P"
```

The job scripts ask for `--partition=gpunodes --gres=gpu:rtx_4090:1`, the names the U of T
cluster uses (its 4090 nodes have 32 CPUs and about 117 GB of memory). On
another cluster, put the name `sinfo` shows in the `#SBATCH --gres` line of `1_extract`,
`2_graph` and `3_matrix`, and add a `--partition` line if the GPUs sit in their own partition. Keep one GPU type for a whole
study, so the timings are comparable. `RB_GPU_NAME=` turns the name check off.

## Phone notifications

Every job posts to the ntfy.sh topic `sbhat_routebench` when it starts, finishes,
fails, or is stopped (cancelled or out of time). Install the ntfy app and
subscribe to that topic to get them. Each "done" message names the next step.

ntfy.sh topics are public to anyone who knows the name, so the messages carry
only the stage, study, job id and outcome, never results or paths. Use another
topic with `RB_NTFY_TOPIC=my-topic sbatch ...`, or turn them off with
`RB_NTFY_TOPIC= sbatch ...`. The compute nodes need outbound internet for this;
if they have none, the jobs still run and the messages are just skipped.

## Smoke run first (25 parent questions, about an hour)

```bash
export RB_PARENTS=25 RB_STUDY=musique-smoke RB_LIMIT=30
d=$(RB_SETUP=data RB_DATASETS=musique sbatch --parsable cluster/0_setup.sbatch)   # 25-parent cohort
e=$(sbatch --parsable --array=0-0 --dependency=afterok:$d cluster/1_extract.sbatch)
g=$(sbatch --parsable --dependency=afterok:$e cluster/2_graph.sbatch)
sbatch --dependency=afterok:$g cluster/3_matrix.sbatch
```

Check `results/musique-smoke/summary.json`: iterative should no longer
equal dense on every question, and answers should come from the `Answer:` line.

## Full run

```bash
unset RB_PARENTS RB_LIMIT
export RB_STUDY=musique-full-01
e=$(sbatch --parsable cluster/1_extract.sbatch)       # 4 shards by default (--array=0-3)
g=$(sbatch --parsable --dependency=afterok:$e cluster/2_graph.sbatch)
sbatch --dependency=afterok:$g cluster/3_matrix.sbatch
```

If a stage fails, the jobs queued after it never start: `scancel` them, fix the
problem, and queue the rest again. All three stages resume: resubmit the same job
with the same `RB_STUDY` after a timeout. Do not change settings between resubmissions; the drivers refuse to mix
fingerprints and will ask for a new output directory or run ID instead.

Full outputs stay on scratch under `workspace/runs/$RB_STUDY/`, and the small files
are copied to `results/$RB_STUDY/` at the end of the matrix job:

| Path | Contents |
|---|---|
| `extraction/calls-*.sqlite` | every extraction call: time, tokens, status |
| `extraction/graph_build.json` | graph build seconds |
| `matrix/scores.json`, `summary.json` | per question and plan: recall, EM, F1, time, calls, tokens |
| `matrix/sweep/sweep.json` | efSearch sweep |
| `matrix/router/policy.json`, `results.json` | frozen router policies and held-out results |

Send back the folder `results/<study>/`. It holds `summary.json`,
`scores.json`, `sweep.json`, the router results, `graph_build.json`,
`extraction_costs.json` and the data manifest, with no question text beyond IDs.

## Running locally

The same scripts run without SLURM on a Linux machine (or WSL2) with an NVIDIA GPU.
Leave `workspace/` as a normal folder, or link it to a disk with room (several tens
of GB; the 7B model alone is about 15 GB), then run the stages with `bash` instead of `sbatch`:

```bash
bash cluster/setup_nvidia.sh && bash cluster/setup_data.sh
bash cluster/1_extract.sbatch      # one shard; each stage starts and stops its own vLLM
bash cluster/2_graph.sbatch
bash cluster/3_matrix.sbatch
```

Local timings are a separate study from cluster timings; don't mix them in one matrix.
A 16 GB GPU such as an RTX 4080 Super can't hold the 7B model in 16-bit precision
with room left for vLLM's cache, so locally use a 4-bit build (for example
`RB_MODEL=Qwen/Qwen2.5-7B-Instruct-AWQ` with a new `RB_TAG` and `RB_STUDY`), and
treat it as its own study.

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
