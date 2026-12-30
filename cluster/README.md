# Running RouteBench on the SLURM cluster

Every stage runs the model with vLLM on the same node as the job, on the loopback
interface. NVIDIA (RTX 4090, CUDA) and AMD (MI350X, ROCm/HIP) nodes use the same
code; only the environment differs. Set `RB_GPU=nvidia` or `RB_GPU=amd` in
`cluster/env.sh`.

**Rule for the timed stage:** run the whole `3_matrix` job for one study on one GPU
family (ideally one GPU model). Latency is part of the results, so a matrix split
across 4090s and MI350Xs is not comparable. Extraction (stage 1) may use any mix,
because its cost is reported as summed call time and tokens.

The paper's runs used the NVIDIA path on the University of Toronto's SLURM cluster; the
AMD path was never run. On another cluster, check partitions, GPU names and time limits
first, and start with the smoke run. The exact settings of the paper's runs are in
[paper/README.md](../paper/README.md).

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
The default model's commit is already pinned in `cluster/env.sh`; for another model, copy
that line there. The job needs internet on the CPU node. The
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

Off by default. With `export RB_NTFY_TOPIC=<a name only you know>`, every job posts to that
ntfy.sh topic when it starts, finishes, fails, or is stopped (cancelled or out of time).
Install the ntfy app and subscribe to the topic to get them.

ntfy.sh topics are public to anyone who knows the name, so the messages carry
only the stage, study, job id and outcome, never results or paths. The compute nodes need
outbound internet for this; without it the jobs still run and the messages are skipped.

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

## Fewer queue waits

Each `sbatch` waits in the queue on its own, so a chain of three jobs waits three times.

- **One job for all GPU stages:** `sbatch cluster/all.sbatch` runs extract, graph and
  matrix one after another in a single job, so it queues once. Extraction then uses one
  GPU instead of four shards. After a failure or a fix, resubmit it with the same exports;
  finished work is skipped. `RB_STAGES="graph matrix"` runs only some stages.
- **An interactive session for debugging:** `srun --partition=gpunodes --gres=gpu:rtx_4090:1
  --cpus-per-task=16 --mem=96G --time=4:00:00 --pty bash` waits once, then gives you a shell
  on a 4090 node. Run the stages there with `bash cluster/1_extract.sbatch` and so on, as
  often as needed until the time runs out. Start it inside `tmux` on the login node, so a
  dropped connection doesn't end it.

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
are copied to `results/$RB_RUN_ID/` at the end of the matrix job. The run ID is the
study name, plus `-first<N>` when `RB_LIMIT` limits the questions:

| Path | Contents |
|---|---|
| `extraction/calls-*.sqlite` | every extraction call: time, tokens, status |
| `extraction/graph_build.json` | graph build seconds |
| `matrix/<run>/scores.json`, `summary.json` | per question and plan: recall, EM, F1, time, calls, tokens |
| `matrix/<run>/sweep/sweep.json` | efSearch sweep |
| `matrix/<run>/router/policy.json`, `results.json` | frozen router policies and held-out results |

The folder `results/<run>/` holds `summary.json`,
`scores.json`, `sweep.json`, the router results, `graph_build.json`,
`extraction_costs.json` and the data manifest, with no question text beyond IDs.

## Running locally (Linux or WSL2, one NVIDIA GPU)

`local/run.sh` runs the same stages one after another without SLURM, and stops at the
first one that fails. Every stage resumes, so rerunning it picks up where it stopped.

```bash
ln -s /path/to/big/disk/routebench workspace     # about 50 GB; an ext4 disk, see below
RB_PARENTS=25 RB_LIMIT=30 local/run.sh           # smoke run: setup, extract, graph, matrix
local/run.sh                                     # full MuSiQue run
local/run.sh extract                             # or one stage: setup|extract|graph|matrix
```

Results land in `results/<run>/` as on the cluster. The study is named
`musique-local-fp8` (smoke: `musique-p25-local-fp8`) unless `RB_STUDY` is set, and
the run ID adds `-first<N>` when `RB_LIMIT` is set (quick: `musique-p25-local-fp8-first30`).

On a 16 GB GPU such as an RTX 4080 Super, the 7B model doesn't fit in 16-bit, so
`local/run.sh` has vLLM store its weights in FP8 (`RB_QUANT=fp8`, about 8 GB). That is
the same checkpoint at lower precision, so it is a separate study: the FP8 setting is
part of the model fingerprint and file tag, and the drivers refuse to mix it with
16-bit runs. On a 24 GB card, `RB_QUANT= local/run.sh` runs in 16-bit.

WSL2 notes:
- Install only the Windows NVIDIA driver; `nvidia-smi` should work inside WSL.
- WSL gets half the PC's memory by default. Give it more in `%UserProfile%\.wslconfig`
  (for example `memory=24GB` and `swap=16GB` under `[wsl2]`), then `wsl --shutdown`.
- Put `workspace` on an ext4 disk (the WSL disk itself, or a VHDX attached with
  `wsl --mount`). A Windows drive under `/mnt/c` or `/mnt/d` is much slower and its
  file locking is unreliable.

### Letting Claude Code run it in a sandbox

`local/claude-settings.example.json` is a starting point for a Claude Code session in
this folder (for example through Remote Control). Copy it to `.claude/settings.local.json`,
which git ignores, and replace `/path/to/disk/routebench` with the real folder that
`workspace` links to. With it, Claude's shell commands can write only inside the repo and
that folder, can't retry outside the sandbox, and reach only GitHub and ntfy.sh without
asking. Every command still asks for your approval except `git pull`. On Linux or WSL2
the sandbox needs `sudo apt-get install bubblewrap socat`.

Two commands run outside the sandbox, as `excludedCommands`:
- `git pull`, so git can use your GitHub login (the sandbox blocks the credential helper).
  Run it on its own: chained after or before another command, it stays sandboxed.
- `local/start.sh quick|smoke|full` (30 questions without sweep and router, all 89
  smoke questions with them, or the full run), because the sandbox hides the GPU
  (`nvidia-smi` fails with "Failed to initialize NVML"). It starts the run detached, so it
  outlives the session's 2-hour limit on background commands, and logs to
  `local-<smoke|full>.log`. `local/status.sh smoke` reports on it from inside the sandbox.

Run `local/run.sh setup` yourself first, outside Claude Code, since setup downloads from
many sites. The later stages run offline apart from the phone notifications.

## Rerunning only the router

`sbatch cluster/4_router.sbatch` (with the same `RB_STUDY` and `RB_RUN_ID` exports)
trains and tests the routers again from a finished matrix's `scores.json` on a CPU
node, with no LLM. It writes to a new folder (`RB_ROUTER_NAME`, default `router-v2`)
and copies `router-v2-results.json` and `router-v2-policy.json` to `results/<run>/`.

## Other datasets

Set `RB_DATASET=2wikimultihopqa` or `RB_DATASET=hotpotqa` and a new `RB_STUDY`,
then run the same three jobs. Each dataset gets its own corpus, graph and matrix.

## Optional: the iterative-retrieval variant

`RB_ITERATIVE_MODE=question+followup` keeps the original question in every
follow-up search (already-returned passages are still excluded). Use a new
`RB_RUN_ID` so it is stored as a separate run.

## Llama 3.1 8B instead of Qwen2.5-7B

`RB_LLM=llama3.1-8b` serves `meta-llama/Llama-3.1-8B-Instruct` for every LLM role and
names the study `<dataset>-full-01-llama3.1-8b`, so it never mixes with the Qwen runs.
It is a separate study: its own extraction, graph and matrix.

Llama 3.1 is gated: accept Meta's licence on its Hugging Face page with your account,
create a read token there, and export it for the download only. The commit we used is
pinned in `cluster/env.sh`.

```bash
export RB_LLM=llama3.1-8b RB_ANSWER_TOKENS=512   # 512 as in the paper; the default is 256
read -rsp "HF token: " HF_TOKEN; echo   # typed, not echoed, and kept out of shell history
s=$(HF_TOKEN=$HF_TOKEN RB_SETUP=data sbatch --parsable cluster/0_setup.sbatch)   # weights only; data and envs are kept
unset HF_TOKEN
e=$(sbatch --parsable --dependency=afterok:$s cluster/1_extract.sbatch)
g=$(sbatch --parsable --dependency=afterok:$e cluster/2_graph.sbatch)
sbatch --dependency=afterok:$g cluster/3_matrix.sbatch
```

On the PC, `RB_LLM=llama3.1-8b local/start.sh smoke` does the same with FP8 weights.

## Optional: larger models

Larger models fit on the MI350X (288 GB each). Set `RB_GPU=amd`, `RB_MODEL` (for
example `Qwen/Qwen2.5-32B-Instruct` or `Qwen/Qwen2.5-72B-Instruct`), a new `RB_TAG`
and a new `RB_STUDY`, then rerun `RB_SETUP=data sbatch cluster/0_setup.sbatch` for the weights and all three
stages. Treat it as a separate study, since extraction, graph and answers all change.
