# Operator runbook
Only the setup commands exist independently of the implementation. Codex implements the remaining interface, adds --help and updates this file to match verified commands. Run from repository root with native arm64 tools.

## Setup
```sh
uname -m
sw_vers
df -h .
command -v git uv ollama
git status --short
```
If Git is absent in this folder, initialize locally with git init -b main. Install missing uv and Ollama from the official sources. Start the Ollama application or one ollama serve process. Do not expose its port externally.
```sh
ollama pull qwen2.5:7b
ollama list
curl -fsS http://127.0.0.1:11434/api/tags
```

## Target CLI after implementation
Use configs/study.yaml by default. Resolve artifacts via ROUTEBENCH_HOME outside the checkout. All stages print JSON summaries and log to the run directory. Fail on mismatched settings. Use a unique ID for each scope.
```sh
export ROUTEBENCH_HOME="$HOME/routebench-artifacts"
mkdir -p "$ROUTEBENCH_HOME"
uv sync --frozen
uv run ruff check .
uv run pytest -q -m 'not live'
uv run routebench doctor
uv run routebench doctor --model qwen2.5:7b
uv run routebench data prepare --dataset musique-v1 --seed 42
uv run routebench data audit
uv run routebench pilot --stage extraction --passages 32
uv run routebench forecast --hours 42
uv run routebench build --stage graph --resume
uv run routebench build --stage dense --resume
uv run routebench pilot --stage paired --split train --questions 12
uv run routebench forecast --hours 42
```
Forecast uses hours since original start, never 42 new hours after restart. For the paired pilot, allow a provisional small graph while full extraction is paused. If required, run that pilot before completing graph build. Use --scope pilot for isolated indexes. Decide scope before launching the expensive graph job. For a reduced pool, run data prepare with --parents N --pool selected and rebuild both indexes in a new namespace.

```sh
export RUN=musique-local-01
uv run routebench freeze --run "$RUN" --parents 1000 --batch-parents 25
caffeinate -i uv run routebench evaluate --run "$RUN" --matrix core --resume
uv run routebench audit --run "$RUN" --matrix core
caffeinate -i uv run routebench evaluate --run "$RUN" --matrix sweep --resume
uv run routebench snapshot --run "$RUN" --complete-prefix
uv run routebench router fit --run "$RUN" --costs latency,tokens,calls --thresholds 0.25,0.5,0.75
uv run routebench router lock --run "$RUN"
uv run routebench router test --run "$RUN" --live-groups 30
uv run routebench audit --run "$RUN" --matrix all
uv run routebench report --run "$RUN" --bootstrap 2000
```
Adjust --parents before freeze per forecast. Use an immutable snapshot ID for analysis, resolving the run's pinned snapshot once. An incomplete sweep must fail full audit. Allow report --partial only with an explicit coverage table. Never refit after viewing a held-out result in the same study.

## Recovery and GitHub
Check uv run routebench status --run "$RUN" for heartbeat, completed triplets, missing units, disk, retry rates and ETA. Stop gracefully at transaction boundaries. Restart the same command with --resume after verifying no live writer and matching manifest. Back up via SQLite backup API with hashed manifests, indexes and caches. Verify restore on a small copy. Do not copy a live WAL database by itself.

Ignore .env*, data/, artifacts/, runs/, vendor/, .venv/, local model files, notebooks with outputs and raw logs. Keep a sanitized example config. Before first push inspect git status, git diff --cached and git ls-files. The owner creates an empty private GitHub repository, adds its remote and pushes reviewed commits. Hosted CI runs uv sync --frozen, lint and offline fixture tests only. Local Codex executes live jobs.

## Export contract
Write coverage.csv, quality_by_type.csv, cost_by_stage.csv, sweep.csv, router_policies.csv, confusion.csv, workload.csv, build_costs.csv, audit.json, manifest.json and report.md. Plot recall versus ef, F1 versus latency, strategy choices by question type and total seconds versus log query volume by mix. Show counts, units, confidence intervals and actual scope. Include reproduction commands and limitations. Keep serialized estimator, feature transforms and prediction rows local.
