# Cost-aware routing for multi-hop retrieval

**Full study, on the SLURM cluster or one local GPU:** see [CHANGES.md](CHANGES.md) for what changed after the pilot and [cluster/README.md](cluster/README.md) for how to run it (`local/run.sh` for a single PC or WSL2). The text below describes the original bounded pilot on a Mac.
Implementation plan for Codex • CSC2508 • MacBook Pro M5 Pro, 24 GB • 48 hours

This directory contains specifications and an initial local inference scaffold. `uv run routebench doctor` and `uv run routebench pilot --artifact-root /absolute/private/path` are implemented. The pilot uses invented text to measure Ollama inference only; it is not a HippoRAG extraction benchmark. Other study commands in RUNBOOK.md remain planned interfaces. Check STATUS.md for measured progress and blockers.

## Start here
Extract into an empty project directory. Open that directory as a local Codex project on the Mac. Use the first prompt in TASKS.md. Keep this folder as the Git root. Begin the 48-hour clock at kickoff and record the actual submission cutoff in local time. If the deadline is earlier, reserve the final six hours first.

| Read | Purpose |
|---|---|
| [AGENTS.md](AGENTS.md) | Standing instructions for every Codex session |
| [PROJECT_PLAN.md](PROJECT_PLAN.md) | Schedule, scope decisions and finish criteria |
| [TASKS.md](TASKS.md) | Ordered tickets, ownership, acceptance and handoffs |
| [ARCHITECTURE.md](ARCHITECTURE.md) | Contracts, method details and storage |
| [LOCAL_INFERENCE.md](LOCAL_INFERENCE.md) | Serving choice and feasibility test |
| [DATA_PIPELINE.md](DATA_PIPELINE.md) | Exact cohort and support mapping |
| [EXPERIMENT_DESIGN.md](EXPERIMENT_DESIGN.md) | Frozen study protocol and statistics |
| [TESTING.md](TESTING.md) | Test fixtures and audit gates |
| [RUNBOOK.md](RUNBOOK.md) | Operator commands and recovery |
| [RISKS.md](RISKS.md) | Failure decisions and reporting language |
| [SOURCES.md](SOURCES.md) | Primary sources and verification boundaries |

Primary result = paired measurements for three retrieval strategies. The router is a second experiment using those measurements. The deadline and full-study milestones are tracked separately. No dashboard, hosted service or paid API is needed.

## Bounded submission

The completed 25-parent benchmark, router evaluation, dense effort sweep and workload analysis are documented in [submission/report.md](submission/report.md). See [submission/README.md](submission/README.md) for the aggregate exports and reproduction commands.
