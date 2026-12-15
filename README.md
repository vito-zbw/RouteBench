# Cost-aware routing for multi-hop retrieval
Implementation plan for Codex • CSC2508 • MacBook Pro M5 Pro, 24 GB • 48 hours

This directory contains specifications and an initial offline CLI scaffold. Only `uv run routebench doctor` is implemented; the other study commands in RUNBOOK.md are planned interfaces. No benchmark or model download has happened. Check STATUS.md for setup and GitHub hosting progress.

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
