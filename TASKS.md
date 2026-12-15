# Codex execution queue
Use one coordinating session. Additional local sessions can take independent tickets in separate worktrees with explicit ownership. Only one session owns the ledger, active configuration and inference worker. Each row is a ticket. Read the named specification for algorithms and test thresholds.

| ID / depends on | Implement and deliver | Gate before closing |
|---|---|---|
| T00 / none | Initialize local Git if absent. Preserve these documents. Add pyproject.toml, uv.lock, src layout, .gitignore, example config, doctor, fixture-only GitHub Actions and STATUS.md. Record clock. | Clean install, CLI help, arm64 and disk report. Verify ignores with git check-ignore. |
| T01 / T00 | Pin v1, inspect legacy README, data and dependencies. Write docs/upstream.md, scripts/fetch.sh and provenance. Start local model pull. | Record tag SHA and actual functions. Confirm exact MuSiQue files or log blocker. |
| T02 / T01 | Implement DATA_PIPELINE.md in data/, data prepare and audit. Freeze split and prefix order. | Support maps, reference tests and zero cross-split parent overlap. Print counts and hashes. |
| T03 / T00 | Build inference client, schemas, ledger, doctor model probe and pilot CLI per LOCAL_INFERENCE.md. | Valid structured response, missing-server test, retry accounting, interrupted cache resume. |
| T04 / T01–03 | Wire v1 provider and graph pipeline per ARCHITECTURE.md. Write patch, graph build, query adapter and extraction pilot. | Inspect 10 extractions. Trace 5 returned IDs. Forecast and checkpoint. Launch feasible extraction now. |
| T05 / T02 | Build Contriever encoder, exact reference, HNSW build/load and sweep with saved PID order. | Reload parity, effort reset, correct IP ranking and memory report. |
| T06 / T03,T05 | Implement iterative search, fusion, shared answering and call traces. | Scripted stop cases and four-round cap. Same prompt bytes for identical inputs across plans. |
| T07 / T02,T03 | Implement runner, pilot forecast, plan rotation, metrics, status, resume and audit. Use fixture adapters until live ones land. | Kill/resume and score fixtures pass. No duplicate keys. |
| T08 / T04–07 | Complete live pilot. Lock protocol, model, tier and cohort. Run complete paired batches, then sweep. | ETA updated hourly. No gold in prompts. Export immutable snapshot and coverage by plan/split. |
| T09 / T07 then T08 | Implement router, heuristic, oracle, overhead measurement and sensitivity table per EXPERIMENT_DESIGN.md. | Demonstrate on synthetic data first. Fit on train, tune on validation, lock choices and checksum model before test. |
| T10 / T07 then T09 | Implement bootstrap, workload and report generation using fake rows first. | Known crossing, shared-index union, no-crossing and paired bootstrap tests pass. |
| T11 / T08–10 | Lock largest complete prefix, evaluate held-out policies and live replay sample, inspect discrepancies. | Matrix audit, denominator reconciliation, test isolation and time accounting signed off in audit.json. |
| T12 / T11 | Generate report, plots, run manifest, environment lock, local model bundle and continuation instructions. Review Git diff. | Clean fixture CI, sanitized exports, claims tied to exact run IDs. Mark full or partial explicitly. |

## Paste into a new local Codex session
> Work in this directory as implementation lead. Read AGENTS.md, README.md, PROJECT_PLAN.md and TASKS.md, then the linked specifications. Start the 48-hour clock now unless STATUS.md records an earlier start. Execute T00 onward, implementing and testing the CLI rather than writing another plan. Prioritize the v1 extraction pilot and start resumable work early. Use the Mac locally, zero paid services and no remote publication. Record evidence in STATUS.md at every gate. Continue through unblocked tickets. If a dependency fails, preserve the failure, implement independent work and follow RISKS.md. Report actual pilot throughput, forecast, selected scope and exact continuation command. Never claim an unrun experiment.

## Resume after interruption
> Inspect git status, STATUS.md, active worker PID, manifests, leases and latest audit. Verify fingerprints before resuming. Do not start a second worker. Recompute time left to hour 42. Continue the earliest unfinished ticket and update STATUS.md with measured progress and next command.

## Independent review
> Audit the frozen snapshot against EXPERIMENT_DESIGN.md and TESTING.md. Check data leakage, v1 code provenance, cost units, complete triplets, build dependencies, model identity and hidden failed calls. Recompute five hand examples. Report severity and file locations. Do not tune on test or change frozen artifacts.
