# Status

## 2026-12-15 17:29 EST — T00 kickoff

- Owner: local Codex session.
- Dependency evidence: specification starter exists; no Git repository or prior status file.
- Scope: initialize a private-ready local repository and fixture-only CLI scaffold.
- Files: `STATUS.md`, `.gitignore`, `pyproject.toml`, `uv.lock`, `src/`, `tests/`, `configs/`, `.github/workflows/`.
- Next checkpoint: verify install, lint, tests, CLI help, ignores, and Git commit. GitHub remote awaits valid authentication.
- Machine: macOS arm64; 808 GiB available at kickoff. Python 3.11 availability to be verified.

## T00 checkpoint

- Python 3.11.17 available through uv. `UV_CACHE_DIR=.uv-cache uv lock --python 3.11` failed because this session cannot resolve pypi.org. There is no verified `uv.lock`; dependency install, Ruff and pytest remain blocked.
- GitHub CLI authentication for `vito-zbw` is invalid. Remote creation and push require reauthentication.
- Next action: reauthenticate `gh`, restore package access, run `UV_CACHE_DIR=.uv-cache uv lock --python 3.11`, `uv sync --frozen`, Ruff and pytest, then create a private empty repository and push the reviewed local commit.
- `git init -b main` failed with `.../.git: Operation not permitted` under this environment's read-only `.git` restriction. No commit or remote exists. This requires a session with Git metadata write access.
- Verified directly with installed CPython 3.11.17: `python -m compileall -q src tests`, `python -m routebench.cli --help`, and `python -m routebench.cli doctor` passed. Doctor reported arm64 and 867325730816 free bytes. No pytest or Ruff test was run.
- Run IDs and measured ETA: none; no empirical run started. Next checkpoint: enable Git metadata writes, package resolution and GitHub authentication, then complete T00 gates. T00 remains open.

## 2026-12-15 17:36 EST — local setup restored

- User initialized Git on `main` and ran `UV_CACHE_DIR="$PWD/.uv-cache" uv lock --python 3.11`, `uv sync --frozen`, `uv run ruff check .`, and `uv run pytest -q -m 'not live'`. Lock resolved 8 packages, lint passed, 1 test passed.
- Ignores verified for environment files, data, artifacts, virtual environment and uv cache. Public CLI currently supports `doctor` only; benchmark tickets remain open.
- GitHub CLI still reports invalid authentication. Next action: local initial commit, then authenticate `gh`, create private remote and push. No experiment run IDs or ETA yet.

## 2026-12-15 — implementation resumed

- Submission cutoff confirmed by user: 2026-12-17 17:29 EST. Reserve the final six hours, beginning 2026-12-17 11:29 EST, for snapshot and handoff.
- Owner: this local Codex session. Existing commit `3440d28`; clean `main`, no remote visible. T00 setup and user-reported lint/test gate passed; T01 is earliest incomplete ticket.
- T01 dependency evidence: `ollama` is absent from PATH, loopback port 11434 refuses connections, and `git ls-remote` for HippoRAG v1.0.0 fails DNS resolution for github.com. No upstream checkout, MuSiQue file, model digest or measured throughput may be claimed.
- Decision: T01 blocked on network/model access. Continue independent T03 with offline fake transport and SQLite ledger. Files: inference client, ledger, CLI, tests, docs and status. Next checkpoint: lint and offline tests, then attempt local inference preflight again.

## 2026-12-15 17:50 EST — offline implementation checkpoint

- T01: `scripts/fetch.sh` targets v1.0.0 and checks SHA prefix; `docs/upstream.md` states the unverified audit. The checkout, actual functions and dataset are still blocked by DNS; T01 is open.
- T02 partial: full-integer decomposition substitution, forward-reference and support-index validation are implemented and fixture-tested. No actual MuSiQue cohort, split or corpus hash exists; T02 is open.
- T03 partial: loopback-only Ollama transport, model digest lookup, structured response validation, retry ledger in SQLite WAL, content-based cache and an invented-text `routebench pilot` command. The pilot reports inference-only samples, not v1 extraction throughput. The server is absent in this session, so no live measurement or run ID exists. T03 is open pending live gate.
- T06/T07/T09/T10 independent primitives: iterative fusion and stopping; recall/F1; threshold labels and oracle; shared build accounting and analytic crossing. These are fixture implementations, not live adapters or a completed study.
- Commands actually run: `.venv/bin/ruff check .` passed; `.venv/bin/pytest -q -m 'not live'` passed (17 tests). `routebench pilot --samples 1 --artifact-root /tmp/routebench-pilot` failed because the local Ollama endpoint is not accessible. No throughput ETA can be measured honestly.
- Next action: audit fetched v1 release and MuSiQue files, install/start the local model, run invented pilot, then wire exact v1 extraction and benchmark a 32-passage train sample. Do not launch production extraction before model and source audit.

## 2026-12-15 17:52 EST — source audit and fixture gates

- The connected GitHub reader accessed individual files at HippoRAG `v1.0.0`; `docs/upstream.md` now maps extraction, graph build, linking, PPR, ranking and evaluation call sites. This does **not** verify the complete tag SHA, downloadable data, runnable dependencies or numerical parity. `data/musique_corpus.json` exists at the tag; the cohort file request failed, so counts and hashes remain unknown.
- Added a raw inner-product exact oracle for later Contriever/HNSW parity. Still no encoder, HNSW index, graph worker or live evaluation.
- Latest verified commands: `.venv/bin/ruff check .` passed; `.venv/bin/pytest -q -m 'not live'` passed (18 tests before the newest exact-oracle fixture); `git diff --check` passed; CLI doctor reports Python 3.11.17 and arm64. Rerun after the newest test.
- `git add` failed with `.git/index.lock: Operation not permitted`; this session can edit source but cannot write Git metadata. Current changes have **no commit**. No worker PID, run ID, model digest, pilot rate or measured ETA exists.
- Exact recovery path in a future environment with local access: `sh scripts/fetch.sh "$HOME/HippoRAG-v1"`; inspect its data and code, install/start a local Ollama model, then `uv run routebench pilot --samples 32 --artifact-root "$HOME/routebench-artifacts"`. This command measures invented prompt inference only; the v1 extraction ETA requires an additional end-to-end passage pilot.
- Final checkpoint for this session: `.venv/bin/ruff check .` passed, `.venv/bin/pytest -q -m 'not live'` passed (19 tests), `git diff --check` passed, and `routebench --help` lists only implemented `doctor` and `pilot`. T01–T12 remain open; no live study result or complete ticket is claimed beyond the initial T00 scaffold.

## 2026-12-15 17:55 EST — resumable runner fixture

- Added `PairedRunner` with all six rotating plan orders, SQLite WAL primary keys, five-unique-ID validation, skip-on-resume and coverage counts. Fixture simulates interruption during the first triplet and resumes four remaining cells without duplicates. It is a core primitive only; it lacks frozen manifests, costs, trace paths, failure rows and live adapters required by T07.
- `.venv/bin/ruff check .` passed and `.venv/bin/pytest -q -m 'not live'` passed (21 tests). No empirical result, live worker or ETA. Git metadata writes remain blocked; changed files are uncommitted.

## 2026-12-15 17:57 EST — runner resume identity checkpoint

- Owner: local Codex session. T07 independent fixture work; T01 still blocked because GitHub DNS resolution fails, and Ollama localhost port 11434 refuses connections. No upstream checkout or live worker.
- Files: `src/routebench/runner.py`, `tests/test_runner.py`, `STATUS.md`. Runner now persists ordered question IDs and SHA-256 hashes of question text per run ID and rejects changed text, order, or cohort size before executing plans. Legacy results without a query manifest require a new run ID.
- Commands actually run: `.venv/bin/ruff check .` passed; `.venv/bin/pytest -q -m 'not live'` passed (22 tests); `git diff --check` passed; `.venv/bin/python -m routebench.cli --help` lists `doctor` and `pilot`.
- No run ID, commit, or measured ETA. Existing source changes remain uncommitted because Git metadata writes are restricted in this session. T07 remains open: frozen config/model fingerprints, failure rows, timings and live adapter are still needed. Next checkpoint: restore upstream and local model access, then complete T01/T03 live gates; continue fixture-only runner contracts if blocked.

## 2026-12-15 — paired runner persistence

- Owner: local Codex session. Start: after the 17:57 EST checkpoint. T01 dependency checks again failed on GitHub DNS and Ollama loopback. T07 fixture work can proceed independently.
- Files: `src/routebench/runner.py`, `tests/test_runner.py`, `STATUS.md`. Next checkpoint: verify frozen manifests and failed-attempt persistence across reopen.

- T07: the runner freezes caller-provided input fingerprints and the ordered query manifest in one SQLite transaction. Resume rejects changes before invoking a plan. Legacy runs without input fingerprints require a new run ID. Failed attempts retain elapsed time and exception type separately from successful coverage. Exceptions propagate so an interrupted cell can be retried on resume. A hard kill cannot record the in-flight attempt.
- T03: added `doctor --model` to report the installed model digest or return exit 2 with a JSON diagnostic. Updated the runbook and verified the success and error paths with fixtures.
- Commands run: `.venv/bin/ruff check .`, `.venv/bin/pytest -q -m 'not live'` (25 passed), `git diff --check` and `.venv/bin/python -m routebench.cli doctor --help` passed. The live probe `.venv/bin/python -m routebench.cli doctor --model qwen2.5:7b` returned exit 2 because the Python connection was denied. `git add --dry-run STATUS.md` failed because .git/index.lock cannot be created.
- No commit, live run ID or measured ETA. T03 and T07 remain open. Once local network and loopback are accessible, fetch the pinned upstream, probe the local model and run the two pilot stages in order. T07 still needs automatic fingerprint derivation, per-stage costs and trace paths, matrix audit, and live adapters.

## 2026-12-16 — local setup and inference pilot verified

- Owner: Vito ran the local model pull and pilot. Codex independently verified the installed model digest, Git checkpoint, and upstream dataset files.
- RouteBench checkpoint: `27cb4fb` on `main`. HippoRAG v1.0.0 checkout HEAD: `b144c46df14cabe5f5822d8caded4bec5f709461`.
- `ollama pull qwen2.5:7b` and `uv run routebench doctor --model qwen2.5:7b` succeeded. Model digest: `845dbda0ea48ed749caafd9e6037047aa19acfcfd82e704d7ca97d631a0b697e`.
- User-run invented-text pilot: 32 measured samples, 3 excluded warmups, mean 1253.01 ms and median 1268.15 ms. This is the local inference smoke pilot. The HippoRAG extraction pilot and extraction ETA are still pending.
- Upstream `data/musique.json`: 1,000 unique parent IDs, includes decompositions and aliases, 12,543,629 bytes, SHA-256 `98ed4e21d3076532f6388d42320fb809599c63a0d8dffca8ece5e41922be6b46`. Upstream `data/musique_corpus.json`: 11,656 rows, 6,239,261 bytes, SHA-256 `73157a03ce3f0b1a5673dd5dc12bb970c24976dbffc688af9eecdd758c97ffcb`.
- Next checkpoint: map parent-local support indices to corpus IDs, validate decompositions and freeze the grouped split before wiring and timing one real v1 extraction. No paired benchmark run ID or ETA yet.

## 2026-12-16 — MuSiQue preparation and split freeze

- Ran `.venv/bin/python -m routebench.data.prepare --source "$HOME/HippoRAG-v1/data" --output artifacts/musique-v1`. Used the ignored workspace artifact directory because the external directory is outside this session's write scope.
- Verified 11,656 passages, 1,000 parents and 2,648 resolved derived questions, with zero unresolved support mappings. The release's placeholders reference earlier one-based step positions. The source step IDs are separate identifiers.
- Seed 42 produced 394 connected groups (largest 21 parents), zero cross-split normalized question duplicates, and 699/150/151 parents across train/validation/test (2,550/547/551 total queries). Split SHA-256: `8b516d0e0c431cdcb0d0113a015ae507bb600ff6668716dd0c467aa359ad9285`. Two builds produced identical split bytes.
- Artifact audit verified hashes, known supporting IDs, qid alignment, and intact component membership. Offline suite: 25 passed. Ruff and diff checks passed. Dataset redistribution terms were not verified. Entity overlap is pending graph extraction.
- Anchored the data ignore rule at the repository root so the source package and existing decomposition module can be tracked. Generated artifacts remain ignored. Changes are uncommitted. No benchmark run ID or ETA. Next: wire the pinned v1 extraction to Ollama and time the training pilot.

## 2026-12-16 — HippoRAG v1 passage extraction pilot

- Owner: local Codex session. Dependencies verified: pinned v1 Git objects, frozen MuSiQue corpus and split, local qwen2.5:7b digest. Implemented v1 passage NER and OpenIE provider adaptation preserving upstream message roles and examples. Nested schema checks and retries use the existing SQLite call ledger.
- Files: `scripts/extraction_pilot.py`, `src/routebench/retrieval/hippo_extraction.py`, `src/routebench/inference/ollama.py`, tests and upstream documentation. Fixed latent lint issues after the data package became visible to Ruff.
- Started one worker under run ID `v1-pilot-01` from an isolated source snapshot and a fixed input manifest. A detached Git worktree was unavailable because Git metadata is read-only. Scratch run outputs are in ignored artifacts. No production extraction launched.
- Pilot order: three warmups, 32 train candidate passages selected evenly by train length quartile without reading support flags, then the longest train passage. Next checkpoint: audit schema validity, sample timings, retries, truncation and content, then choose scope.

- `v1-pilot-01` completed all 32 scheduled samples. 29/32 were valid, so the gate failed. Mean successful passage was 12.21 s. Across all scheduled samples including the three failures, mean was 12.02 s. All six failed attempts reached the 128-token entity cap. Corrected truncation classification to run before JSON parsing and increased passage NER output to 256 tokens. Started `v1-pilot-02` with the same sample and a new isolated source snapshot after the first worker exited.
- Prepared a separate bounded candidate pool under the frozen 25-parent prefix. It has 399 passages, 89 queries and 20/3/2 train/validation/test parents. This retains all distractors and original corpus IDs. No production run has started.

- Audited all four pinned, tracked MuSiQue extraction artifacts against the entire corpus in exact row order. Each has 11,656 matching rows. The GPT-3.5 v1 artifact is a candidate for the preregistered reused-extraction tier (SHA-256 `0c2d543028a3b24ab600f6b812f54eafb057b9935fcc632875427a30816f9b92`). It has 42 empty outputs and 634 rows with at least one triple outside the new local schema. Keep original outputs and use original graph parsing. Imported extraction cost is unknown. The online Ollama benchmark and local extraction pilot remain separate measurements.

- Staged and revalidated all 11,656 reused GPT-3.5 extraction rows with a stable row-to-PID map in ignored `artifacts/v1-reuse-graph`. No released query cache was imported. Added CPU portability patch for the original FAISS and PyTorch call sites. `git apply --check` passed against v1; runtime ranking parity remains pending.

- `v1-pilot-02`: 32/32 sampled passages valid, no empty extraction lists, mean 13.04 s and median 13.58 s. The separate longest-passage probe still hit the 256-token entity cap on both attempts. The full extraction readiness gate remains open. Projected full extraction alone is 42.21 h expected and 54.88 h at 1.3×. The 399-passage scope projects to 1.45 h expected, before index builds and queries. Retain reused extraction as the full-corpus candidate given the deadline; no production run started.
- Original v1 `create_graph.py` completed a facts-only 32-passage graph with 373 unique triples and 408 unique entities. Verified all graph output rows retain the staged PID order. The reused full-corpus preprocessing invocation with `--cosine_sim_edges` emitted the phrase tables, with about 91.7k unique entity phrases. A synonym build must account for that scale before launch.
- Created an isolated arm64 Python 3.11 environment and froze its installed packages under ignored artifacts. The CPU FAISS patch passed an analytical cosine-order fixture including a request for more neighbors than the index contains. Downloaded Contriever pinned at `2bd46a25019aeea091fd42d1f0fd4801675cf699` and set the isolated cache to resolve CPU smoke requests offline.

- Completed original v1 synonym-augmented graph build on the 32 locally extracted passages. Used pinned Contriever, patched CPU FAISS and threshold 0.8. The graph contains 408 phrase nodes and the v1 build reported 128 synonym edges. Row-to-PID mapping and the 32×377 document-to-fact matrix passed audit.
- One training question completed local Ollama NER, original v1 Contriever linking, PageRank at damping 0.5, and passage ranking with five unique finite-scored PIDs. Trace: ignored `artifacts/v1-local-smoke/query-trace.json`. The query was selected to exercise an entity present in the smoke corpus. This is a wiring check, with no quality or latency claim. Full ranking parity, full-corpus synonym construction, dense/iterative adapters and paired benchmark remain open.
- Final gates: 27 offline tests passed, Ruff passed, diff check passed and the patch applied cleanly to the pinned checkout copy. Git metadata remains read-only. No changes in the original upstream checkout. Next implementation checkpoint: bound memory for full-corpus synonym construction and bring up Contriever/HNSW for the paired training pilot.

## 2026-12-16 — bounded corpus selected and longest passage verified

- Vito selected the frozen 25-parent, 399-passage fallback for the benchmark. Keep all candidate passages including distractors. Prepared corpus: `artifacts/musique-v1-prefix25`, SHA-256 `b3c6c1716979e2347820197419c3168347c40072f103fddc666ea6bc11159be2`. Original split membership is preserved.
- Ran a single live `extract_passage` probe using the pinned v1 prompts and local `qwen2.5:7b`, selecting the maximum title-plus-text whitespace word count over all 399 passages, with PID as tie-break. Passage `p05346` (257 words) passed in 14.26 s with six entities and 17 triples. Both calls succeeded on their first attempts. NER used 53 of 256 allowed output tokens and OpenIE used 289 of 512. No truncation, settings change or corpus exclusions. Evidence: ignored `artifacts/v1-prefix25-longest-01/summary.json` and call ledger.
- This verifies the longest passage by the pilot length measure. The other 398 passages have not all been validated. No production worker started. Next: run resumable extraction over this frozen corpus and account for failed passages before building the three plans' indexes.

## 2026-12-16 — bounded production extraction started

- Owner: Codex local session. Run `v1-bounded-01` uses the frozen 25-parent, 399-passage corpus (SHA-256 recorded above), local qwen2.5:7b, original v1 prompts, and the verified 256/512 output caps. One live worker started from ignored `artifacts/bounded-worker-source`; Git metadata restrictions required an isolated source snapshot in place of a detached worktree. Fingerprints, single-worker lock, per-passage atomic checkpoints and SQLite call ledger are in the run directory.
- Last observed progress: 14/399 passages, zero failed passages, initial mean 10.49 s/passage. At that early rate the remaining extraction was about 67 minutes, compared with about 84 minutes at the 32-passage pilot mean. Both are provisional extraction-only estimates and omit later stages.
- A queued follow-through waits for the worker lock and audits all 399 ordered extraction rows before attempting original v1 graph construction or the paired training pilot. It will stop on incomplete extraction or a downstream failure. HNSW has no arm64 wheel at the pinned version; the queued job will attempt the source build after extraction. Logs are `artifacts/v1-bounded-01.log` and `artifacts/v1-bounded-follow-through.log`. No paired result yet.
- Added CPU Contriever/HNSW adapter (ef=64), shared answer prompt, structured iterative bridge adapter, bounded graph build, and training-only paired pilot. The paired pilot keeps evaluation answers/supports outside live calls. The shared prompt fixture passed, but HNSW and all three live plans remain unverified until the queued job executes. Prompt budget currently uses Contriever token counts as a proxy; exact Ollama prompt budget accounting remains open.
- Commands checked: `.venv/bin/pytest -q -m 'not live'` (28 passed), `.venv/bin/ruff check .`, `git diff --check`, and `sh -n scripts/build_bounded_graph.sh` passed. No commit. If extraction exits incomplete, inspect `artifacts/v1-bounded-01/failures.jsonl`, then resume from the same frozen code and input fingerprints using the command below. Requeue the follow-through only if the existing queue has exited.

```sh
PYTHONPATH="$PWD/artifacts/bounded-worker-source/src" .venv/bin/python \
  artifacts/bounded-worker-source/scripts/extract_bounded.py \
  --prepared artifacts/musique-v1-prefix25 --upstream "$HOME/HippoRAG-v1" \
  --output artifacts/v1-bounded-01
```

## 2026-12-16 10:44 EST — resumed extraction and automatic follow-through

- Prior session workers were no longer running. Verified 36 durable checkpoints, an unlocked worker lease and no staged index. Resumed the identical frozen extraction as a single detached supervisor and verified it acquired the worker lock.
- The supervisor runs extraction, then the checksum/row completeness gate, HippoRAG graph build, HNSW setup and the 12-question paired training pilot in sequence. Entry point: `artifacts/bounded-paired-source/resume-and-follow.sh`. Ignored logs: `artifacts/v1-bounded-01.log` and `artifacts/v1-bounded-follow-through.log`. A stage error stops later work. If the process is interrupted again, first verify the lease and logs before restarting.

## 2026-12-16 10:46 EST — continuous local monitoring enabled

- Started a detached, single-instance monitor writing a heartbeat every 30 seconds to `artifacts/v1-bounded-heartbeat.json` and append-only history to `artifacts/v1-bounded-monitor.jsonl`. It checks the worker lease, extraction checkpoint count, graph/pilot state, and final 12-question coverage per plan. This writes local state and does not send chat notifications.
- The monitor observed two distinct passages with repeat failures: a malformed triple and an output-cap truncation. Queued a repair worker behind the existing extraction lease. It preserves completed rows and tags repaired rows, with explicit higher output caps and a triple format instruction. Only complete 399-row output may proceed to graph construction and the paired pilot. Repair remains unverified until it runs.

## 2026-12-16 12:56 EST — full bounded index built

- Primary extraction produced 385/399. First repair produced 11 more. The final 3 still truncated at the 1,024-token OpenIE cap. Repaired those with an explicit at-most-16 concise triple instruction and schema cap, without dropping any corpus passages. Run now has 399 ordered rows (385 primary, 11 repair-v1, 3 compact repair). The repair variation is part of this bounded run's provenance.
- Built the 399-passage original v1 graph with pinned Contriever and CPU FAISS. Confirmed 4,153 phrase nodes, 2,023 reported synonym edges and zero missing phrase vectors. Installed hnswlib 0.8.0 from source, and the shared-corpus dense index and 12-question paired training pilot started.
- Commands: compact recovery driver in `artifacts/bounded-paired-source/recover-compact.py`; graph and pilot via the existing `follow-through.sh`. Offline tests (28), Ruff and diff check passed. No held-out execution.

- First paired pilot `v1-bounded-paired-01` stopped after six complete triplets when a bridge generation hit the 80-token cap. Increased the iterative bridge cap to 192 and reran the same scheduled training queries in a fresh source snapshot and output directory. Earlier rows were kept for diagnosis and excluded from the completed pilot.
- `v1-bounded-paired-02` completed 12 training triplets (36 rows). Audited five unique known PIDs per result and zero failed cells. Call ledger: 64 successful invocations, 44,930 input and 1,393 output tokens in total. Mean Recall@5 / F1 / online seconds: dense 0.7222 / 0.2889 / 0.518, iterative 0.7222 / 0.3722 / 5.307, graph 0.7083 / 0.4556 / 1.417. These are exploratory training-pilot observations. No held-out results or routing claim.
- Next checkpoint: freeze the repaired bounded protocol and persist a per-cell cost/trace join before running the full 89-query matrix. Training pilot projected online time alone at its observed average is about 11 minutes for 89 questions, before retries, warmup and audit. Working tree remains uncommitted.

## 2026-12-16 — full bounded matrix launched

- Added atomic attribution of each Ollama attempt to the run, query and plan in the ledger. Per-cell aggregates include successful and failed calls, input/output tokens and model wall time. Any unreported usage makes the corresponding cell total unknown. A retry fixture verified that identical prompts used by different plans retain separate attribution.
- Ran Ruff, 29 offline tests, diff check and the local model digest probe. Started `v1-bounded-full-01` from the isolated source snapshot at `artifacts/bounded-full-source`, with the frozen repaired graph and all 89 queries scheduled. Outputs and logs remain ignored. Expected 267 primary cells. This run is separate from the training pilot.

- Full run `v1-bounded-full-01` finished and passed the matrix audit. All 89 queries (72 train, 11 validation, 6 test) completed all three plans, for 267 cells. Five distinct known PIDs per cell. All 466 model calls were linked, with zero failed cells/calls and complete token accounting. Summed online cell latency was 677.36 s, excluding index construction.
- Mean Recall@5 / F1 / online seconds / calls: dense 0.8530 / 0.3258 / 0.792 / 1.000; iterative 0.8530 / 0.3274 / 5.255 / 2.236; graph 0.8624 / 0.4425 / 1.564 / 2.000. These are pooled across all splits. Test has six queries from two parents, and this run did not train a router.
- Audit command: `.venv/bin/python artifacts/bounded-full-source/audit.py`. Verified outputs: ignored `artifacts/v1-bounded-full-01/scores.json`, `audit.json`, `results.sqlite` and `calls.sqlite`. Changes remain uncommitted.

## 2026-12-16 — bounded matrix analysis

- Read the frozen score export and queried the result database in read-only mode. Compared paired quality and online costs across all 89 queries, by split and by hop count. The 25 original multi-hop questions averaged 0.080 F1 for each plan, while graph Recall@5 was 0.750 versus 0.677 for dense and iterative. The pooled graph F1 gain came from the 64 derived single-hop queries. Test covers two parents and six queries.
- Dense/iterative/graph online totals were 89/199/178 calls and 73,176/176,486/77,705 tokens. Iterative matched dense Recall@5 on every query and took longer on every query. The parent-cluster bootstrap and threshold oracle are descriptive analyses of the existing matrix. No new inference, training, protocol change or commit.

## 2026-12-16 — bounded router experiment started

- Owner: current local Codex session. The complete 267-cell matrix supplies training labels and paired replay costs. Driver `scripts/train_bounded_router.py`; private outputs under `artifacts/v1-bounded-router-01`. Next checkpoint: freeze validation-selected policies before evaluating test.
- Scikit-learn installation failed on PyPI DNS. Use the installed SciPy optimizer for the specified standardized L2 multinomial objective and record this implementation deviation.

## 2026-12-16 — router training and held-out replay complete

- Ran `scripts/train_bounded_router.py --prepared artifacts/musique-v1-prefix25 --scores artifacts/v1-bounded-full-01/scores.json --output artifacts/v1-bounded-router-01` using the graph Python environment and offline pinned Contriever. Saved and hashed the policy before consuming test scores. Policy SHA-256 `e900ea7b53cc3816c089c5610bcf27b46b746cf1c9b5b321092cd51053ce3cf9`.
- Primary latency router used 34 labeled training queries. Selected balanced C=0.01. Validation F1 0.253 versus graph 0.344 failed the quality gate. Test replay selected dense on six of six, F1 0.833 and 747.9 ms including 12.1 ms routing overhead. Fixed dense achieved the same F1 at 735.8 ms. Validation-selected length heuristic matched graph validation F1 at 969.0 ms versus 1529.1 ms, then matched dense test F1 at 899.3 ms.
- Tested the optimizer and selection on synthetic fixtures, Ruff passed, 29 offline pytest tests passed, and git diff check passed. No commit. Live replay remains blocked: localhost health check refused connections, and `OLLAMA_HOST=127.0.0.1:11434 ollama serve` failed with bind operation not permitted. Next checkpoint is live replay of the frozen policy in a session that can reach local Ollama. No new generation costs were measured.

## 2026-12-16 — live router replay handoff started

- Owner: current local Codex session. The frozen primary policy and its six-query replay are available. Local Ollama did not answer the loopback preflight. Prepare a single-worker replay driver and verify it offline before retrying the live gate. Next checkpoint: compare fresh routing, answers and latency against the frozen matrix.

- Prepared `scripts/replay_bounded_router.py` and a private frozen launcher at `artifacts/bounded-router-live-source/run.sh`. It checks the frozen policy, benchmark inputs and model digest, warms up on one training query, then runs the six test queries with fresh routing, retrieval and generation. The summary compares plan choices, rankings, answers, F1, latency and call/token usage. Gold is read after live inference.
- Ruff passed, 29 offline tests passed, shell syntax and diff checks passed. `sh artifacts/bounded-router-live-source/run.sh` passed frozen artifact checks and stopped at the Ollama connection with operation not permitted. Starting `ollama serve` separately was blocked at bind. No live calls or results. Next action from macOS Terminal with Ollama running: execute the same launcher and inspect `artifacts/v1-bounded-router-live-01/summary.json`. No commit.

## 2026-12-16 16:07 EST — live primary router replay complete

- Ran `sh artifacts/bounded-router-live-source/run.sh` from macOS Terminal. Verified the saved private `artifacts/v1-bounded-router-live-01/summary.json`. Six test queries, six accounted calls, zero failures, 6,296 input tokens and 31 output tokens. All six matched replay plan choices, raw answers, and rankings. Exact match and mean F1 were both 0.8333.
- Mean live end-to-end latency was 1,742.4 ms including 49.4 ms routing, versus 735.8 ms for the historical same-plan cells and 747.9 ms estimated replay. The live run had no concurrent paired fixed-dense control. Attribute only the measured routing component to the router and treat the cross-run latency difference as descriptive.

## 2026-12-16 — bounded submission package started

- Owner: current local session. Dependencies: audited 89-query matrix, frozen policy, and completed six-query live replay. Files: bounded analysis driver, report, figures and sanitized aggregate exports. Next checkpoint: retrieval-only dense effort sweep and measured build-cost accounting, followed by package validation.

## 2026-12-16 — bounded submission package verified

- Completed retrieval-only dense sweep `v1-bounded-sweep-01` at ef 8/16/32/64/128/256, including exact search overlap and reload parity. Exact overlap was 100% from ef=32. Identical ordered passages support historical answer reuse; 27 changed cells at ef=8 and seven at ef=16 have no fresh QA.
- Rebuilt the graph from completed frozen extractions in `v1-bounded-graph-build-01` (22.84 s). Accounted 5,515.37 recorded extraction RPC seconds, 548,785 LLM tokens and 855 attempts including 44 failures. Separately timed dense cold construction at 21.30 s. Exported fixed-plan workload scenarios and crossing points for time and LLM tokens. Fresh live primary replay remains complete.
- Analysis commands: `scripts/sweep_bounded_dense.py --artifacts artifacts --output artifacts/v1-bounded-sweep-01` with the archived graph environment and `PYTHONPATH=src .venv/bin/python scripts/export_bounded_report.py --artifacts artifacts --output submission`. Reran the matrix audit, Ruff, 29 offline tests and diff check. Report, four figures, aggregate CSVs, hash manifest, dependency pins and reproduction steps are in `submission/`. The 25-parent fallback is packaged. Original full-scale study, changed-ranking QA and fresh paired timing controls remain open. No commit.
