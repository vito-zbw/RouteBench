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
